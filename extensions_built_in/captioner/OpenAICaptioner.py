"""Captioner that sends each file to an OpenAI-compatible chat completions endpoint
(llama.cpp server, vLLM, LM Studio, Ollama, SGLang, TabbyAPI, a remote box, or the
OpenAI API itself) instead of loading a model in this process.

Images go up as base64 data URLs, resized to max_res. Videos are sampled into
video_frames evenly spaced stills and sent as one multi-image message, which every
vision server understands. Audio is not supported (no common OpenAI-compatible
input format for it). Requests run concurrently up to `concurrency`.

Config (under `caption:`):
  api_base_url     e.g. http://localhost:8080/v1 (".../chat/completions" also accepted)
  api_key          optional; falls back to the AITK_CAPTION_API_KEY env var
  model_name_or_path  the model name the server expects in the request
  caption_prompt / system_prompt / max_res / max_new_tokens
  temperature      default 0.2
  reasoning_effort thinking: unset/"default" = server default, "none" = off,
                   "minimal"/"low"/"medium"/"high" = on with a thinking token budget
  thinking_budget  thinking tokens for low..high (default per effort, see THINKING_BUDGETS);
                   added on top of max_new_tokens so thinking cannot crowd out the caption
  concurrency      parallel requests, default 2
  video_frames     stills sampled per video, default 8
  request_timeout  seconds per request, default 300
  max_retries      retries on transport/body-read errors, 408/429/5xx, default 3
  extra_body       dict merged into the request body (top_k, chat_template_kwargs, ...)
  analyze_first    look-then-write: first ask the model to examine the file attribute by
                   attribute (orientation, camera height, light, colors, small details) with
                   evidence, then write the caption with those findings as facts. More
                   accurate, ~2 requests and several times slower per file. Default off.
  analysis_prompt  override DEFAULT_ANALYSIS_PROMPT for step 1
  analysis_reasoning_effort  thinking for step 1, default "low"
  analysis_max_new_tokens    step 1 output tokens before thinking budget, default 1536
Requests use daemon workers so stopping never waits for an in-flight HTTP timeout.
Completed captions are saved before stopping; unfinished requests are abandoned.
Exhausted connection/timeout retries or HTTP 401/403/404 abort the job instead of
retrying the same unavailable endpoint for every file. Other file failures continue.
"""

import base64
import concurrent.futures
import io
import os
import queue
import re
import time
import threading
import traceback
from collections import OrderedDict
from typing import List, Optional

from PIL import Image

from .BaseCaptioner import BaseCaptioner, CaptionConfig

IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
VIDEO_EXTENSIONS = {"mp4", "mov", "webm", "mkv", "avi"}
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high")
# Default thinking budget per effort. Sent as thinking_budget_tokens (llama.cpp caps the
# reasoning at it); servers that do not know the field ignore it and use reasoning_effort.
THINKING_BUDGETS = {"minimal": 256, "low": 1024, "medium": 4096, "high": 16384}

# Look-then-write mode (analyze_first). Asked for a polished caption, vision models
# fall back on stock phrasing ("eye-level frontal portrait, soft even light") even
# when the image shows a three-quarter turn and side light; asked to examine each
# attribute with evidence, the same model gets them right. So step 1 records what
# is actually visible, and step 2 writes the caption from the image with those
# findings as facts it must agree with.
DEFAULT_ANALYSIS_PROMPT = """Analyze this image with strict visual accuracy. Prioritize observable evidence over conventional photographic descriptions. Evaluate each attribute independently, and skip any that do not apply:

* Framing and camera: shot size, and camera elevation (above, below, or at the subject's eye level). Treat elevation separately from where the subject faces.
* Subject orientation: for each main person, whether the head and body are frontal, three-quarter, or profile, and which way they turn. Examine facial asymmetry, nose direction, and how much of each cheek is visible. For objects or scenes, which way the main elements face.
* Pose and expression: posture, hands, gaze direction, mouth open or closed.
* Lighting direction: which regions are lit and which are in shadow.
* Lighting quality: hard or diffuse, based on how sharp the shadow edges are.
* Lighting color temperature: warm, neutral, or cool.
* Colors: the actual color of hair, clothing and key objects, separating the underlying color from highlights or color casts caused by the light.
* Small details: marks on the skin, jewelry, text, and small objects, with their precise location, only when clearly visible.

For each attribute give your observation, the visual evidence for it, and a confidence level (high, moderate, low). Do not invent details or default to generic photographic terminology. Mark uncertain observations as uncertain."""

ANALYSIS_NOTES_TEMPLATE = (
    "Before writing, a careful visual analysis of this exact {media} was done. Its findings:\n"
    "<analysis>\n{analysis}\n</analysis>\n"
    "Your caption must agree with every high-confidence finding above, such as which way the "
    "subject faces, camera elevation, where the light comes from and its quality and color, the "
    "colors of hair and clothing, and the location of small details. Do not fall back on stock "
    "phrases such as \"frontal\", \"eye level\" or \"soft, even lighting\" unless the analysis "
    "supports them. Treat findings marked uncertain or low confidence as optional, and do not "
    "mention the analysis itself. Describe everything else from the {media} directly."
)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def normalize_chat_url(base_url: str) -> str:
    """http://host:8080 -> http://host:8080/v1/chat/completions,
    http://host:8080/v1 -> .../v1/chat/completions, a full URL is kept."""
    from urllib.parse import urlsplit, urlunsplit

    url = (base_url or "").strip()
    if not url:
        raise ValueError("api_base_url is required for the OpenAI-compatible captioner")
    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = "http://" + url
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    explicit_chat = path.endswith("/chat/completions")
    if explicit_chat:
        path = path[:-len("/chat/completions")]
    elif not path:
        path = "/v1"
    return urlunsplit(parts._replace(path=path + "/chat/completions"))


def clean_caption(text: str) -> str:
    """Drop reasoning blocks and a dangling unclosed <think> preamble."""
    text = _THINK_RE.sub("", text or "")
    if "</think>" in text.lower():
        text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    text = re.split(r"<think>", text, maxsplit=1, flags=re.IGNORECASE)[0]
    return text.strip()


class _EndpointUnavailable(RuntimeError):
    """Endpoint-wide failure: do not repeat it for every input file."""


class CaptionTruncatedError(ValueError):
    """The endpoint stopped at max_new_tokens (finish_reason == "length")."""


class OpenAICaptionConfig(CaptionConfig):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.api_base_url = kwargs.get("api_base_url", None) or ""
        self.api_key = kwargs.get("api_key", None) or os.environ.get("AITK_CAPTION_API_KEY", "") or ""
        self.system_prompt = kwargs.get("system_prompt", None) or None
        temperature = kwargs.get("temperature", 0.2)
        self.temperature = None if temperature is None else float(temperature)
        self.concurrency = max(1, int(kwargs.get("concurrency", 2)))
        self.video_frames = max(1, int(kwargs.get("video_frames", 8)))
        self.request_timeout = float(kwargs.get("request_timeout", 300))
        self.max_retries = max(0, int(kwargs.get("max_retries", 3)))
        effort = str(kwargs.get("reasoning_effort", None) or "").strip().lower()
        if effort in ("", "default"):
            effort = None
        elif effort in ("off", "disabled", "false"):
            effort = "none"
        if effort is not None and effort not in REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {REASONING_EFFORTS} or 'default', got {effort!r}")
        self.reasoning_effort = effort
        budget = kwargs.get("thinking_budget", None)
        try:
            budget = int(budget) if budget not in (None, "") else None
        except (TypeError, ValueError):
            raise ValueError(f"thinking_budget must be a whole number of tokens, got {budget!r}") from None
        self.thinking_budget = budget if budget is not None and budget > 0 else None
        self.extra_body = kwargs.get("extra_body", None) or {}
        if not isinstance(self.extra_body, dict):
            raise ValueError("extra_body must be a mapping")
        # look-then-write: an analysis request per file before the caption request
        self.analyze_first = bool(kwargs.get("analyze_first", False))
        self.analysis_prompt = kwargs.get("analysis_prompt", None) or DEFAULT_ANALYSIS_PROMPT
        # thinking helps the looking step (it caught camera height and hair color that
        # a no-thinking pass missed); the writing step uses reasoning_effort as usual
        a_effort = str(kwargs.get("analysis_reasoning_effort", None) or "low").strip().lower()
        if a_effort in ("off", "disabled", "false"):
            a_effort = "none"
        if a_effort not in REASONING_EFFORTS:
            raise ValueError(f"analysis_reasoning_effort must be one of {REASONING_EFFORTS}, got {a_effort!r}")
        self.analysis_reasoning_effort = a_effort
        self.analysis_max_new_tokens = int(kwargs.get("analysis_max_new_tokens", None) or 1536)


class OpenAICaptioner(BaseCaptioner):
    caption_config_class = OpenAICaptionConfig

    def __init__(self, process_id: int, job, config: OrderedDict, **kwargs):
        super(OpenAICaptioner, self).__init__(process_id, job, config, **kwargs)
        self.chat_url = normalize_chat_url(self.caption_config.api_base_url)
        self.session = None

    # ---- lifecycle -------------------------------------------------------

    def load_model(self):
        import requests

        cc = self.caption_config
        self.session = requests.Session()
        if cc.api_key:
            self.session.headers["Authorization"] = f"Bearer {cc.api_key}"
        self.session.headers["Content-Type"] = "application/json"
        print(f"[AITK] Captioning through {self.chat_url} (model '{cc.model_name_or_path}', {cc.concurrency} parallel)")
        if cc.quantize or cc.low_vram or cc.compile or cc.loras:
            print("[AITK] quantize / low_vram / compile / loras are set on the server, not here; ignoring them.")

    def load_loras(self):
        return

    def maybe_compile_models(self):
        return

    # ---- request building ------------------------------------------------

    @staticmethod
    def _ext(file_path: str) -> str:
        return os.path.splitext(file_path)[1].lower().lstrip(".")

    def _image_to_data_url(self, image: Image.Image) -> str:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=92)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def _resize(self, image: Image.Image) -> Image.Image:
        max_res = self.caption_config.max_res
        if not max_res:
            return image
        max_pixels = max_res * max_res
        pixels = image.width * image.height
        if pixels > max_pixels:
            scale = (max_pixels / pixels) ** 0.5
            image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.BICUBIC)
        return image

    def _video_frames(self, file_path: str) -> List[Image.Image]:
        import cv2

        cap = cv2.VideoCapture(file_path)
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            n = self.caption_config.video_frames
            frames = []
            if total > 0:
                # centers of n equal segments, so the first and last frames are not wasted on fades
                indices = sorted({min(total - 1, int((i + 0.5) * total / n)) for i in range(n)})
                for idx in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frame = cap.read()
                    if ok:
                        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            else:
                # no frame count (some webm/mkv): read sequentially, keep the first n
                while len(frames) < n:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        finally:
            cap.release()
        if not frames:
            raise ValueError(f"could not read any frames from {file_path}")
        return [self._resize(f) for f in frames]

    def build_messages(self, file_path: str, prompt: Optional[str] = None) -> list:
        """``prompt`` replaces the configured caption prompt (used for the analysis step)."""
        cc = self.caption_config
        ext = self._ext(file_path)
        if prompt is None:
            prompt = self.resolve_prompt(cc.caption_prompt, file_path) or ""
        content = []
        if ext in IMAGE_EXTENSIONS:
            images = [self._resize(Image.open(file_path).convert("RGB"))]
        elif ext in VIDEO_EXTENSIONS:
            images = self._video_frames(file_path)
            prompt = (
                f"The following {len(images)} images are frames sampled in order from one video. "
                f"Treat them as the video.\n\n{prompt}"
            )
        else:
            raise ValueError(f"unsupported file type for the OpenAI-compatible captioner: .{ext}")
        content.append({"type": "text", "text": prompt})
        for image in images:
            content.append({"type": "image_url", "image_url": {"url": self._image_to_data_url(image)}})
        messages = []
        if cc.system_prompt:
            messages.append({"role": "system", "content": cc.system_prompt})
        messages.append({"role": "user", "content": content})
        return messages

    def build_payload(self, file_path: str, prompt: Optional[str] = None, *,
                      reasoning_effort: Optional[str] = None,
                      max_new_tokens: Optional[int] = None) -> dict:
        """``prompt`` / ``reasoning_effort`` / ``max_new_tokens`` override the caption
        config for one request (the analysis step of analyze_first uses them)."""
        cc = self.caption_config
        max_new = int(max_new_tokens if max_new_tokens is not None else cc.max_new_tokens)
        payload = {
            "model": cc.model_name_or_path,
            "messages": self.build_messages(file_path, prompt),
            "max_tokens": max_new,
            "stream": False,
        }
        if cc.temperature is not None:
            payload["temperature"] = cc.temperature
        self.apply_reasoning(payload, effort=reasoning_effort, max_new_tokens=max_new)
        payload.update(cc.extra_body)
        return payload

    def apply_reasoning(self, payload: dict, effort: Optional[str] = None,
                        max_new_tokens: Optional[int] = None) -> None:
        """Thinking control. Left untouched (server default) unless reasoning_effort is set."""
        cc = self.caption_config
        if effort is None:
            effort = cc.reasoning_effort
        if effort is None:
            return
        payload["reasoning_effort"] = effort
        if effort == "none":
            return
        budget = cc.thinking_budget or THINKING_BUDGETS[effort]
        max_new = int(max_new_tokens if max_new_tokens is not None else cc.max_new_tokens)
        # max_tokens counts reasoning too; reserve the budget on top of the caption length.
        payload["max_tokens"] = max_new + budget
        # The OpenAI API rejects unknown fields; everything else (llama.cpp, vLLM, Ollama,
        # LM Studio) ignores ones it does not support.
        if "api.openai.com" not in self.chat_url:
            payload["thinking_budget_tokens"] = budget

    # ---- request / response ---------------------------------------------

    @staticmethod
    def parse_response(data: dict, raise_on_length: bool = False) -> str:
        """``raise_on_length`` turns a caption cut off by max_new_tokens into a
        CaptionTruncatedError instead of a warning (callers that write captions
        unattended, like training-time recaption, must not keep a partial one)."""
        choices = data.get("choices") or []
        if not choices:
            raise ValueError(f"response has no choices: {str(data)[:300]}")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        caption = clean_caption(content or "")
        if not caption:
            reason = choices[0].get("finish_reason")
            raise ValueError(
                f"empty caption (finish_reason={reason}); a reasoning model may have used up max_new_tokens"
            )
        if choices[0].get("finish_reason") == "length":
            if raise_on_length:
                raise CaptionTruncatedError(
                    "caption hit max_new_tokens and was cut off; raise max_new_tokens, or set "
                    "reasoning_effort (none/low) so thinking doesn't use up the budget"
                )
            print("[AITK] Warning: caption hit max_new_tokens and may be cut off.")
        return caption

    def _post(self, payload: dict) -> dict:
        import requests

        cc = self.caption_config
        last_error = None
        for attempt in range(cc.max_retries + 1):
            if self.is_stopping:
                raise RuntimeError("stopping")
            try:
                resp = self.session.post(self.chat_url, json=payload, timeout=cc.request_timeout)
                if resp.status_code in RETRY_STATUS:
                    last_error = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                elif resp.status_code >= 400:
                    if resp.status_code in {401, 403, 404}:
                        raise _EndpointUnavailable(f"HTTP {resp.status_code}: {resp.text[:500]}")
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
                else:
                    return resp.json()
            except requests.RequestException as e:
                last_error = e
            if attempt < cc.max_retries:
                delay = min(30.0, 2.0 * (2**attempt))
                print(f"[AITK] Request failed ({last_error}); retry {attempt + 1}/{cc.max_retries} in {delay:.0f}s")
                time.sleep(delay)
        if isinstance(last_error, (requests.ConnectionError, requests.Timeout)):
            raise _EndpointUnavailable(
                f"endpoint unavailable after {cc.max_retries + 1} attempts: {last_error}"
            )
        raise RuntimeError(f"request failed after {cc.max_retries + 1} attempts: {last_error}")

    def analyze_file(self, file_path: str) -> str:
        """Step 1 of analyze_first: attribute-by-attribute findings with evidence."""
        cc = self.caption_config
        payload = self.build_payload(file_path, cc.analysis_prompt,
                                     reasoning_effort=cc.analysis_reasoning_effort,
                                     max_new_tokens=cc.analysis_max_new_tokens)
        return self.parse_response(self._post(payload), raise_on_length=True)

    def caption_prompt_with_analysis(self, file_path: str, analysis: str) -> str:
        media = "video" if self._ext(file_path) in VIDEO_EXTENSIONS else "image"
        base = (self.resolve_prompt(self.caption_config.caption_prompt, file_path) or "").rstrip()
        notes = ANALYSIS_NOTES_TEMPLATE.format(media=media, analysis=analysis.strip())
        return f"{base}\n\n{notes}\n\nFollow the output format and rules given above.".lstrip()

    def get_caption_for_file(self, file_path: str, raise_on_length: bool = False) -> Optional[str]:
        prompt = None
        if self.caption_config.analyze_first:
            try:
                prompt = self.caption_prompt_with_analysis(file_path, self.analyze_file(file_path))
            except (ValueError, RuntimeError) as e:
                if self.is_stopping:
                    raise
                # a cut-off, empty, timed-out or rejected analysis must not block
                # the caption; write it the ordinary single-step way instead. A
                # truly dead endpoint (_EndpointUnavailable) fails the caption
                # request below too, and the loop aborts the job from there.
                print(f"[AITK] analysis failed for {os.path.basename(file_path)} ({e}); "
                      "captioning it without the analysis step")
        return self.parse_response(self._post(self.build_payload(file_path, prompt)),
                                   raise_on_length=raise_on_length)

    def run_caption_loop(self):
        import tqdm as tqdm_mod

        cc = self.caption_config
        pbar = tqdm_mod.tqdm(total=len(self.file_paths), desc="Captioning files", unit="file")
        # ThreadPoolExecutor registers workers for interpreter-exit joins, even
        # if made daemonic. Own these daemon threads so sys.exit can stop promptly.
        work = queue.Queue()
        stop_workers = threading.Event()
        pending = {}
        failures = 0

        def worker():
            while True:
                task = work.get()
                if task is None:
                    return
                fut, path = task
                if stop_workers.is_set():
                    fut.cancel()
                    continue
                if not fut.set_running_or_notify_cancel():
                    continue
                try:
                    fut.set_result(self.get_caption_for_file(path))
                except BaseException as error:
                    fut.set_exception(error)

        workers = [threading.Thread(target=worker, daemon=True) for _ in range(cc.concurrency)]
        file_iter = iter(self.file_paths)

        def submit_next():
            if self.is_stopping or stop_workers.is_set():
                return
            path = next(file_iter, None)
            if path is not None:
                fut = concurrent.futures.Future()
                pending[fut] = path
                work.put((fut, path))

        def save_done(done):
            nonlocal failures
            endpoint_error = None
            for fut in done:
                path = pending.pop(fut)
                if fut.cancelled():
                    continue
                try:
                    caption = fut.result()
                    if caption is not None:
                        self.save_caption_for_file(path, caption)
                except _EndpointUnavailable as error:
                    failures += 1
                    endpoint_error = error
                except Exception as error:
                    failures += 1
                    print(f"Error captioning {path}: {error}")
                    if not isinstance(error, (RuntimeError, ValueError)):
                        traceback.print_exc()
                self.step_num += 1
                self.update_step()
                pbar.update(1)
            return endpoint_error

        try:
            for thread in workers:
                thread.start()
            for _ in workers:
                submit_next()
            while pending:
                done, _ = concurrent.futures.wait(
                    list(pending), timeout=0.2, return_when=concurrent.futures.FIRST_COMPLETED
                )
                endpoint_error = save_done(done)
                if endpoint_error is not None:
                    raise endpoint_error
                if self.is_ui_captioner:
                    self.maybe_stop()
                if self.is_stopping:
                    break
                for _ in done:
                    submit_next()
        finally:
            stop_workers.set()
            for fut in pending:
                fut.cancel()
            # Includes completions that raced with stop/KeyboardInterrupt.
            try:
                save_done([fut for fut in pending if fut.done()])
            finally:
                for _ in workers:
                    work.put(None)
                pbar.close()
        if failures:
            print(f"[AITK] {failures} file(s) failed to caption.")
        if self.file_paths and failures == len(self.file_paths):
            raise RuntimeError(f"every request to {self.chat_url} failed; check the endpoint and model name")
