"""Second-GPU companion: one extra process the training job starts on another GPU.

A training job (the LEAD) can hand work to a second GPU in three modes,
selected by the process-level ``companion`` block:

  * ``helper``          -- training share (toolkit/training_share.py): the
                           companion trains part of every round and the lead
                           merges its weight change. Adaptive split, catch-up on.
  * ``previews``        -- preview offload (toolkit/preview_queue.py): the
                           companion renders every sample round; the lead never
                           stops training to sample.
  * ``helper_previews`` -- both on one card: the helper trains its share AND
                           renders the sample rounds (between its own steps).

The lead owns the companion's lifetime: it builds the companion's config from
its own (same model, dataset and sample prompts), launches ``run.py`` on the
companion GPU, and stops it when the run ends. The companion watches the
lead's pid and exits on its own if the lead disappears (UI stop, crash), so a
companion never outlives its job.

Everything the companion writes lives under ``<lead save_root>/.companion/``
(share dir, preview queue, its own run folder and log), which the lead wipes
at every start -- a stopped-and-resumed job never sees stale protocol files.
"""

import copy
import os
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable, Optional

MODES = ("off", "helper", "previews", "helper_previews")
HELPER_MODES = ("helper", "helper_previews")
PREVIEW_MODES = ("previews", "helper_previews")

COMPANION_DIRNAME = ".companion"
COMPANION_RUN_NAME = "companion"
LOG_NAME = "log.txt"
CONFIG_NAME = "companion_config.json"


class CompanionConfig:
    """Process-level ``companion`` block on the LEAD's config."""

    def __init__(self, **kwargs):
        self.mode: str = str(kwargs.get("mode", "off") or "off").lower()
        gpu = kwargs.get("gpu", None)
        self.gpu: Optional[str] = None if gpu is None or str(gpu).strip() == "" else str(gpu).strip()
        # helper modes: the helper's initial share of each round (adaptive
        # moves it toward equal wall-clock from round 2 on)
        self.frac: float = float(kwargs.get("frac", 0.5))
        self.seed: int = int(kwargs.get("seed", 42))
        self.timeout_s: float = float(kwargs.get("timeout_s", 900.0))
        # previews: how long the lead waits at the end of the run for the
        # companion to finish the last sample rounds before giving up on them
        self.drain_timeout_s: float = float(kwargs.get("drain_timeout_s", 1800.0))
        # previews mode only: transformer qtype on the companion when it should
        # differ from the lead's (a smaller card than the one that trains).
        # None = same as the lead.
        self.preview_qtype: Optional[str] = kwargs.get("preview_qtype", None) or None

        if self.mode not in MODES:
            raise ValueError(f"companion.mode must be one of {MODES}, got {self.mode!r}")
        if not self.enabled:
            return
        if self.gpu is None:
            raise ValueError("companion.gpu is required when companion.mode is not 'off'")
        if "," in self.gpu:
            raise ValueError(f"companion.gpu must be a single GPU index, got {self.gpu!r}")
        if not 0.0 < self.frac < 1.0:
            raise ValueError(f"companion.frac must be in (0, 1), got {self.frac}")
        if self.preview_qtype is not None:
            if not isinstance(self.preview_qtype, str):
                raise ValueError(
                    f"companion.preview_qtype must be a qtype string, got {self.preview_qtype!r}"
                )
            if self.mode != "previews":
                raise ValueError(
                    "companion.preview_qtype needs companion.mode 'previews': a training helper "
                    "must train on the same base weights as the lead"
                )

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def trains(self) -> bool:
        return self.mode in HELPER_MODES

    @property
    def renders(self) -> bool:
        return self.mode in PREVIEW_MODES


class CompanionWorkerConfig:
    """Process-level ``companion_worker`` block on the COMPANION's config
    (written by the lead; never set by hand)."""

    def __init__(self, **kwargs):
        self.mode: str = str(kwargs.get("mode", "previews"))
        self.queue_dir: Optional[str] = kwargs.get("queue_dir")
        self.samples_dir: Optional[str] = kwargs.get("samples_dir")
        self.lead_pid: int = int(kwargs.get("lead_pid", 0) or 0)

    @property
    def trains(self) -> bool:
        return self.mode in HELPER_MODES

    @property
    def renders(self) -> bool:
        return self.mode in PREVIEW_MODES


# Archs whose text encoder is skipped on the companion only through the
# cached-embedding deferral path, with the VRAM the companion needs when that
# path is off (transformer + text encoder resident at once). MiniMax-H3: int8
# transformer ~16 GB + nvfp4 32B Qwen3-VL ~21 GB, plus VAEs and activations.
TE_RESIDENT_MIN_MIB = {
    "minimax_h3": 48 * 1024,
}


def gpu_total_mib(gpu: str) -> Optional[int]:
    """Total memory of a GPU by its PCI-ordered index (the order the companion
    launches with), or None when nvidia-smi can't answer."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        )
        if out.returncode != 0:
            return None
        return int(float(out.stdout.strip().splitlines()[0]))
    except Exception:
        return None


def text_encoder_deferred(cache_text_embeddings: bool, train_text_encoder: bool) -> bool:
    """True when the trainer skips loading the text encoder up front because
    every embedding comes from the cache (BaseSDTrainProcess sets
    sd.defer_text_encoder on exactly this condition). A trained text encoder
    always loads, cached embeddings or not."""
    return bool(cache_text_embeddings) and not bool(train_text_encoder)


def check_companion_text_encoder_fit(cfg: CompanionConfig, arch: Optional[str],
                                     cache_text_embeddings: bool, train_text_encoder: bool,
                                     total_mib_fn: Callable[[str], Optional[int]] = gpu_total_mib) -> None:
    """Fail before the model loads when the companion would have to hold the
    text encoder and its GPU can't.

    The companion copies the lead's train config. Unless the text encoder is
    deferred (cached embeddings, text encoder not trained) it loads the full
    text encoder next to the transformer, which on
    MiniMax-H3 OOMs a 32 GB card minutes into startup. Unknown GPU memory
    (nvidia-smi missing) skips the check rather than blocking the run."""
    if cfg is None or not cfg.enabled or text_encoder_deferred(cache_text_embeddings, train_text_encoder):
        return
    base_arch = (arch or "").split(":")[0]
    need = TE_RESIDENT_MIN_MIB.get(base_arch)
    if need is None:
        return
    total = total_mib_fn(cfg.gpu)
    if total is None or total >= need:
        return
    if train_text_encoder:
        why = "train.train_text_encoder is on, so"
        fix = ("Turn off train.train_text_encoder and turn on Cache Text Embeddings "
               "(train.cache_text_embeddings: true)")
    else:
        why = "train.cache_text_embeddings is off, so"
        fix = ("Turn on Cache Text Embeddings (train.cache_text_embeddings: true) so the "
               "companion reads cached embeddings instead")
    raise ValueError(
        f"companion GPU {cfg.gpu} has {total / 1024:.0f} GiB, but {why} the companion must "
        f"load the {base_arch} text encoder next to the transformer (~{need // 1024} GiB) "
        f"and will run out of memory. {fix}, or set companion.mode to 'off'."
    )


def companion_root(lead_save_root: str) -> str:
    return os.path.join(lead_save_root, COMPANION_DIRNAME)


def share_dir(lead_save_root: str) -> str:
    return os.path.join(companion_root(lead_save_root), "share")


def queue_dir(lead_save_root: str) -> str:
    return os.path.join(companion_root(lead_save_root), "previews")


def lead_share_block(cfg: CompanionConfig, lead_save_root: str) -> dict:
    """The ``share`` block the lead runs with in a helper mode."""
    return {
        "enabled": True, "role": "lead", "dir": share_dir(lead_save_root),
        "frac": cfg.frac, "seed": cfg.seed, "timeout_s": cfg.timeout_s,
        "adaptive": True, "catch_up": True, "wait_for_join": True,
    }


def apply_preview_qtype(model: dict, qtype: str) -> None:
    """Quantize the companion's transformer to ``qtype``, leaving its text
    encoder exactly as the lead has it."""
    # ModelConfig defaults quantize_te to quantize, so pin it before changing that
    model.setdefault("quantize_te", model.get("quantize", False))
    model["quantize"] = True
    model["qtype"] = qtype
    # the convrot8 extras are validated against qtype, and the w8a8 backward
    # only matters for training
    model.pop("convrot8_backward", None)
    if qtype != "convrot8":
        model.pop("convrot8_backend", None)
        model.pop("convrot8_backend_strict", None)


def build_companion_config(raw_job_config: dict, cfg: CompanionConfig, lead_save_root: str,
                           lead_pid: int) -> dict:
    """The companion's run.py config, derived from the lead's full job config.

    Same model, quantization, network, datasets and sample prompts -- so the
    helper trains the same recipe and preview renders match what the lead
    would have produced (``preview_qtype`` deliberately gives up that match to
    fit a smaller card). Everything that writes artifacts (saves, samples on a
    cadence, logging backends, the UI database) is turned off; the companion's
    own run folder sits under the lead's ``.companion`` dir.
    """
    out = copy.deepcopy(raw_job_config)
    config = out["config"]
    config["name"] = COMPANION_RUN_NAME
    proc = config["process"][0]
    if proc.get("type") == "ui_trainer":
        # UITrainer requires a UI job id; the companion has none on purpose
        proc["type"] = "diffusion_trainer"
    proc["training_folder"] = companion_root(lead_save_root)
    if "name" in proc:
        # a process-level name overrides config.name for the run folder
        proc["name"] = COMPANION_RUN_NAME
    for key in ("companion", "sqlite_db_path", "share"):
        proc.pop(key, None)

    proc["companion_worker"] = {
        "mode": cfg.mode,
        "queue_dir": queue_dir(lead_save_root),
        "samples_dir": os.path.join(lead_save_root, "samples"),
        "lead_pid": int(lead_pid),
    }

    save = proc.setdefault("save", {})
    save["save_every"] = 0
    save["push_to_hub"] = False

    train = proc.setdefault("train", {})
    train["skip_first_sample"] = True
    train["force_first_sample"] = False
    # renderers need the sample prompt cache, which is skipped when sampling is
    # disabled; the loop cadence is turned off below instead
    train["disable_sampling"] = not cfg.renders
    sample = proc.get("sample")
    if isinstance(sample, dict):
        sample["sample_every"] = 0

    if cfg.trains:
        proc["share"] = {
            "enabled": True, "role": "helper", "dir": share_dir(lead_save_root),
            "frac": cfg.frac, "seed": cfg.seed, "timeout_s": cfg.timeout_s,
            "adaptive": True, "catch_up": True,
        }

    # a companion compiles nothing: previews render eager and the helper's
    # steps would pay the compile warm-up for little gain on a share round
    model = proc.get("model")
    if isinstance(model, dict):
        model["compile"] = False
        model["block_compile"] = False
        # rejected by ModelConfig unless both keys above are on
        model["block_compile_with_checkpointing"] = False
        if cfg.preview_qtype is not None:
            apply_preview_qtype(model, cfg.preview_qtype)

    logging_cfg = proc.get("logging")
    if isinstance(logging_cfg, dict):
        logging_cfg["use_wandb"] = False
        logging_cfg["use_ui_logger"] = False
    return out


def reset_companion_dir(lead_save_root: str) -> str:
    """Wipe ``.companion`` (keeping the previous log as log_prev.txt)."""
    root = companion_root(lead_save_root)
    prev_log = None
    log_path = os.path.join(root, LOG_NAME)
    if os.path.exists(log_path):
        try:
            with open(log_path, "rb") as f:
                prev_log = f.read()[-2_000_000:]
        except OSError:
            prev_log = None
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root, exist_ok=True)
    if prev_log:
        try:
            with open(os.path.join(root, "log_prev.txt"), "wb") as f:
                f.write(prev_log)
        except OSError:
            pass
    return root


def _toolkit_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class CompanionProcess:
    """Lead-side handle on the running companion."""

    def __init__(self, cfg: CompanionConfig, lead_save_root: str, log: Callable[[str], None] = print):
        self.cfg = cfg
        self.lead_save_root = lead_save_root
        self.root = companion_root(lead_save_root)
        self._log = log
        self.proc: Optional[subprocess.Popen] = None
        self._log_file = None
        self._exit_reported = False

    def launch(self, raw_job_config: dict) -> None:
        import json

        derived = build_companion_config(raw_job_config, self.cfg, self.lead_save_root, os.getpid())
        os.makedirs(self.root, exist_ok=True)
        config_path = os.path.join(self.root, CONFIG_NAME)
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(derived, f, indent=2)

        env = dict(os.environ)
        # the companion is not a UI job: without a job id it never touches the
        # job's database row (status, step, stop flags belong to the lead)
        for key in ("AITK_JOB_ID",):
            env.pop(key, None)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(self.cfg.gpu)
        env["PYTHONUNBUFFERED"] = "1"
        env["AITK_COMPANION_LEAD_PID"] = str(os.getpid())

        log_path = os.path.join(self.root, LOG_NAME)
        self._log_file = open(log_path, "ab", buffering=0)
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(
            [sys.executable, os.path.join(_toolkit_root(), "run.py"), config_path],
            cwd=_toolkit_root(), env=env, stdin=subprocess.DEVNULL,
            stdout=self._log_file, stderr=subprocess.STDOUT, **kwargs,
        )
        self._log(
            f"[companion] started {self.cfg.mode} on GPU {self.cfg.gpu} (pid {self.proc.pid}); "
            f"log: {log_path}"
        )

    def alive(self) -> bool:
        if self.proc is None:
            return False
        code = self.proc.poll()
        if code is None:
            return True
        if not self._exit_reported:
            self._exit_reported = True
            self._log(
                f"[companion] exited with code {code}; see {os.path.join(self.root, LOG_NAME)}"
            )
        return False

    def stop(self, grace_s: float = 20.0) -> None:
        """Ask the companion to finish, then make sure it is gone."""
        if self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            # access denied still means it exists; a missing pid fails with 87
            return ctypes.get_last_error() == 5
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def start_lead_watchdog(lead_pid: int, interval_s: float = 3.0, log: Callable[[str], None] = print) -> None:
    """Companion side: exit as soon as the lead process is gone."""
    if lead_pid <= 0:
        return

    def _watch():
        while True:
            time.sleep(interval_s)
            if not _pid_alive(lead_pid):
                log(f"[companion] lead process {lead_pid} is gone; exiting")
                os._exit(0)

    threading.Thread(target=_watch, name="companion-lead-watchdog", daemon=True).start()
