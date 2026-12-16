"""Preview offload queue: the training process hands sample rounds to a second GPU.

The LEAD (the training process) never renders. At a sample step it:

  1. writes the round's sample plan (``samples/.sample-plans/<ts>_<step>.json``),
     so the UI shows placeholders for the images immediately;
  2. snapshots the weights the previews must see (the LoRA/LoKr state dict,
     under EMA eval when EMA is on) to CPU. When EMA is on and the round has
     raw_weights sample items, the raw training weights are snapshotted too;
  3. posts a job: ``job_%06d/weights.safetensors`` (plus
     ``weights_raw.safetensors`` when there is a raw snapshot) then
     ``job_%06d/job.json`` (job.json last -- its presence means the job is
     complete). The weights files are written by a background thread so the
     training step does not wait on disk.

A RENDERER (the preview-only companion, or the training-share helper in
combined mode) picks jobs oldest-first, loads the weights into its own copy of
the network, renders the round with the plan's exact timestamp (so the files
land on the planned names), and deletes the job dir. It never renders from an
EMA of its own: ``ShippedWeights`` stands in for it, so the round's EMA and raw
passes both use what the lead shipped.

Back-pressure: when more than ``MAX_BACKLOG`` jobs are pending the renderer
drops the oldest (and their plan files, so no placeholder is left hanging) --
the newest previews are the useful ones. The final round is never dropped.

Status (``status.json``, renderer-written): ``{state, pid, t, done, failed}``
where state is loading | ready | rendering | stopped | failed. The lead reads it
to decide whether offloading still works; a renderer that failed (OOM, crash)
makes the lead fall back to rendering locally.
"""

import json
import os
import shutil
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

JOB_PREFIX = "job_"
JOB_FILE = "job.json"
WEIGHTS_FILE = "weights.safetensors"
RAW_WEIGHTS_FILE = "weights_raw.safetensors"
STATUS_FILE = "status.json"
STOP_FILE = "stop.json"

MAX_BACKLOG = 2
# a renderer that has not touched status.json for this long while claiming to
# be busy is presumed hung (rendering a round heartbeats every image)
STALE_STATUS_S = 900.0


def _replace(path: str) -> None:
    for attempt in range(20):
        try:
            os.replace(path + ".tmp", path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def _write_json(path: str, data: dict) -> None:
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f)
    _replace(path)


def _read_json(path: str) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def snapshot_state_dict(network) -> Dict:
    """Detached CPU copy of the network's state dict in its own dtype."""
    return {k: v.detach().to("cpu", copy=True) for k, v in network.state_dict().items()}


class ShippedWeights:
    """Renderer-side stand-in for the trainer's EMA during one queued round.

    Sampling switches weights through ``ema.eval()`` (EMA items) and
    ``ema.train()`` (raw_weights items). The renderer does not train, so an EMA
    it built itself would hold its untrained startup weights; here the switches
    load the lead's shipped EMA and raw states instead. Without a raw state
    (the round has no raw items) ``train()`` leaves the EMA weights in place.

    Implements only the two calls ``BaseSDTrainProcess._sample`` makes on
    ``self.ema``; anything more it uses there must be added here. The caller
    has already loaded ``ema_state`` into ``network``.
    """

    def __init__(self, network, ema_state: Dict, raw_state: Optional[Dict] = None):
        self._network = network
        self._states = {"ema": ema_state, "raw": raw_state}
        self._loaded = "ema"

    def _load(self, which: str) -> None:
        state = self._states[which]
        if state is None or self._loaded == which:
            return
        self._network.load_state_dict(state, strict=False)
        self._loaded = which

    def eval(self) -> None:
        self._load("ema")

    def train(self) -> None:
        self._load("raw")


def plan_path(samples_dir: str, timestamp, step) -> str:
    return os.path.join(samples_dir, ".sample-plans", f"{timestamp}_{step}.json")


class PreviewQueue:
    """Both sides of the queue. ``queue_dir`` is private to one lead run."""

    def __init__(self, queue_dir: str, log: Callable[[str], None] = print):
        self.dir = queue_dir
        self._log = log
        self._writers: List[threading.Thread] = []
        self._write_errors: List[str] = []
        self._seq = 0

    # ------------------------------------------------------------------ lead

    def reset(self, samples_dir: Optional[str] = None) -> None:
        """Lead, at startup: clear jobs and status left by an earlier launch.

        A stale job's plan file would leave a placeholder that never fills, so
        it is removed with the job.
        """
        if os.path.isdir(self.dir):
            for name, job in self._iter_jobs():
                if samples_dir is not None and job is not None:
                    self._remove_plan(samples_dir, job)
            shutil.rmtree(self.dir, ignore_errors=True)
        os.makedirs(self.dir, exist_ok=True)

    def enqueue(self, step, is_first: bool, timestamp, state_dict: Dict, final: bool = False,
                ema: bool = False, raw_state_dict: Optional[Dict] = None) -> str:
        """Post one sample round. Returns the job dir. Non-blocking on disk.

        ``ema``: ``state_dict`` holds EMA weights. ``raw_state_dict``: the raw
        training weights, for a round with raw_weights items."""
        self._seq += 1
        job_dir = os.path.join(self.dir, f"{JOB_PREFIX}{self._seq:06d}")
        os.makedirs(job_dir, exist_ok=True)
        job = {
            "seq": self._seq, "step": step, "is_first": bool(is_first),
            "timestamp": timestamp, "final": bool(final), "posted": time.time(),
            "ema": bool(ema), "raw": raw_state_dict is not None,
        }
        files = {WEIGHTS_FILE: state_dict}
        if raw_state_dict is not None:
            files[RAW_WEIGHTS_FILE] = raw_state_dict

        def _write():
            try:
                from safetensors.torch import save_file

                for filename, state in files.items():
                    path = os.path.join(job_dir, filename)
                    save_file({k: v.contiguous() for k, v in state.items()}, path + ".tmp")
                    _replace(path)
                _write_json(os.path.join(job_dir, JOB_FILE), job)
            except Exception as e:  # surfaced by flush_writes / the next enqueue
                self._write_errors.append(f"{job_dir}: {e}")
                shutil.rmtree(job_dir, ignore_errors=True)

        t = threading.Thread(target=_write, name=f"preview-job-{self._seq}", daemon=True)
        t.start()
        self._writers = [w for w in self._writers if w.is_alive()] + [t]
        return job_dir

    def flush_writes(self, timeout_s: float = 120.0) -> List[str]:
        """Wait for posted jobs to hit disk. Returns (and clears) write errors."""
        deadline = time.time() + timeout_s
        for w in self._writers:
            w.join(max(deadline - time.time(), 0.0))
        self._writers = [w for w in self._writers if w.is_alive()]
        errors, self._write_errors = self._write_errors, []
        return errors

    def pending_count(self) -> int:
        return sum(1 for _ in self._iter_jobs())

    def renderer_status(self) -> Optional[dict]:
        return _read_json(os.path.join(self.dir, STATUS_FILE))

    def renderer_failed(self) -> Optional[str]:
        """A reason string when the renderer reported it can no longer render."""
        status = self.renderer_status()
        if status and status.get("state") == "failed":
            return str(status.get("reason") or "renderer failed")
        return None

    def wait_drained(self, timeout_s: float, alive: Callable[[], bool],
                     on_wait: Optional[Callable[[int], None]] = None) -> bool:
        """Block until every posted job is rendered (or dropped). False on
        timeout, renderer failure or a dead renderer."""
        self.flush_writes()
        deadline = time.time() + timeout_s
        last_n = -1
        while True:
            n = self.pending_count()
            if n == 0:
                return True
            if self.renderer_failed() or not alive() or time.time() >= deadline:
                return False
            if on_wait is not None and n != last_n:
                on_wait(n)
                last_n = n
            time.sleep(1.0)

    def request_stop(self) -> None:
        os.makedirs(self.dir, exist_ok=True)
        _write_json(os.path.join(self.dir, STOP_FILE), {"at": time.time()})

    # -------------------------------------------------------------- renderer

    def set_status(self, state: str, **extra) -> None:
        os.makedirs(self.dir, exist_ok=True)
        data = {"state": state, "pid": os.getpid(), "t": time.time()}
        data.update(extra)
        _write_json(os.path.join(self.dir, STATUS_FILE), data)

    def stop_requested(self) -> bool:
        return os.path.exists(os.path.join(self.dir, STOP_FILE))

    def _iter_jobs(self):
        """(dir name, job dict) for every complete job, oldest first."""
        try:
            names = sorted(n for n in os.listdir(self.dir) if n.startswith(JOB_PREFIX))
        except OSError:
            return
        for name in names:
            job = _read_json(os.path.join(self.dir, name, JOB_FILE))
            if job is not None:
                yield name, job

    def _remove_plan(self, samples_dir: str, job: dict) -> None:
        try:
            os.unlink(plan_path(samples_dir, job.get("timestamp"), job.get("step")))
        except OSError:
            pass

    def take_next(self, samples_dir: Optional[str] = None) -> Optional[Tuple[dict, Dict]]:
        """Renderer: the next job to render as (job, state_dict), or None.
        A shipped raw state is on the job as ``job["_raw_state"]`` (else None).

        Applies back-pressure first: beyond MAX_BACKLOG pending jobs the oldest
        non-final ones are dropped along with their plan files.
        """
        from safetensors.torch import load_file

        jobs = list(self._iter_jobs())
        if not jobs:
            return None
        while len(jobs) > MAX_BACKLOG:
            idx = next((i for i, (_n, j) in enumerate(jobs) if not j.get("final")), None)
            if idx is None:
                break
            name, job = jobs.pop(idx)
            self._log(
                f"[previews] falling behind: dropping the step {job.get('step')} previews "
                f"({len(jobs)} newer rounds pending)"
            )
            if samples_dir is not None:
                self._remove_plan(samples_dir, job)
            shutil.rmtree(os.path.join(self.dir, name), ignore_errors=True)
        name, job = jobs[0]
        try:
            sd = load_file(os.path.join(self.dir, name, WEIGHTS_FILE))
            raw_sd = None
            if job.get("raw"):
                raw_sd = load_file(os.path.join(self.dir, name, RAW_WEIGHTS_FILE))
        except Exception as e:
            self._log(f"[previews] could not read {name}: {e}; skipping it")
            if samples_dir is not None:
                self._remove_plan(samples_dir, job)
            shutil.rmtree(os.path.join(self.dir, name), ignore_errors=True)
            return None
        job["_name"] = name
        job["_raw_state"] = raw_sd
        return job, sd

    def finish(self, job: dict) -> None:
        shutil.rmtree(os.path.join(self.dir, job["_name"]), ignore_errors=True)

    def drop(self, job: dict, samples_dir: Optional[str] = None) -> None:
        if samples_dir is not None:
            self._remove_plan(samples_dir, job)
        self.finish(job)
