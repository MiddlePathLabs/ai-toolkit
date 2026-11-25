"""Frame extraction for scoring video samples.

Video samples (e.g. minimax_h3 ``.mp4``) are scored on a fixed, deterministic
set of evenly spaced frames: never a "best frame" pick, which would bias
scores upward. Frames come from ``cv2.VideoCapture`` in BGR, the same
channel order the image path feeds the models (see docs/identity_eval.md).

Decoding is sequential (grab/retrieve), not seek-based: container seeking
lands on keyframes and is codec-dependent, so a seek can silently return a
different frame than asked for.
"""

import os
from typing import List, Optional, Tuple

import numpy as np

VIDEO_EXTENSIONS = ('.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v')

# first, quarter, middle, three-quarter, last
DEFAULT_FRAME_COUNT = 5


def is_video(path: str) -> bool:
    return path.lower().endswith(VIDEO_EXTENSIONS)


def frame_targets(total_frames: int, k: int = DEFAULT_FRAME_COUNT) -> List[int]:
    """Evenly spaced frame indices including the first and last frame.

    Deterministic and de-duplicated (short clips yield fewer than ``k``).
    """
    if total_frames <= 0 or k <= 0:
        return []
    if k == 1 or total_frames == 1:
        return [0]
    last = total_frames - 1
    return sorted({int(round(i * last / (k - 1))) for i in range(k)})


def count_frames(path: str) -> int:
    """Exact frame count by grabbing every frame (no decode).

    ``CAP_PROP_FRAME_COUNT`` comes from container metadata and can be off by
    a few frames, which would shift the "last" frame past the end.
    """
    import cv2

    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return 0
        n = 0
        while cap.grab():
            n += 1
        return n
    finally:
        cap.release()


def read_frames(path: str, k: int = DEFAULT_FRAME_COUNT) -> Tuple[int, List[Tuple[int, np.ndarray]]]:
    """``(total_frames, [(frame_index, BGR ndarray), ...])`` for the targets.

    Returns ``(0, [])`` when the file cannot be opened or decoded.
    """
    import cv2

    total = count_frames(path)
    targets = frame_targets(total, k)
    if not targets:
        return total, []
    wanted = set(targets)
    frames: List[Tuple[int, np.ndarray]] = []
    cap = cv2.VideoCapture(path)
    try:
        index = 0
        while index <= targets[-1] and cap.grab():
            if index in wanted:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    frames.append((index, frame))
            index += 1
    finally:
        cap.release()
    return total, frames


def frame_sha(video_sha: Optional[str], frame_index: int) -> Optional[str]:
    """Cache key for one frame: video content hash + frame index."""
    if video_sha is None:
        return None
    return f'{video_sha}#f{frame_index}'


def save_still(frame: np.ndarray, out_dir: str, name: str) -> Optional[str]:
    """Write a JPEG still of the representative frame for UI face crops."""
    import cv2

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    ok, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return None
    tmp = path + '.tmp'
    with open(tmp, 'wb') as handle:
        handle.write(buffer.tobytes())
    os.replace(tmp, path)
    return os.path.abspath(path)
