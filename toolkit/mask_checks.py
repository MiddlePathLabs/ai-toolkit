"""Check training masks once, when a dataset is built, so a bad mask is logged and skipped instead of failing or
quietly training wrong.

A mask is rejected when it:
- can't be read;
- isn't the shape of its picture (cropped after the mask was made, or made for another picture). A mask turned a
  quarter turn is accepted, because image sizes read with ``fast_image_size`` ignore EXIF rotation and the loader
  already swaps those;
- is (almost) all black, so it leaves nothing to train on;
- (``alpha_mask``) the picture has no alpha channel.

A rejected picture trains unmasked (an all-white mask), whatever the batch size. A picture with no mask file is only
counted here, not changed.

Idea and thresholds from Fizgig ``dataset/masks.py`` (``mask_problem``, ``aspect_ok``), Apache-2.0; see
``docs/licenses/Fizgig-NOTICE.txt``. Reimplemented for this loader's mask semantics (RGB -> L, ``invert_mask``, alpha).
"""
from __future__ import annotations

import os
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

MIN_COVER = 0.01          # default mean brightness (0-1) below which a mask leaves nothing to train on;
                          # a dataset can lower it (mask_min_cover, 0 turns the check off) for sparse masks
ASPECT_TOLERANCE = 0.02   # relative aspect-ratio difference allowed between a mask and its picture
MASK_EXTS = ['.jpg', '.jpeg', '.png', '.webp']  # same list the loader searches (dataloader_mixins.img_ext_list)


def find_mask(image_path: str, mask_dir: str) -> Optional[str]:
    """The mask for an image: same file name (any of MASK_EXTS) in mask_dir, or None."""
    stem = os.path.splitext(os.path.basename(image_path))[0]
    for ext in MASK_EXTS:
        candidate = os.path.join(mask_dir, stem + ext)
        if os.path.exists(candidate):
            return candidate
    return None


def aspect_ok(mask_size: Tuple[int, int], image_size: Tuple[int, int], tolerance: float = ASPECT_TOLERANCE) -> bool:
    """Is a mask (w, h) the shape of its picture (w, h), either way round? Size may differ (the mask is resized)."""
    (mw, mh), (iw, ih) = mask_size, image_size
    if min(mw, mh, iw, ih) <= 0:
        return False
    mask_ratio = mw / mh
    return any(abs(mask_ratio / r - 1.0) <= tolerance for r in (iw / ih, ih / iw))


def _has_alpha(img: Image.Image) -> bool:
    return img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)


def mask_coverage(img: Image.Image, *, alpha: bool = False, invert: bool = False) -> float:
    """Mean mask value in [0, 1], read the way the loader reads it (alpha channel, or RGB -> L, then invert)."""
    if min(img.size) >= 64:
        img = img.reduce(4)
    if alpha:
        a = np.asarray(img.convert("RGBA"), dtype=np.float32)[:, :, 3]
    else:
        a = np.asarray(img.convert("RGB").convert("L"), dtype=np.float32)
    m = a / 255.0
    if invert:
        m = 1.0 - m
    return float(m.mean())


def mask_problem(
    mask_path: str,
    image_size: Tuple[int, int],
    *,
    alpha: bool = False,
    invert: bool = False,
    min_cover: float = MIN_COVER,
) -> str:
    """Why this mask can't be used for a picture of image_size (w, h), or "" when it can.
    alpha: mask_path is the picture itself and its alpha channel is the mask."""
    try:
        with Image.open(mask_path) as im:
            # Mode, size and transparency come from the header. aspect_ok accepts either orientation and a
            # rotation doesn't change the mean, so EXIF rotation is irrelevant here and no transpose is needed.
            if alpha:
                if not _has_alpha(im):
                    return "has no alpha channel (alpha_mask is set)"
            elif not aspect_ok(im.size, image_size):
                return (f"is {im.size[0]}x{im.size[1]}, not the shape of its {image_size[0]}x{image_size[1]} picture "
                        f"(cropped after the mask was made?)")
            if min(im.size) >= 64:
                # JPEG decodes straight at 1/4 size (a no-op for other formats); the mean barely moves
                im.draft(im.mode, (im.size[0] // 4, im.size[1] // 4))
            im.load()  # a truncated or corrupt file fails here, even with the coverage check off
            cover = mask_coverage(im, alpha=alpha, invert=invert) if min_cover > 0 else None
    except Exception as e:  # noqa: BLE001 - any failure to read means unusable
        return f"can't be read ({type(e).__name__}: {e})"
    if cover is not None and cover < min_cover:
        return f"is (almost) all black (mean {cover:.4f}) - it leaves nothing to train on"
    return ""


def check_dataset_masks(
    paths: Sequence[str],
    widths: Iterable[int],
    heights: Iterable[int],
    is_video: Iterable[bool],
    dataset_config,
    log=print,
) -> Dict[str, str]:
    """Check every picture's mask once. Returns {image path: reason} for rejected masks and logs a summary.
    Does nothing unless the dataset uses mask_path or alpha_mask. Videos are skipped."""
    alpha = bool(getattr(dataset_config, "alpha_mask", False))
    mask_dir = getattr(dataset_config, "mask_path", None)
    if not alpha and mask_dir is None:
        return {}
    invert = bool(getattr(dataset_config, "invert_mask", False))
    min_cover = getattr(dataset_config, "mask_min_cover", None)
    min_cover = MIN_COVER if min_cover is None else float(min_cover)

    rejected: Dict[str, str] = {}
    missing = 0
    checked = 0
    seen = set()
    for path, w, h, video in zip(paths, widths, heights, is_video):
        if video or path in seen:
            continue
        seen.add(path)
        mask = path if alpha else find_mask(path, mask_dir)
        if mask is None:
            missing += 1
            continue
        checked += 1
        reason = mask_problem(mask, (int(w), int(h)), alpha=alpha, invert=invert, min_cover=min_cover)
        if reason:
            rejected[path] = reason

    source = "alpha channel" if alpha else f"mask folder {mask_dir}"
    if not alpha and not os.path.isdir(mask_dir):
        log(f"  -  Masks: folder {mask_dir} does not exist; all {missing} images train unmasked")
        return rejected
    log(f"  -  Masks ({source}): {checked} checked, {len(rejected)} rejected, {missing} images have no mask")
    for path, reason in rejected.items():
        log(f"  -  Mask for {os.path.basename(path)} {reason}; training it unmasked")
    if missing and not alpha:
        log(f"  -  Images without a mask get no mask tensor; in a batch with masked images they are padded with "
            f"zeros (weight 0)")
    return rejected
