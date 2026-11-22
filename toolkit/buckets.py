import math
from typing import TypedDict
from collections.abc import Mapping


class BucketResolution(TypedDict):
    width: int
    height: int


def native_resolution_conflicts(dataset: Mapping) -> list[str]:
    conflicts = []
    if not dataset.get("buckets", True):
        conflicts.append("buckets")
    if dataset.get("scale", 1.0) != 1.0:
        conflicts.append("scale")
    for name in ("random_scale", "random_crop", "square_crop", "flip_x", "flip_y", "augments",
                 "augmentations", "fast_image_size", "auto_frame_count",
                 "do_audio", "do_i2v"):
        if dataset.get(name):
            conflicts.append(name)
    if dataset.get("type", "image") != "image":
        conflicts.append("type")
    if dataset.get("num_frames", 1) != 1:
        conflicts.append("num_frames")
    return conflicts


def get_resolution(width, height):
    num_pixels = width * height
    # determine same number of pixels for square image
    square_resolution = int(num_pixels**0.5)
    return square_resolution


def clip_target_resolution(megapixels) -> int:
    """The bucket-area budget for a clip pixel budget in megapixels: the side
    of the square with that area (``get_bucket_for_image_size`` treats its
    ``resolution`` as an area budget of resolution^2, so no extra rounding is
    needed). Floored so a typo'd 0.0025 cannot degenerate the bucket."""
    return max(64, int(math.sqrt(float(megapixels or 0) * 1e6)))


def get_bucket_for_image_size(
    width: int, height: int, resolution: int = 512, divisibility: int = 8
) -> BucketResolution:
    total_pixels = width * height
    max_pixels = resolution * resolution

    target_pixels = min(total_pixels, max_pixels)

    scaler = (target_pixels / total_pixels) ** 0.5
    w_raw = (width * scaler) / divisibility
    h_raw = (height * scaler) / divisibility

    candidates = [
        (math.floor(w_raw) * divisibility, math.floor(h_raw) * divisibility),
        (math.floor(w_raw) * divisibility, math.ceil(h_raw) * divisibility),
        (math.ceil(w_raw) * divisibility, math.floor(h_raw) * divisibility),
        (math.ceil(w_raw) * divisibility, math.ceil(h_raw) * divisibility),
    ]
    capped = [(w, h) for w, h in candidates if w > 0 and h > 0 and w * h <= max_pixels]
    if not capped:
        capped = [
            (
                max(divisibility, math.floor(w_raw) * divisibility),
                max(divisibility, math.floor(h_raw) * divisibility),
            )
        ]

    new_width, new_height = min(
        capped, key=lambda wh: abs(wh[0] * wh[1] - target_pixels)
    )

    return {"width": new_width, "height": new_height}
