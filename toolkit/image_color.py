"""Colour fixes for training images, applied right after the EXIF transpose.

PIL reads pixel values as stored and ignores an embedded colour profile, so a
Display P3 (iPhone), Adobe RGB or ProPhoto photo trains duller than any viewer
shows it, and a CMYK file goes through PIL's naive CMYK->RGB. ``to_srgb``
converts such a picture to sRGB with its embedded profile.

``eight_bit`` fixes 16-bit greyscale: ``convert("RGB")`` clips every value
above 255, so a 16-bit grey PNG trains as solid white.

Ported from Fizgig's utils/upright.py (srgb, eight_bit; Apache-2.0,
Copyright 2026 Peter Neill; see docs/licenses/Fizgig-NOTICE.txt).

``color_fix_tag`` says whether a file needs either fix without decoding its
pixels (PIL reads only the header), so the latent cache key can change for
exactly the files whose pixels change and stay the same for everything else.
"""
from __future__ import annotations

import hashlib
import io
from typing import Optional

from PIL import Image

COLOR_FIX_VERSION = "v1"
_SIXTEEN_BIT_GREY = ("I;16", "I;16L", "I;16B", "I;16N", "I")

# (profile hash, mode) -> ImageCms transform, or None for an sRGB / unusable profile
_TRANSFORMS: dict = {}


def _transform_for(icc: bytes, mode: str):
    key = (hashlib.sha1(icc).digest(), mode)
    if key not in _TRANSFORMS:
        try:
            from PIL import ImageCms

            src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            desc = (ImageCms.getProfileDescription(src) or "").lower().replace(" ", "")
            if "srgb" in desc:
                _TRANSFORMS[key] = None
            else:
                _TRANSFORMS[key] = ImageCms.buildTransform(
                    src,
                    ImageCms.createProfile("sRGB"),
                    mode,
                    "RGBA" if mode == "RGBA" else "RGB",
                )
        except Exception:
            _TRANSFORMS[key] = None
    return _TRANSFORMS[key]


def needs_srgb(im: Image.Image) -> bool:
    icc = im.info.get("icc_profile")
    if not icc or im.mode not in ("RGB", "RGBA", "CMYK"):
        return False
    return _transform_for(icc, im.mode) is not None


def to_srgb(im: Image.Image) -> Image.Image:
    """The picture converted to sRGB when it carries a non-sRGB profile; otherwise
    (no profile, an sRGB profile, a profile that can't be used) the same object."""
    icc = im.info.get("icc_profile")
    if not icc or im.mode not in ("RGB", "RGBA", "CMYK"):
        return im
    transform = _transform_for(icc, im.mode)
    if transform is None:
        return im
    try:
        from PIL import ImageCms

        out = ImageCms.applyTransform(im, transform)
    except Exception:
        return im
    out.info = {k: v for k, v in im.info.items() if k != "icc_profile"}
    return out


def is_sixteen_bit_grey(im: Image.Image) -> bool:
    return im.mode in _SIXTEEN_BIT_GREY


def eight_bit(im: Image.Image) -> Image.Image:
    """16-bit (or 32-bit integer) greyscale as 8-bit greyscale over its full range;
    any other picture unchanged."""
    if im.mode not in _SIXTEEN_BIT_GREY:
        return im
    import numpy as np

    a = np.asarray(im)
    if im.mode == "I" and a.size and 0 <= a.min() and a.max() <= 255:
        return Image.fromarray(a.astype(np.uint8))
    return Image.fromarray(
        (a.astype(np.float32) / 257.0 + 0.5).clip(0, 255).astype(np.uint8)
    )


def fix_colors(im: Image.Image) -> Image.Image:
    """Both fixes, in the order they can apply (a 16-bit grey file has no RGB profile)."""
    return to_srgb(eight_bit(im))


def color_fix_tag(path: str) -> Optional[str]:
    """A short tag naming the fixes ``fix_colors`` would apply to this file, or
    None when it would leave the pixels alone. Reads only the header."""
    try:
        with Image.open(path) as im:
            parts = []
            if is_sixteen_bit_grey(im):
                parts.append("grey8")
            elif needs_srgb(im):
                parts.append("srgb")
    except Exception:
        return None
    if not parts:
        return None
    return f"{'+'.join(parts)}-{COLOR_FIX_VERSION}"
