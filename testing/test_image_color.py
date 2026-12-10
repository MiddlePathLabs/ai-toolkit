import io

import numpy as np
import pytest
from PIL import Image, ImageCms

from toolkit.image_color import color_fix_tag, eight_bit, fix_colors, to_srgb


def _lab_profile_bytes():
    # a profile that is certainly not sRGB and that LittleCMS can build in memory
    prof = ImageCms.ImageCmsProfile(ImageCms.createProfile("LAB"))
    return prof.tobytes()


def test_srgb_profile_is_untouched():
    im = Image.new("RGB", (4, 4), (200, 50, 50))
    im.info["icc_profile"] = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    assert to_srgb(im) is im


def test_no_profile_is_untouched(tmp_path):
    im = Image.new("RGB", (4, 4), (10, 20, 30))
    assert to_srgb(im) is im
    p = tmp_path / "plain.png"
    im.save(p)
    assert color_fix_tag(str(p)) is None


def test_unusable_profile_is_untouched():
    im = Image.new("RGB", (4, 4), (10, 20, 30))
    im.info["icc_profile"] = b"not a profile"
    assert to_srgb(im) is im


def test_cmyk_with_profile_converts_or_passes_through():
    # CMYK through a profile needs a CMYK profile; without one we must not crash
    im = Image.new("CMYK", (2, 2), (0, 255, 255, 0))
    im.info["icc_profile"] = _lab_profile_bytes()
    out = to_srgb(im)
    assert out is im or out.mode == "RGB"


def test_sixteen_bit_grey_keeps_its_range(tmp_path):
    a = np.array([[0, 32768, 65535]], dtype=np.uint16)
    im = Image.fromarray(a)
    assert im.mode.startswith("I;16")
    out = eight_bit(im)
    assert out.mode == "L"
    assert list(np.asarray(out)[0]) == [0, 128, 255]
    # the naive path clips to white: the bug this fixes
    assert np.asarray(im.convert("RGB"))[0, 1, 0] == 255

    p = tmp_path / "grey16.png"
    im.save(p)
    assert color_fix_tag(str(p)) == "grey8-v1"
    with Image.open(p) as reread:
        fixed = fix_colors(reread)
        assert np.asarray(fixed.convert("RGB"))[0, 1, 0] == 128


def test_eight_bit_values_held_as_int32():
    a = np.array([[0, 100, 255]], dtype=np.int32)
    im = Image.fromarray(a)
    assert im.mode == "I"
    out = eight_bit(im)
    assert list(np.asarray(out)[0]) == [0, 100, 255]


def _icc_wide_gamut_profile(description="Wide Gamut Test RGB"):
    """A minimal ICC v2 matrix/TRC RGB profile with ProPhoto-like primaries
    (D50 PCS colorants), gamma 1.8 - an RGB profile that is not sRGB."""
    import struct

    def s15(v):
        return struct.pack(">i", int(round(v * 65536)))

    def xyz(x, y, z):
        return b"XYZ " + b"\x00" * 4 + s15(x) + s15(y) + s15(z)

    def curv(gamma):
        return b"curv" + b"\x00" * 4 + struct.pack(">I", 1) + struct.pack(">H", int(gamma * 256)) + b"\x00\x00"

    def desc(text):
        t = text.encode("ascii") + b"\x00"
        body = b"desc" + b"\x00" * 4 + struct.pack(">I", len(t)) + t
        body += b"\x00" * 4 + b"\x00" * 4  # unicode lang + count
        body += b"\x00" * 2 + b"\x00" + b"\x00" * 67  # scriptcode
        return body

    def text(t):
        return b"text" + b"\x00" * 4 + t.encode("ascii") + b"\x00"

    tags = [
        (b"desc", desc(description)),
        (b"cprt", text("test")),
        (b"wtpt", xyz(0.9642, 1.0, 0.8249)),
        (b"rXYZ", xyz(0.7977, 0.2880, 0.0)),
        (b"gXYZ", xyz(0.1352, 0.7119, 0.0)),
        (b"bXYZ", xyz(0.0313, 0.0001, 0.8249)),
        (b"rTRC", curv(1.8)),
        (b"gTRC", curv(1.8)),
        (b"bTRC", curv(1.8)),
    ]
    header_len, table_len = 128, 4 + 12 * len(tags)
    offset = header_len + table_len
    table, data = b"", b""
    for sig, body in tags:
        while (offset + len(data)) % 4:
            data += b"\x00"
        table += sig + struct.pack(">II", offset + len(data), len(body))
        data += body
    size = offset + len(data)
    header = struct.pack(">I", size) + b"\x00" * 4 + struct.pack(">I", 0x02100000)
    header += b"mntr" + b"RGB " + b"XYZ " + b"\x00" * 12 + b"acsp" + b"\x00" * 24
    header += struct.pack(">I", 0)  # rendering intent
    header += s15(0.9642) + s15(1.0) + s15(0.8249)  # PCS illuminant
    header += b"\x00" * (128 - len(header))
    return header + struct.pack(">I", len(tags)) + table + data


def test_wide_gamut_png_is_converted(tmp_path):
    icc = _icc_wide_gamut_profile()
    prof = ImageCms.ImageCmsProfile(io.BytesIO(icc))
    assert "srgb" not in ImageCms.getProfileDescription(prof).lower()

    im = Image.new("RGB", (1, 1), (180, 120, 100))
    path = tmp_path / "wide.png"
    im.save(path, icc_profile=icc)
    assert color_fix_tag(str(path)) == "srgb-v1"
    with Image.open(path) as reread:
        out = fix_colors(reread)
    assert out.mode == "RGB"
    assert "icc_profile" not in out.info
    r, g, b = out.getpixel((0, 0))
    # the same numbers in a wider gamut are a more saturated colour: in sRGB
    # numbers the red-blue spread grows
    assert (r - b) > (180 - 100)


def test_rgba_keeps_alpha(tmp_path):
    icc = _icc_wide_gamut_profile()
    im = Image.new("RGBA", (1, 1), (180, 120, 100, 77))
    path = tmp_path / "wide_rgba.png"
    im.save(path, icc_profile=icc)
    with Image.open(path) as reread:
        out = fix_colors(reread)
    assert out.mode == "RGBA"
    assert out.getpixel((0, 0))[3] == 77


def test_srgb_described_profile_gets_no_tag(tmp_path):
    im = Image.new("RGB", (1, 1), (1, 2, 3))
    path = tmp_path / "srgb.png"
    im.save(path, icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    assert color_fix_tag(str(path)) is None


# ---- dataset wiring -------------------------------------------------------------------------------------------
def _dto(path, **cfg):
    from toolkit.config_modules import DatasetConfig
    from toolkit.data_transfer_object.data_loader import FileItemDTO

    config = DatasetConfig(dataset_path=str(path.parent), resolution=64, **cfg)
    return FileItemDTO(path=str(path), dataset_config=config)


def test_latent_key_gains_tag_only_for_fixed_files(tmp_path):
    wide = tmp_path / "wide.png"
    Image.new("RGB", (64, 64), (180, 120, 100)).save(wide, icc_profile=_icc_wide_gamut_profile())
    plain = tmp_path / "plain.png"
    Image.new("RGB", (64, 64), (180, 120, 100)).save(plain)

    assert _dto(wide).get_latent_info_dict()["color_fix"] == "srgb-v1"
    assert "color_fix" not in _dto(plain).get_latent_info_dict()
    assert "color_fix" not in _dto(wide, color_fix=False).get_latent_info_dict()


def test_color_fix_defaults_off_for_paired_datasets(tmp_path):
    from toolkit.config_modules import DatasetConfig

    assert DatasetConfig(dataset_path=str(tmp_path), control_from_same_folder=True).color_fix is False

    assert DatasetConfig(dataset_path=str(tmp_path)).color_fix is True
    assert DatasetConfig(dataset_path=str(tmp_path), control_path=str(tmp_path)).color_fix is False
    assert DatasetConfig(dataset_path=str(tmp_path), inpaint_path=str(tmp_path)).color_fix is False
    assert DatasetConfig(dataset_path=str(tmp_path), control_path=str(tmp_path), color_fix=True).color_fix is True
