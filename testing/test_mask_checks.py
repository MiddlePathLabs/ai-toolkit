"""Mask sanity checks (toolkit/mask_checks.py) and the loader's fallback for rejected or unreadable masks."""
import os

import numpy as np
import pytest
from PIL import Image

from toolkit.dataloader_mixins import MaskFileItemDTOMixin
from toolkit.mask_checks import (
    MIN_COVER, aspect_ok, check_dataset_masks, find_mask, mask_problem,
)


def _save(path, size, value=255, mode="L"):
    Image.new(mode, size, value).save(path)
    return str(path)


class _DC:
    buckets = True

    def __init__(self, mask_path=None, alpha_mask=False, invert_mask=False, mask_min_value=0.0):
        self.mask_path = mask_path
        self.alpha_mask = alpha_mask
        self.invert_mask = invert_mask
        self.mask_min_value = mask_min_value


# ---------------------------------------------------------------- aspect

def test_aspect_same_and_scaled_ok():
    assert aspect_ok((512, 768), (1024, 1536))


def test_aspect_quarter_turn_ok():
    # fast_image_size sizes ignore EXIF rotation; the loader swaps those, so accept them
    assert aspect_ok((768, 512), (1024, 1536))


def test_aspect_cropped_rejected():
    assert not aspect_ok((512, 512), (1024, 1536))


def test_aspect_zero_rejected():
    assert not aspect_ok((0, 10), (10, 10))


# ---------------------------------------------------------------- mask_problem

def test_good_mask(tmp_path):
    m = _save(tmp_path / "m.png", (64, 96))
    assert mask_problem(m, (128, 192)) == ""


def test_unreadable_mask(tmp_path):
    p = tmp_path / "m.png"
    p.write_bytes(b"not an image")
    assert "can't be read" in mask_problem(str(p), (64, 64))


def test_wrong_shape_mask(tmp_path):
    m = _save(tmp_path / "m.png", (64, 64))
    assert "not the shape" in mask_problem(m, (64, 128))


def test_black_mask(tmp_path):
    m = _save(tmp_path / "m.png", (128, 128), value=0)
    assert "all black" in mask_problem(m, (128, 128))


def test_tiny_subject_kept(tmp_path):
    a = np.zeros((128, 128), dtype=np.uint8)
    a[:32, :32] = 255  # 6.25% white, above MIN_COVER
    p = tmp_path / "m.png"
    Image.fromarray(a, "L").save(p)
    assert mask_problem(str(p), (128, 128)) == ""


def test_invert_makes_white_mask_black(tmp_path):
    m = _save(tmp_path / "m.png", (64, 64), value=255)
    assert "all black" in mask_problem(m, (64, 64), invert=True)


def test_alpha_missing_channel(tmp_path):
    img = _save(tmp_path / "i.png", (64, 64), value=(10, 20, 30), mode="RGB")
    assert "no alpha channel" in mask_problem(img, (64, 64), alpha=True)


def test_alpha_transparent_is_black(tmp_path):
    img = _save(tmp_path / "i.png", (64, 64), value=(255, 255, 255, 0), mode="RGBA")
    assert "all black" in mask_problem(img, (64, 64), alpha=True)


def test_alpha_la_ok(tmp_path):
    img = _save(tmp_path / "i.png", (64, 64), value=(128, 255), mode="LA")
    assert mask_problem(img, (64, 64), alpha=True) == ""


def test_min_cover_threshold_is_small():
    assert 0 < MIN_COVER < 0.05


# ---------------------------------------------------------------- dataset pass

def test_dataset_pass(tmp_path):
    imgs, masks = tmp_path / "img", tmp_path / "masks"
    imgs.mkdir()
    masks.mkdir()
    good = _save(imgs / "good.jpg", (64, 96), mode="RGB", value=(1, 2, 3))
    black = _save(imgs / "black.jpg", (64, 64), mode="RGB", value=(1, 2, 3))
    cropped = _save(imgs / "cropped.jpg", (64, 128), mode="RGB", value=(1, 2, 3))
    nomask = _save(imgs / "nomask.jpg", (64, 64), mode="RGB", value=(1, 2, 3))
    _save(masks / "good.png", (32, 48))
    _save(masks / "black.png", (64, 64), value=0)
    _save(masks / "cropped.webp", (64, 64))
    paths = [good, black, cropped, nomask, good]  # repeats are checked once
    sizes = [(64, 96), (64, 64), (64, 128), (64, 64), (64, 96)]
    logs = []
    rejected = check_dataset_masks(
        paths, [s[0] for s in sizes], [s[1] for s in sizes], [False] * 5,
        _DC(mask_path=str(masks)), log=logs.append,
    )
    assert set(rejected) == {black, cropped}
    assert "all black" in rejected[black]
    assert "not the shape" in rejected[cropped]
    assert any("3 checked, 2 rejected, 1 images have no mask" in line for line in logs)
    assert find_mask(cropped, str(masks)).endswith("cropped.webp")


def test_dataset_pass_skips_unmasked_dataset(tmp_path):
    logs = []
    assert check_dataset_masks(["a.jpg"], [1], [1], [False], _DC(), log=logs.append) == {}
    assert logs == []


def test_dataset_pass_skips_videos(tmp_path):
    logs = []
    out = check_dataset_masks(["v.mp4"], [64], [64], [True], _DC(alpha_mask=True), log=logs.append)
    assert out == {}


def test_dataset_pass_missing_folder(tmp_path):
    logs = []
    out = check_dataset_masks(["a.jpg"], [1], [1], [False], _DC(mask_path=str(tmp_path / "nope")), log=logs.append)
    assert out == {}
    assert "does not exist" in logs[0]


# ---------------------------------------------------------------- loader fallback

class _KwBase:
    def __init__(self, *args, **kwargs):
        pass


class _Item(MaskFileItemDTOMixin, _KwBase):
    def __init__(self, dataset_config, path, mask_rejected=None):
        self.dataset_config = dataset_config
        super().__init__(dataset_config=dataset_config, path=path, mask_rejected=mask_rejected)
        self.scale_to_width, self.scale_to_height = 64, 32
        self.crop_width, self.crop_height = 64, 32
        self.crop_x = self.crop_y = 0
        self.flip_x = self.flip_y = False
        self.aug_replay_spatial_transforms = None


def _item(tmp_path, mask_value=0, rejected=False, invert=False, min_value=0.0):
    imgs, masks = tmp_path / "img", tmp_path / "masks"
    imgs.mkdir()
    masks.mkdir()
    img = _save(imgs / "p.jpg", (64, 32), mode="RGB", value=(1, 2, 3))
    _save(masks / "p.png", (64, 32), value=mask_value)
    dc = _DC(mask_path=str(masks), invert_mask=invert, mask_min_value=min_value)
    return _Item(dc, img, mask_rejected={img: "is (almost) all black"} if rejected else None)


def test_rejected_mask_trains_unmasked(tmp_path):
    item = _item(tmp_path, mask_value=0, rejected=True, invert=True)
    assert item.has_mask_image and item.mask_rejected_reason
    item.load_mask_image()
    assert item.mask_tensor.shape == (1, 32, 64)
    assert float(item.mask_tensor.min()) == pytest.approx(1.0)


def test_not_rejected_mask_is_used(tmp_path):
    item = _item(tmp_path, mask_value=0, min_value=0.1)
    assert item.mask_rejected_reason is None
    item.load_mask_image()
    assert float(item.mask_tensor.max()) == pytest.approx(0.1, abs=1e-3)


def test_mask_deleted_after_build_falls_back(tmp_path):
    item = _item(tmp_path, mask_value=0)
    os.remove(item.mask_path)
    item.load_mask_image()  # used to raise UnboundLocalError
    assert float(item.mask_tensor.min()) == pytest.approx(1.0)


# ---------------------------------------------------------------- real dataset build

def test_real_dataset_build_passes_rejections_to_items(tmp_path, capsys):
    import torch
    from types import SimpleNamespace
    from toolkit.config_modules import DatasetConfig
    from toolkit.data_loader import AiToolkitDataset

    imgs, masks = tmp_path / "img", tmp_path / "masks"
    imgs.mkdir()
    masks.mkdir()
    good = _save(imgs / "good.png", (128, 128), mode="RGB", value=(9, 9, 9))
    bad = _save(imgs / "bad.png", (128, 128), mode="RGB", value=(9, 9, 9))
    half = np.zeros((128, 128), dtype=np.uint8)
    half[:, :64] = 255
    Image.fromarray(half, "L").save(masks / "good.png")
    _save(masks / "bad.png", (128, 128), value=0)

    model = SimpleNamespace(
        arch="test", unet=None, vae=None, adapter=None, load_rgba=False,
        is_xl=True, is_vega=False, is_ssd=False,
        device="cpu", device_torch=torch.device("cpu"), torch_dtype=torch.float32,
        use_raw_control_images=False, encode_control_in_text_embeddings=False,
        te_padding_side="right", get_bucket_divisibility=lambda: 16,
        get_latent_space_version=lambda: "test",
        get_text_embedding_space_version=lambda: "test",
        encode_images=lambda pixels: pixels,
        set_device_state_preset=lambda preset: None,
        restore_device_state=lambda: None,
    )
    config = DatasetConfig(folder_path=str(imgs), resolution=64, default_caption="test", mask_path=str(masks))
    ds = AiToolkitDataset(config, batch_size=1, sd=model)
    out = capsys.readouterr().out
    assert "2 checked, 1 rejected, 0 images have no mask" in out
    ds.setup_epoch()
    by_path = {}
    for pos in range(len(ds.file_list)):
        item = ds.file_list[pos]
        item.aug_replay_spatial_transforms = None
        item.load_mask_image()
        by_path[item.path] = item
    assert by_path[bad].mask_rejected_reason
    assert float(by_path[bad].mask_tensor.min()) == pytest.approx(1.0)
    assert by_path[good].mask_rejected_reason is None
    assert float(by_path[good].mask_tensor.min()) == pytest.approx(0.0, abs=0.02)


# ---------------------------------------------------------------- min cover knob, decode, lookup

def _sparse_mask(path, size=128, side=8):
    a = np.zeros((size, size), dtype=np.uint8)
    a[:side, :side] = 255  # 0.39% white, below the default MIN_COVER
    Image.fromarray(a, "L").save(path)
    return str(path)


def test_min_cover_can_be_lowered_or_turned_off(tmp_path):
    m = _sparse_mask(tmp_path / "m.png")
    assert "all black" in mask_problem(m, (128, 128))
    assert mask_problem(m, (128, 128), min_cover=0.001) == ""
    assert mask_problem(m, (128, 128), min_cover=0) == ""


def test_dataset_pass_reads_mask_min_cover(tmp_path):
    imgs, masks = tmp_path / "img", tmp_path / "masks"
    imgs.mkdir()
    masks.mkdir()
    img = _save(imgs / "a.jpg", (128, 128), mode="RGB", value=(1, 2, 3))
    _sparse_mask(masks / "a.png")
    dc = _DC(mask_path=str(masks))
    assert check_dataset_masks([img], [128], [128], [False], dc, log=lambda *_: None)
    dc.mask_min_cover = 0
    assert check_dataset_masks([img], [128], [128], [False], dc, log=lambda *_: None) == {}


def test_dataset_config_mask_min_cover(tmp_path):
    from toolkit.config_modules import DatasetConfig

    assert DatasetConfig(dataset_path=str(tmp_path)).mask_min_cover is None
    assert DatasetConfig(dataset_path=str(tmp_path), mask_min_cover="0.002").mask_min_cover == 0.002


def test_off_check_still_rejects_corrupt_file(tmp_path):
    good = tmp_path / "g.png"
    _save(good, (128, 128))
    bad = tmp_path / "m.png"
    bad.write_bytes(good.read_bytes()[:60])  # header intact, pixel data cut off
    assert "can't be read" in mask_problem(str(bad), (128, 128), min_cover=0)


def test_large_jpeg_mask_coverage_through_draft(tmp_path):
    a = np.zeros((512, 512), dtype=np.uint8)
    a[:, :256] = 255  # half white
    p = tmp_path / "m.jpg"
    Image.fromarray(a, "L").save(p, quality=95)
    assert mask_problem(str(p), (1024, 1024)) == ""
    with Image.open(p) as im:
        im.draft(im.mode, (128, 128))
        im.load()
        from toolkit.mask_checks import mask_coverage
        assert mask_coverage(im) == pytest.approx(0.5, abs=0.02)


def test_exif_rotated_mask_is_accepted(tmp_path):
    # stored 64x128 with "rotate 90" EXIF: the picture is 128x64 once upright
    p = tmp_path / "m.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("L", (64, 128), 255).save(p, exif=exif.tobytes())
    assert mask_problem(str(p), (128, 64)) == ""
    assert mask_problem(str(p), (64, 128)) == ""


def test_mask_exts_match_loader_list():
    from toolkit.dataloader_mixins import img_ext_list
    from toolkit.mask_checks import MASK_EXTS

    assert MASK_EXTS == img_ext_list
