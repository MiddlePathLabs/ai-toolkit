import sqlite3
from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file
from torchvision.transforms import ToTensor

from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.admission import collect_process_admission_diagnostics
from toolkit.config_modules import DatasetConfig, preprocess_dataset_raw_config
from toolkit.data_loader import AiToolkitDataset
from toolkit.logging_aitk import UILogger, loss_report_batching_conflict
from toolkit import safetensors_cache


def make_dataset(root, **options):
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
    config = DatasetConfig(
        folder_path=str(root), resolution=64, native_resolution=True, default_caption="test", **options
    )
    return AiToolkitDataset(config, batch_size=1, sd=model)


def test_native_buckets_keep_oriented_pixels_and_do_not_expand_resolution_presets(tmp_path):
    exif = Image.Exif()
    exif[274] = 6
    source = tmp_path / "rotated.jpg"
    Image.new("RGB", (64, 32), (180, 30, 20)).save(source, exif=exif)
    Image.new("RGB", (96, 32)).save(tmp_path / "wide.png")
    dataset = make_dataset(tmp_path)

    assert set(dataset.buckets) == {"32x64", "96x32"}
    item = next(item for item in dataset.file_list if item.path.endswith("rotated.jpg"))
    item.load_and_process_image(dataset.transform)
    with Image.open(source) as image:
        expected = ToTensor()(ImageOps.exif_transpose(image).convert("RGB")) * 2 - 1
    assert torch.equal(item.tensor, expected)
    assert len(preprocess_dataset_raw_config([{"native_resolution": True, "resolution": [64, 128]}])) == 1


def test_native_buckets_reject_invalid_geometry_and_settings(tmp_path):
    with pytest.raises(ValueError, match="native_resolution"):
        DatasetConfig(native_resolution=True, flip_x=True)
    admission = collect_process_admission_diagnostics({
        "type": "sd_trainer", "model": {"arch": "flux"},
        "datasets": [{"native_resolution": True, "flip_x": True}],
    })
    assert any(item["rule_id"] == "admission.native_resolution" for item in admission["diagnostics"])
    Image.new("RGB", (65, 32)).save(tmp_path / "unaligned.png")
    with pytest.raises(ValueError, match="aligned still image"):
        make_dataset(tmp_path)


def test_corrupt_native_latent_is_rebuilt_without_dropping_the_image(tmp_path):
    Image.new("RGB", (64, 32)).save(tmp_path / "source.png")
    dataset = make_dataset(tmp_path, cache_latents_to_disk=True)
    filename = dataset.file_list[0].get_latent_path()
    original = load_file(filename)["latent"].clone()
    with open(filename, "wb") as broken:
        broken.write(b"interrupted")
    recovered = make_dataset(tmp_path, cache_latents_to_disk=True)
    assert len(recovered.file_list) == 1
    assert torch.equal(load_file(filename)["latent"], original)


def test_interrupted_cache_replacement_preserves_the_previous_file(tmp_path, monkeypatch):
    filename = tmp_path / "cache.safetensors"
    safetensors_cache.atomic_save_file({"latent": torch.zeros(1)}, filename)

    def fail(tensors, temporary, metadata=None):
        with open(temporary, "wb") as stream:
            stream.write(b"partial")
        raise OSError("interrupted")

    monkeypatch.setattr(safetensors_cache, "save_file", fail)
    with pytest.raises(OSError, match="interrupted"):
        safetensors_cache.atomic_save_file({"latent": torch.ones(1)}, filename)
    assert load_file(filename)["latent"].item() == 0
    assert list(tmp_path.iterdir()) == [filename]


def test_prompt_cache_accepts_overlapping_tensor_views(tmp_path):
    packed = torch.arange(8)
    embeds = AdvancedPromptEmbeds()
    embeds._store = {"first": [packed[:6]], "second": [packed[2:]]}
    filename = tmp_path / "prompt.safetensors"
    embeds.save(filename)
    assert torch.equal(load_file(filename)["second"], packed[2:])


def test_loss_examples_survive_flush_and_are_replaced_on_resume(tmp_path):
    filename = str(tmp_path / "loss_log.db")
    recorder = UILogger(filename)
    row = ("image.png", "caption", 100.0, 0.25, 0, 0, 64, 32, 0, 0, 64, 32)
    for step in (1, 2, 3):
        recorder.log_training_examples([row, row])
        recorder.commit(step)
    recorder.finish()
    resumed = UILogger(filename)
    resumed.log_training_examples([row])
    resumed.commit(2)
    resumed.finish()
    with sqlite3.connect(filename) as db:
        rows = db.execute("SELECT step, item, visual_loss FROM training_examples ORDER BY step, item").fetchall()
    assert rows == [(1, 0, 0.25), (1, 1, 0.25), (2, 0, 0.25)]

@pytest.mark.parametrize("flag", ["short_and_long_captions", "single_item_batching"])
def test_loss_report_identifies_batching_modes_without_reliable_attribution(flag):
    config = SimpleNamespace(**{flag: True})
    assert loss_report_batching_conflict(config) == flag


def test_loss_report_accepts_two_encoders_for_the_same_sample_rows():
    config = SimpleNamespace(short_and_long_captions_encoder_split=True)
    assert loss_report_batching_conflict(config) is None


def test_native_buckets_accept_standardized_images(tmp_path):
    Image.new("RGB", (64, 32)).save(tmp_path / "source.png")
    dataset = make_dataset(tmp_path, standardize_images=True)
    item = dataset.file_list[0]
    item.load_and_process_image(dataset.transform)
    assert item.tensor.shape[-2:] == (32, 64)


def test_existing_loss_log_adds_nullable_crop_geometry(tmp_path):
    filename = str(tmp_path / "loss_log.db")
    with sqlite3.connect(filename) as db:
        db.executescript("""
            CREATE TABLE training_examples (
              step INTEGER, item INTEGER, path TEXT, caption TEXT, timestep REAL, visual_loss REAL,
              crop_x INTEGER, crop_y INTEGER, crop_width INTEGER, crop_height INTEGER, flip_x INTEGER, flip_y INTEGER
            );
            INSERT INTO training_examples VALUES (1, 0, 'old.png', NULL, NULL, 1, 0, 0, 64, 32, 0, 0);
        """)
        logger = UILogger(filename)
        logger.start()
        logger.finish()
        assert db.execute("SELECT timestep, resize_width, resize_height FROM training_examples").fetchone() == (
            None, None, None
        )
