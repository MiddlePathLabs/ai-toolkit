"""Loss Report triage: adaptive-lr windows in loss_log.db, raw-loss columns, and caption-edit
replay on resume when auto-recaption is off."""
import json
import sqlite3
from types import SimpleNamespace

from toolkit.logging_aitk import UILogger
from toolkit.loss_watch import PerImageAdaptiveLR


def _row(raw=None):
    base = ("image.png", "caption", 500.0, 0.25, 0, 0, 64, 32, 0, 0, 64, 32)
    return base if raw is None else (*base, raw, 0.5, 512)


def test_window_is_written_without_a_pending_commit_and_pruned_on_resume(tmp_path):
    filename = str(tmp_path / "loss_log.db")
    logger = UILogger(filename)
    for step in (1, 2, 3):
        logger.log_training_examples([_row(0.2), _row()])
        logger.commit(step)
    verdict = ("a.png", "stuck", 0.5, 0.3, 0.9, 0, 4, 1)
    logger.log_adaptive_lr_window(2, 1, "loss", [verdict], {512: 0.1},
                                  [("a.png", "sidecar", "a.txt", None, None)])
    logger.log_adaptive_lr_window(3, 2, "loss", [verdict], {})
    # no commit after the last window: it must already be on disk
    logger.finish()
    with sqlite3.connect(filename) as db:
        assert db.execute("SELECT window, step, mode, images FROM adaptive_lr_windows ORDER BY window").fetchall() == [
            (1, 2, "loss", 1), (2, 3, "loss", 1)]
        assert db.execute("SELECT raw_loss, t_norm, resolution FROM training_examples ORDER BY step, item").fetchall()[:2] == [
            (0.2, 0.5, 512), (None, None, None)]
        assert db.execute("SELECT kind, caption_path FROM image_captions").fetchall() == [("sidecar", "a.txt")]

    resumed = UILogger(filename)
    resumed.log_training_examples([_row()])
    resumed.commit(2)
    resumed.finish()
    with sqlite3.connect(filename) as db:
        assert db.execute("SELECT window FROM adaptive_lr_windows").fetchall() == [(1,)]
        assert db.execute("SELECT window FROM image_verdicts").fetchall() == [(1,)]


def test_existing_loss_log_gains_raw_loss_columns(tmp_path):
    filename = str(tmp_path / "loss_log.db")
    with sqlite3.connect(filename) as db:
        db.executescript("""
            CREATE TABLE training_examples (
              step INTEGER, item INTEGER, path TEXT, caption TEXT, timestep REAL, visual_loss REAL,
              crop_x INTEGER, crop_y INTEGER, crop_width INTEGER, crop_height INTEGER, flip_x INTEGER, flip_y INTEGER
            );
        """)
    logger = UILogger(filename)
    logger.start()
    logger.finish()
    with sqlite3.connect(filename) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(training_examples)")}
    assert {"raw_loss", "t_norm", "resolution", "resize_width"} <= columns


def _watch_with_history():
    watch = PerImageAdaptiveLR(warmup_epochs=0, log_fn=lambda *_: None)
    for window in range(1, 5):
        for t in (0.1, 0.5, 0.9):
            watch.observe(epoch=window, item_key="bad.png", timestep=t, loss=1.0)
            for i in range(5):
                watch.observe(epoch=window, item_key=f"ok{i}.png", timestep=t, loss=0.1)
        watch.epoch_boundary(window)
    return watch


def test_boundary_records_the_facts_behind_each_verdict():
    watch = _watch_with_history()
    assert watch.verdicts["bad.png"] == "stuck"
    details = watch.last_details["bad.png"]
    assert details["rank"] == 1.0 and details["improving"] is False
    assert details["windows_seen"] == 4 and details["stuck_windows"] >= 1
    assert watch.last_details["ok0.png"]["rank"] < 1.0


def test_calculate_loss_reports_raw_loss_before_the_adaptive_multiplier():
    import torch
    from testing.test_manual_mask_dop import _FakeBatch, _make_trainer
    from extensions_built_in.sd_trainer.SDTrainer import SDTrainer

    tr = _make_trainer()
    tr.loss_report_rows = []
    latents = torch.zeros(2, 4, 8, 8)
    batch = _FakeBatch(2, latents)
    batch.loss_multiplier_list = [0.25, 1.0]  # e.g. adaptive-lr throttling image 0
    for item in batch.file_items:
        item.is_video = item.is_audio_model = False
        item.dataset_config = SimpleNamespace(buckets=True, resolution=512)
        item.augments = []
        item.has_augmentations = False
        item.crop_x = item.crop_y = 0
        item.crop_width = item.crop_height = 8
        item.flip_x = item.flip_y = False
        item.scale_to_width = item.scale_to_height = 8
    pred = torch.ones(2, 4, 8, 8, requires_grad=True)
    SDTrainer.calculate_loss(
        tr, noise_pred=pred, noise=torch.zeros_like(pred), noisy_latents=latents,
        timesteps=torch.full((2,), 500.0), batch=batch, mask_multiplier=1.0, prior_pred=None,
    )
    rows = tr.loss_report_rows
    assert len(rows) == 2 and all(len(row) == 15 for row in rows)
    weighted = [row[3] for row in rows]
    raw = [row[12] for row in rows]
    assert raw[0] == raw[1] == 1.0
    assert weighted[0] == 0.25 and weighted[1] == 1.0  # the report column still carries the weighting
    assert rows[0][13] == 0.5 and rows[0][14] == 512


def test_window_logging_writes_verdicts_and_caption_locations(tmp_path, monkeypatch):
    import sys
    from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess

    (tmp_path / "bad.txt").write_text("a dog")
    watch = _watch_with_history()
    logger = UILogger(str(tmp_path / "loss_log.db"))
    items = [SimpleNamespace(path=key, dataset_config=SimpleNamespace(caption_ext=".txt"))
             for key in watch.verdicts]
    host = SimpleNamespace(
        loss_watch=watch, logger=logger, step_num=40,
        accelerator=SimpleNamespace(is_main_process=True),
        train_config=SimpleNamespace(per_image_adaptive_lr=True, per_image_adaptive_lr_stats_only=False,
                                     per_image_adaptive_lr_mode="loss"),
    )
    host._adaptive_lr_mode = lambda: BaseSDTrainProcess._adaptive_lr_mode(host)
    module = sys.modules[BaseSDTrainProcess.__module__]
    monkeypatch.setattr(module, "get_dataloader_datasets", lambda loader: [SimpleNamespace(file_list=items)])
    BaseSDTrainProcess._log_adaptive_lr_window(host, 4, None)
    # warm-up: no verdicts, nothing written
    host.loss_watch = PerImageAdaptiveLR(log_fn=lambda *_: None)
    BaseSDTrainProcess._log_adaptive_lr_window(host, 5, None)
    logger.finish()
    with sqlite3.connect(tmp_path / "loss_log.db") as db:
        assert db.execute("SELECT window, step, mode, images FROM adaptive_lr_windows").fetchall() == [(4, 40, "loss", 6)]
        stuck = db.execute("SELECT verdict, multiplier, rank, improving, windows_seen FROM image_verdicts "
                           "WHERE path = 'bad.png'").fetchone()
        assert stuck == ("stuck", watch.multiplier("bad.png"), 1.0, 0, 4)
        assert stuck[1] < 1.0
        assert db.execute("SELECT kind, caption_path FROM image_captions WHERE path = 'bad.png'").fetchone() == (
            "sidecar", "bad.txt")


def test_caption_edit_resets_history_on_resume_with_recaption_off(tmp_path):
    from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess

    watch = _watch_with_history()
    assert watch.multiplier("bad.png") < 1.0
    # what the UI writes when a caption is saved from the Loss Report
    (tmp_path / "recaption_state.json").write_text(json.dumps(
        {"version": 1, "items": {}, "reset_seq": 1, "resets": [[1, "bad.png"]]}))
    host = SimpleNamespace(
        loss_watch=watch, save_root=str(tmp_path), _recaption_peer_seq=0,
        train_config=SimpleNamespace(per_image_adaptive_lr_recaption=None),
    )
    host._replay_caption_resets = lambda: BaseSDTrainProcess._replay_caption_resets(host)
    BaseSDTrainProcess._setup_recaption(host, None)
    assert "bad.png" not in watch.verdicts
    assert watch.multiplier("bad.png") == 1.0
    assert host._recaption_peer_seq == 1
    # a second resume from a checkpoint that already includes the edit leaves history alone
    watch.epoch_boundary(5)
    seen = dict(watch.verdicts)
    BaseSDTrainProcess._setup_recaption(host, None)
    assert watch.verdicts == seen
