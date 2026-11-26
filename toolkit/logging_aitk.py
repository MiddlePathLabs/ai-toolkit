from typing import OrderedDict, Optional
from PIL import Image

from toolkit.config_modules import LoggingConfig
import os
import sqlite3
import time
from typing import Any, Dict, Tuple, List


# Base logger class
# This class does nothing, it's just a placeholder
class EmptyLogger:
    def __init__(self, *args, **kwargs) -> None:
        pass

    # start logging the training
    def start(self):
        pass

    # collect the log to send
    def log(self, *args, **kwargs):
        pass

    # send the log
    def commit(self, step: Optional[int] = None):
        pass

    # log image
    def log_image(self, *args, **kwargs):
        pass

    # finish logging
    def finish(self):
        pass


# Wandb logger class
# This class logs the data to wandb
class WandbLogger(EmptyLogger):
    def __init__(self, project: str, run_name: str | None, config: OrderedDict) -> None:
        self.project = project
        self.run_name = run_name
        self.config = config

    def start(self):
        try:
            import wandb
        except ImportError:
            raise ImportError(
                "Failed to import wandb. Please install wandb by running `pip install wandb`"
            )

        # send the whole config to wandb
        run = wandb.init(project=self.project, name=self.run_name, config=self.config)
        self.run = run
        self._log = wandb.log  # log function
        self._image = wandb.Image  # image object

    def log(self, *args, **kwargs):
        # when commit is False, wandb increments the step,
        # but we don't want that to happen, so we set commit=False
        self._log(*args, **kwargs, commit=False)

    def commit(self, step: Optional[int] = None):
        # after overall one step is done, we commit the log
        # by log empty object with commit=True
        self._log({}, step=step, commit=True)

    def log_image(
        self,
        image: Image,
        id,  # sample index
        caption: str | None = None,  # positive prompt
        *args,
        **kwargs,
    ):
        # create a wandb image object and log it
        image = self._image(image, caption=caption, *args, **kwargs)
        self._log({f"sample_{id}": image}, commit=False)

    def finish(self):
        self.run.finish()


def loss_report_batching_conflict(train_config) -> Optional[str]:
    # These modes expand or split prediction rows without supplying matching
    # per-pass file items and loss weights to calculate_loss.
    for name in ("short_and_long_captions", "single_item_batching"):
        if getattr(train_config, name, False):
            return name
    return None


class UILogger:
    def __init__(
        self,
        log_file: str,
        flush_every_n: int = 256,
        flush_every_secs: float = 0.25,
    ) -> None:
        self.log_file = log_file
        self._log_to_commit: Dict[str, Any] = {}

        self._con: Optional[sqlite3.Connection] = None
        self._started = False

        self._step_counter = 0

        # buffered writes
        self._pending_steps: List[Tuple[int, float]] = []
        self._pending_metrics: List[
            Tuple[int, str, Optional[float], Optional[str]]
        ] = []
        self._pending_key_minmax: Dict[str, Tuple[int, int]] = {}

        self._flush_every_n = int(flush_every_n)
        self._flush_every_secs = float(flush_every_secs)
        self._last_flush = time.time()

        self._first_commit_done = False
        self._examples = None
        self._pending_examples = {}

    # start logging the training
    def start(self):
        if self._started:
            return

        parent = os.path.dirname(os.path.abspath(self.log_file))
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)

        self._con = sqlite3.connect(self.log_file, timeout=30.0, isolation_level=None)
        self._con.execute("PRAGMA journal_mode=WAL;")
        self._con.execute("PRAGMA synchronous=NORMAL;")
        self._con.execute("PRAGMA temp_store=MEMORY;")
        self._con.execute("PRAGMA foreign_keys=ON;")
        self._con.execute("PRAGMA busy_timeout=30000;")

        self._init_schema(self._con)

        self._started = True
        self._last_flush = time.time()

    # collect the log to send
    def log(self, log_dict):
        # log_dict is like {'learning_rate': learning_rate}
        if not isinstance(log_dict, dict):
            raise TypeError("log_dict must be a dict")
        self._log_to_commit.update(log_dict)

    # send the log
    def log_training_examples(self, rows):
        self._examples = rows

    def commit(self, step: Optional[int] = None):
        if not self._started:
            self.start()

        if not self._log_to_commit and self._examples is None:
            return

        if step is None:
            step = self._step_counter
            self._step_counter += 1
        else:
            step = int(step)
            if step >= self._step_counter:
                self._step_counter = step + 1

        # On the first commit of this run, prune any rows from a prior run
        # whose step is greater than where we are resuming from.
        if not self._first_commit_done:
            self._prune_future_steps(step)
            self._first_commit_done = True

        wall_time = time.time()

        # buffer step row (upsert later)
        self._pending_steps.append((step, wall_time))
        if self._examples is not None:
            self._pending_examples[step] = self._examples
            self._examples = None

        # buffer metrics rows + key min/max updates
        for k, v in self._log_to_commit.items():
            k = k if isinstance(k, str) else str(k)
            vr, vt = self._coerce_value(v)

            self._pending_metrics.append((step, k, vr, vt))

            if k in self._pending_key_minmax:
                lo, hi = self._pending_key_minmax[k]
                if step < lo:
                    lo = step
                if step > hi:
                    hi = step
                self._pending_key_minmax[k] = (lo, hi)
            else:
                self._pending_key_minmax[k] = (step, step)

        self._log_to_commit = {}

        # flush conditions
        now = time.time()
        if (
            max(len(self._pending_steps), len(self._pending_metrics)) >= self._flush_every_n
            or (now - self._last_flush) >= self._flush_every_secs
        ):
            self._flush()

    # log image
    def log_image(self, *args, **kwargs):
        # this doesnt log images for now
        pass

    # finish logging
    def finish(self):
        if not self._started:
            return

        self._flush()

        assert self._con is not None
        self._con.close()
        self._con = None
        self._started = False

    # -------------------------
    # internal
    # -------------------------

    def _init_schema(self, con: sqlite3.Connection) -> None:
        con.execute("BEGIN;")

        con.execute("""
            CREATE TABLE IF NOT EXISTS steps (
                step      INTEGER PRIMARY KEY,
                wall_time REAL NOT NULL
            );
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS metric_keys (
                key             TEXT PRIMARY KEY,
                first_seen_step INTEGER,
                last_seen_step  INTEGER
            );
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS metrics (
                step       INTEGER NOT NULL,
                key        TEXT NOT NULL,
                value_real REAL,
                value_text TEXT,
                PRIMARY KEY (step, key),
                FOREIGN KEY (step) REFERENCES steps(step) ON DELETE CASCADE
            );
        """)

        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_metrics_key_step ON metrics (key, step);"
        )

        con.execute("""
            CREATE TABLE IF NOT EXISTS training_examples (
                step INTEGER NOT NULL REFERENCES steps(step) ON DELETE CASCADE,
                item INTEGER NOT NULL,
                path TEXT NOT NULL,
                caption TEXT,
                timestep REAL,
                visual_loss REAL,
                crop_x INTEGER, crop_y INTEGER, crop_width INTEGER, crop_height INTEGER,
                flip_x INTEGER NOT NULL, flip_y INTEGER NOT NULL,
                resize_width INTEGER,
                resize_height INTEGER,
                raw_loss REAL,
                t_norm REAL,
                resolution INTEGER,
                PRIMARY KEY (step, item)
            );
        """)
        # raw_loss is the per-sample loss adaptive-lr sees: before SNR weighting, the
        # adaptive-lr multiplier and any prior term. t_norm is the timestep on [0, 1] and
        # resolution the nominal dataset resolution, the two keys adaptive-lr normalizes by.
        example_columns = {row[1] for row in con.execute("PRAGMA table_info(training_examples)")}
        for column, kind in (("resize_width", "INTEGER"), ("resize_height", "INTEGER"),
                             ("raw_loss", "REAL"), ("t_norm", "REAL"), ("resolution", "INTEGER")):
            if column not in example_columns:
                con.execute(f"ALTER TABLE training_examples ADD COLUMN {column} {kind}")

        # One row per adaptive-lr window. No foreign key to steps: the window closes after
        # step_num advances, before that step is committed. _prune_future_steps prunes these.
        con.execute("""
            CREATE TABLE IF NOT EXISTS adaptive_lr_windows (
                window INTEGER PRIMARY KEY,
                step INTEGER NOT NULL,
                mode TEXT NOT NULL,
                images INTEGER NOT NULL,
                resolution_avgs TEXT
            );
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS image_verdicts (
                window INTEGER NOT NULL,
                step INTEGER NOT NULL,
                path TEXT NOT NULL,
                verdict TEXT NOT NULL,
                multiplier REAL NOT NULL,
                residual REAL,
                rank REAL,
                improving INTEGER,
                windows_seen INTEGER,
                stuck_windows INTEGER,
                PRIMARY KEY (window, path)
            );
        """)
        con.execute("CREATE INDEX IF NOT EXISTS idx_image_verdicts_path ON image_verdicts (path, window);")
        # Where each image's caption lives, as the trainer resolved it, so the UI edits
        # exactly that file and only for images that belong to this job.
        con.execute("""
            CREATE TABLE IF NOT EXISTS image_captions (
                path TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                caption_path TEXT NOT NULL,
                json_key TEXT,
                json_field TEXT
            );
        """)
        con.execute("COMMIT;")

    def log_adaptive_lr_window(self, step: int, window: int, mode: str, verdicts, resolution_avgs,
                               captions=None) -> None:
        """Write one adaptive-lr window immediately (windows are rare; buffering would lose
        the last one when commit()/_flush() have nothing else pending).

        verdicts: iterable of (path, verdict, multiplier, residual, rank, improving,
        windows_seen, stuck_windows). captions: iterable of (path, kind, caption_path,
        json_key, json_field)."""
        import json
        if not self._started:
            self.start()
        assert self._con is not None
        con = self._con
        con.execute("BEGIN;")
        try:
            con.execute(
                "INSERT INTO adaptive_lr_windows(window, step, mode, images, resolution_avgs) "
                "VALUES(?, ?, ?, ?, ?) ON CONFLICT(window) DO UPDATE SET step=excluded.step, "
                "mode=excluded.mode, images=excluded.images, resolution_avgs=excluded.resolution_avgs;",
                (int(window), int(step), str(mode), 0,
                 json.dumps({str(k): float(v) for k, v in (resolution_avgs or {}).items()})),
            )
            con.execute("DELETE FROM image_verdicts WHERE window = ?", (int(window),))
            rows = [(int(window), int(step), *row) for row in verdicts]
            con.executemany(
                "INSERT INTO image_verdicts(window, step, path, verdict, multiplier, residual, rank, "
                "improving, windows_seen, stuck_windows) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            con.execute("UPDATE adaptive_lr_windows SET images = ? WHERE window = ?", (len(rows), int(window)))
            if captions:
                con.executemany(
                    "INSERT INTO image_captions(path, kind, caption_path, json_key, json_field) "
                    "VALUES (?, ?, ?, ?, ?) ON CONFLICT(path) DO UPDATE SET kind=excluded.kind, "
                    "caption_path=excluded.caption_path, json_key=excluded.json_key, "
                    "json_field=excluded.json_field;",
                    list(captions),
                )
            con.execute("COMMIT;")
        except Exception:
            con.execute("ROLLBACK;")
            raise

    def _coerce_value(self, v: Any) -> Tuple[Optional[float], Optional[str]]:
        if v is None:
            return None, None
        if isinstance(v, bool):
            return float(int(v)), None
        if isinstance(v, (int, float)):
            return float(v), None
        try:
            return float(v), None  # type: ignore[arg-type]
        except Exception:
            return None, str(v)

    def _prune_future_steps(self, current_step: int) -> None:
        assert self._con is not None
        con = self._con

        con.execute("BEGIN;")
        # metrics rows cascade via FK ON DELETE CASCADE
        con.execute("DELETE FROM steps WHERE step > ?;", (current_step,))
        con.execute("DELETE FROM adaptive_lr_windows WHERE step > ?;", (current_step,))
        con.execute("DELETE FROM image_verdicts WHERE step > ?;", (current_step,))
        # drop any keys that no longer have any metrics, and clamp last_seen_step
        con.execute(
            "DELETE FROM metric_keys "
            "WHERE NOT EXISTS (SELECT 1 FROM metrics WHERE metrics.key = metric_keys.key);"
        )
        con.execute(
            "UPDATE metric_keys "
            "SET last_seen_step = (SELECT MAX(step) FROM metrics WHERE metrics.key = metric_keys.key) "
            "WHERE last_seen_step > ?;",
            (current_step,),
        )
        con.execute("COMMIT;")

    def _flush(self) -> None:
        if not self._pending_steps and not self._pending_metrics:
            return

        assert self._con is not None
        con = self._con

        con.execute("BEGIN;")

        # steps upsert
        if self._pending_steps:
            con.executemany(
                "INSERT INTO steps(step, wall_time) VALUES(?, ?) "
                "ON CONFLICT(step) DO UPDATE SET wall_time=excluded.wall_time;",
                self._pending_steps,
            )

        # keys table upsert (maintains list of keys + seen range)
        if self._pending_key_minmax:
            con.executemany(
                "INSERT INTO metric_keys(key, first_seen_step, last_seen_step) VALUES(?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET "
                "first_seen_step=MIN(metric_keys.first_seen_step, excluded.first_seen_step), "
                "last_seen_step=MAX(metric_keys.last_seen_step, excluded.last_seen_step);",
                [(k, lo, hi) for k, (lo, hi) in self._pending_key_minmax.items()],
            )

        # metrics upsert
        if self._pending_metrics:
            con.executemany(
                "INSERT INTO metrics(step, key, value_real, value_text) VALUES(?, ?, ?, ?) "
                "ON CONFLICT(step, key) DO UPDATE SET "
                "value_real=excluded.value_real, value_text=excluded.value_text;",
                self._pending_metrics,
            )

        for step, rows in self._pending_examples.items():
            con.execute("DELETE FROM training_examples WHERE step = ?", (step,))
            con.executemany(
                """INSERT INTO training_examples
                   (step, item, path, caption, timestep, visual_loss, crop_x, crop_y,
                    crop_width, crop_height, flip_x, flip_y, resize_width, resize_height,
                    raw_loss, t_norm, resolution)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                # 12-value rows predate raw_loss / t_norm / resolution
                ((step, item, *row, *((None,) * (15 - len(row)))) for item, row in enumerate(rows)),
            )

        con.execute("COMMIT;")

        self._pending_examples.clear()
        self._pending_steps.clear()
        self._pending_metrics.clear()
        self._pending_key_minmax.clear()
        self._last_flush = time.time()


# create logger based on the logging config
def create_logger(
    logging_config: LoggingConfig,
    all_config: OrderedDict,
    save_root: Optional[str] = None,
):
    if logging_config.use_wandb:
        project_name = logging_config.project_name
        run_name = logging_config.run_name
        return WandbLogger(project=project_name, run_name=run_name, config=all_config)
    elif logging_config.use_ui_logger:
        if save_root is None:
            raise ValueError("save_root must be provided when using UILogger")
        log_file = os.path.join(save_root, "loss_log.db")
        return UILogger(log_file=log_file)
    else:
        return EmptyLogger()
