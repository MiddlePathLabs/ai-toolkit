from collections import deque
from tqdm import tqdm
import time


# tqdm's default layout with a {wall_eta} slot after the remaining time, so the
# training-only ETA stays put and the sample/save-inclusive one sits beside it
_BAR_FORMAT = '{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{wall_eta}, {rate_fmt}{postfix}]'

# how many recent pauses of each kind to average; the first round often
# includes warmup/compile, so a short window lets it wash out
_OVERHEAD_WINDOW = 3


def count_event_steps(every, lo, hi, min_step=0, exclude=None):
    """Steps m with lo <= m <= hi, m % every == 0, m >= min_step, m != exclude."""
    if not every or every <= 0 or hi < lo:
        return 0
    lo = max(lo, min_step)
    if hi < lo:
        return 0
    first = -(-lo // every) * every  # ceil to a multiple
    if first > hi:
        return 0
    count = (hi - first) // every + 1
    if exclude is not None and first <= exclude <= hi and exclude % every == 0:
        count -= 1
    return count


class ToolkitProgressBar(tqdm):
    def __init__(self, *args, **kwargs):
        # high EMA alpha so the rate/ETA responds within a few steps
        # (tqdm default of 0.3 takes ~10 steps to wash out old samples)
        kwargs.setdefault('smoothing', 0.7)
        kwargs.setdefault('bar_format', _BAR_FORMAT)
        # set before super().__init__, which renders the bar once
        self._pause_kind = None
        self._overhead = {'sample': deque(maxlen=_OVERHEAD_WINDOW),
                          'save': deque(maxlen=_OVERHEAD_WINDOW)}
        self._schedule = None
        super().__init__(*args, **kwargs)
        self.paused = False
        self.last_time = self._time()

    def pause(self, kind=None):
        """Stop the clock. ``kind`` ('sample' / 'save') records how long the
        pause lasted so the wall-clock ETA can budget for the remaining ones."""
        if not self.paused:
            self.paused = True
            self._pause_kind = kind
            self.last_time = self._time()

    def unpause(self):
        if self.paused:
            self.paused = False
            cur_t = self._time()
            if self._pause_kind in self._overhead:
                self._overhead[self._pause_kind].append(cur_t - self.last_time)
            self._pause_kind = None
            self.start_t += cur_t - self.last_time
            self.last_print_t = cur_t

    def record_overhead(self, kind, seconds):
        """Seed an observation taken outside a pause (e.g. the baseline sample
        that runs before the bar exists)."""
        if kind in self._overhead and seconds is not None and seconds >= 0:
            self._overhead[kind].append(float(seconds))

    def set_event_schedule(self, *, sample_every=0, sample_start_step=0, save_every=0,
                           start_step=None, last_loop_step=None,
                           final_samples=0, final_saves=0):
        """Describe when samples/saves still fire so remaining ones can be counted.

        In-loop events fire at step m (bar.n == m, before the update) for
        n <= m <= last_loop_step, skipping ``start_step``. ``final_*`` are the
        rounds that run once after the loop ends."""
        self._schedule = dict(
            sample_every=int(sample_every or 0),
            sample_start_step=int(sample_start_step or 0),
            save_every=int(save_every or 0),
            start_step=start_step,
            last_loop_step=last_loop_step,
            final_samples=int(final_samples or 0),
            final_saves=int(final_saves or 0),
        )

    def remaining_overhead_s(self):
        """Seconds of sampling/saving still ahead, or None if nothing is known yet."""
        sched = self._schedule
        if not sched:
            return None
        hi = sched['last_loop_step']
        if hi is None:
            hi = (self.total or 0) - 1
        n = self.n
        counts = {
            'sample': count_event_steps(sched['sample_every'], n, hi,
                                        sched['sample_start_step'], sched['start_step'])
                      + sched['final_samples'],
            'save': count_event_steps(sched['save_every'], n, hi, 0, sched['start_step'])
                    + sched['final_saves'],
        }
        total = 0.0
        known = False
        for kind, count in counts.items():
            obs = self._overhead[kind]
            if count and obs:
                total += count * (sum(obs) / len(obs))
                known = True
        return total if known else None

    @property
    def format_dict(self):
        d = super().format_dict
        wall = ''
        try:
            rate = d.get('rate')
            total = d.get('total')
            overhead = self.remaining_overhead_s() if hasattr(self, '_overhead') else None
            if rate and total and overhead:
                train_left = max(0.0, (total - d['n']) / rate)
                wall = f" (~{self.format_interval(train_left + overhead)} w/ samples)"
        except Exception:
            wall = ''
        d['wall_eta'] = wall
        return d

    def update(self, *args, **kwargs):
        if not self.paused:
            super().update(*args, **kwargs)
