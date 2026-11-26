import io

from toolkit.progress_bar import ToolkitProgressBar, count_event_steps


def test_count_event_steps():
    # multiples of 250 in [0, 999] skipping start step 0 -> 250, 500, 750
    assert count_event_steps(250, 0, 999, exclude=0) == 3
    assert count_event_steps(250, 251, 999) == 2
    assert count_event_steps(250, 250, 999) == 3
    assert count_event_steps(250, 0, 999, min_step=600) == 1
    assert count_event_steps(0, 0, 999) == 0
    assert count_event_steps(250, 1000, 999) == 0


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _bar(clock, total=1000):
    bar = ToolkitProgressBar(total=total, file=io.StringIO(), mininterval=0, miniters=1)
    bar._time = clock
    bar.start_t = bar.last_print_t = bar.last_time = clock.t
    return bar


def test_wall_eta_counts_remaining_samples_and_saves():
    clock = _Clock()
    bar = _bar(clock)
    bar.set_event_schedule(sample_every=250, save_every=500, start_step=0,
                           last_loop_step=999, final_samples=1, final_saves=2)
    # no observations yet: no extra field
    assert bar.format_dict['wall_eta'] == ''

    # 260 steps at 1 s/step with a 60 s sample at step 250 and a 10 s save at 0..
    for step in range(260):
        if step == 250:
            bar.pause('sample')
            clock.t += 60
            bar.unpause()
        clock.t += 1
        bar.update(1)
    bar.pause('save')
    clock.t += 10
    bar.unpause()

    d = bar.format_dict
    assert abs(d['rate'] - 1.0) < 1e-6  # paused time stays out of the rate
    # remaining from n=260: samples at 500, 750 + final = 3 x 60
    #                       saves at 500 + 2 final = 3 x 10
    assert abs(bar.remaining_overhead_s() - 210.0) < 1e-6
    train_left = 1000 - 260
    assert d['wall_eta'] == f" (~{bar.format_interval(train_left + 210)} w/ samples)"
    assert '<' in str(bar) and 'w/ samples' in str(bar)


def test_untagged_pause_is_not_counted():
    clock = _Clock()
    bar = _bar(clock)
    bar.set_event_schedule(sample_every=250, start_step=0, last_loop_step=999)
    bar.pause()
    clock.t += 30
    bar.unpause()
    assert bar.remaining_overhead_s() is None
    bar.record_overhead('sample', 40)
    assert bar.remaining_overhead_s() == 3 * 40  # 250, 500, 750
