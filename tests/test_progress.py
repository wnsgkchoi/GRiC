"""ProgressReporter: resume counting, ETA projection, heartbeat file."""

import json

from recap.util.progress import ProgressReporter, fmt_hms


class FakeClock:
    """Deterministic monotonic clock advanced manually between ticks."""

    def __init__(self):
        self.t = 0.0

    def advance(self, dt):
        self.t += dt

    def __call__(self):
        return self.t


def test_fmt_hms():
    assert fmt_hms(0) == "00:00:00"
    assert fmt_hms(3661) == "01:01:01"
    assert fmt_hms(-5) == "00:00:00"


def test_resume_count_included_in_total_pct():
    lines = []
    clock = FakeClock()
    pr = ProgressReporter(total=10, done=4, time_fn=clock, print_fn=lambda *a, **k: lines.append(a[0]))
    clock.advance(2.0)
    pr.tick("item5")
    assert pr.done == 5
    assert pr.completed_now == 1
    assert "[5/10 50%]" in lines[-1]


def test_eta_uses_only_this_run_timing():
    clock = FakeClock()
    pr = ProgressReporter(total=4, done=0, time_fn=clock, print_fn=lambda *a, **k: None)
    clock.advance(10.0)
    pr.tick("a")  # 10s for first unit
    clock.advance(10.0)
    pr.tick("b")  # steady 10s/unit, 2 remaining -> eta ~20s
    assert 15.0 <= pr._eta_seconds() <= 25.0


def test_heartbeat_written(tmp_path):
    hb = tmp_path / "exp" / ".progress.json"
    clock = FakeClock()
    pr = ProgressReporter(total=3, done=1, heartbeat_path=hb, time_fn=clock, print_fn=lambda *a, **k: None)
    clock.advance(5.0)
    pr.tick("ds_seed002")
    payload = json.loads(hb.read_text())
    assert payload["done"] == 2
    assert payload["total"] == 3
    assert payload["last_item"] == "ds_seed002"
    assert abs(payload["pct"] - (2 / 3 * 100)) < 1e-6
