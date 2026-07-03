"""Resumable progress + ETA reporting for sharded experiment runners.

A runner counts the shards already on disk, hands that as ``done`` to a
``ProgressReporter``, then calls :meth:`tick` after each newly computed shard.
The reporter keeps an EMA of per-shard wall time to project an ETA, prints a
single status line, and writes a ``.progress.json`` heartbeat so the standalone
``scripts/status.py`` can report live progress without touching the running job.
"""

from __future__ import annotations

import json
import time
from pathlib import Path


def fmt_hms(seconds: float) -> str:
    """Format a duration as HH:MM:SS (clamped at zero)."""
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


class ProgressReporter:
    """Track completion of ``total`` units, projecting ETA from an EMA of unit times.

    ``done`` seeds the counter with shards already present (so the resume % is
    correct); only :meth:`tick` calls advance the timing EMA, so pre-existing
    shards never distort the ETA.
    """

    def __init__(
        self,
        total: int,
        label: str = "",
        done: int = 0,
        heartbeat_path: str | Path | None = None,
        ema_alpha: float = 0.3,
        every: int = 1,
        time_fn=time.monotonic,
        print_fn=print,
    ) -> None:
        self.total = int(total)
        self.label = label
        self.done = int(done)
        self.heartbeat_path = Path(heartbeat_path) if heartbeat_path else None
        self.ema_alpha = float(ema_alpha)
        self.every = max(1, int(every))
        self._time = time_fn
        self._print = print_fn
        self._t0 = time_fn()
        self._last = self._t0
        self._ema: float | None = None
        self.completed_now = 0
        self._write_heartbeat(last_item="(start)", last_dt=0.0)

    def _eta_seconds(self) -> float:
        remaining = max(0, self.total - self.done)
        return remaining * self._ema if self._ema else 0.0

    def tick(self, item: str = "", ok: bool = True) -> None:
        """Record one freshly completed unit and emit a status line / heartbeat."""
        now = self._time()
        dt = now - self._last
        self._last = now
        self.done += 1
        self.completed_now += 1
        self._ema = dt if self._ema is None else self.ema_alpha * dt + (1 - self.ema_alpha) * self._ema
        if self.completed_now % self.every == 0 or self.done >= self.total:
            self._print(self._status_line(item, dt, ok), flush=True)
        self._write_heartbeat(last_item=item, last_dt=dt)

    def _status_line(self, item: str, dt: float, ok: bool) -> str:
        pct = (100.0 * self.done / self.total) if self.total else 100.0
        elapsed = self._time() - self._t0
        flag = "" if ok else " FAIL"
        tag = f"{self.label} " if self.label else ""
        return (
            f"{tag}[{self.done}/{self.total} {pct:.0f}%] "
            f"elapsed {fmt_hms(elapsed)} eta {fmt_hms(self._eta_seconds())} "
            f"| last {item}{flag} ({dt:.1f}s)"
        )

    def _write_heartbeat(self, last_item: str, last_dt: float) -> None:
        if self.heartbeat_path is None:
            return
        payload = {
            "label": self.label,
            "done": self.done,
            "total": self.total,
            "pct": (100.0 * self.done / self.total) if self.total else 100.0,
            "elapsed_s": self._time() - self._t0,
            "eta_s": self._eta_seconds(),
            "ema_s": self._ema,
            "last_item": last_item,
            "last_dt_s": last_dt,
            "updated_at": time.time(),
        }
        self.heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.heartbeat_path.with_suffix(self.heartbeat_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(self.heartbeat_path)

    def finish(self) -> None:
        elapsed = self._time() - self._t0
        tag = f"{self.label} " if self.label else ""
        self._print(
            f"{tag}DONE {self.done}/{self.total} "
            f"({self.completed_now} this run) in {fmt_hms(elapsed)}",
            flush=True,
        )
