"""Plain-text progress lines for long jobs whose output goes to a log file.

Prints ``label  1500/4555  32.9%  118.4/s  elapsed 0m13s  ETA 0m26s`` about every 5% or
every 30 seconds, whichever comes first, so ``tail -f`` on the log shows rate and ETA.
"""

from __future__ import annotations

import sys
import time


def fmt_seconds(s: float) -> str:
    s = int(s)
    h, m = divmod(s, 3600)
    m, s = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


class Progress:
    def __init__(self, total: int, label: str, *, every_s: float = 30.0) -> None:
        self.total, self.label, self.every_s = total, label, every_s
        self.done = 0
        self.t0 = self.last_t = time.monotonic()
        self.step = max(1, total // 20)
        self.next_n = self.step

    def update(self, n: int = 1) -> None:
        self.done += n
        now = time.monotonic()
        if self.done >= self.next_n or now - self.last_t >= self.every_s or self.done == self.total:
            self.print(now)
            self.last_t = now
            while self.next_n <= self.done:
                self.next_n += self.step

    def print(self, now: float | None = None) -> None:
        now = now or time.monotonic()
        elapsed = now - self.t0
        rate = self.done / elapsed if elapsed > 0 else 0.0
        eta = (self.total - self.done) / rate if rate > 0 else float("nan")
        pct = 100 * self.done / self.total if self.total else 100.0
        eta_txt = fmt_seconds(eta) if eta == eta else "?"
        print(
            f"{self.label}  {self.done}/{self.total}  {pct:5.1f}%  {rate:.1f}/s  "
            f"elapsed {fmt_seconds(elapsed)}  ETA {eta_txt}",
            flush=True,
            file=sys.stdout,
        )
