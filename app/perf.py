"""Unobtrusive performance monitor: times the stages of one screen refresh."""
from __future__ import annotations

import time
from contextlib import contextmanager


class Perf:
    STAGES = ("inputs", "engine", "solver", "charts")

    def __init__(self):
        self.t0 = time.perf_counter()
        self.t = {k: 0.0 for k in self.STAGES}

    @contextmanager
    def stage(self, name: str):
        s = time.perf_counter()
        try:
            yield
        finally:
            self.t[name] = self.t.get(name, 0.0) + time.perf_counter() - s

    def total(self) -> float:
        return time.perf_counter() - self.t0

    def html(self, cache_hits: int, cache_misses: int) -> str:
        tot = self.total()
        flag = "🟢" if tot <= 10 else "🟠"
        return (f'<div class="perf">{flag} <b>Refresh {tot:.1f} s</b> (target ≤ 10 s)<br>'
                f'inputs {self.t["inputs"]:.2f} s · simulation & contract engine {self.t["engine"]:.2f} s<br>'
                f'optimisation solver {self.t["solver"]:.2f} s · charts & tables {self.t["charts"]:.2f} s<br>'
                f'simulation cache: {cache_hits} reused, {cache_misses} computed</div>')
