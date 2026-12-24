"""Per-stage frame timing: rolling mean and p95 in ms, for the dev panel and the headless --profile table."""

import json
import time
from collections import deque

import numpy as np

STAGES = ("wait", "input", "flux", "gust", "predict", "cells", "log", "draw", "panel", "flip")


class Profiler:
    """Stages accumulate within a frame (`with prof("flux")` may run several times); `frame()` closes it."""

    def __init__(self, window=120, keep_all=False):
        self.cur: dict[str, float] = {}
        self.hist: dict[str, deque] = {}
        self.window, self.all = window, {} if keep_all else None
        self._t0 = time.perf_counter()

    def __call__(self, name):
        return _Span(self, name)

    def add(self, name, dt):
        self.cur[name] = self.cur.get(name, 0.0) + dt

    def external(self, name, ms):
        """A stage timed elsewhere (e.g. pose inference on its own thread); recorded as the latest value."""
        self.cur[name] = ms / 1000.0

    def frame(self):
        now = time.perf_counter()
        self.cur["frame"] = now - self._t0
        self._t0 = now
        for k in set(self.hist) | set(self.cur):
            v = self.cur.get(k, 0.0) * 1000.0
            self.hist.setdefault(k, deque(maxlen=self.window)).append(v)
            if self.all is not None:
                self.all.setdefault(k, []).append(v)
        self.cur = {}

    def stats(self, source=None):
        out = {}
        for k, h in (source or self.hist).items():
            a = np.asarray(h, float)
            if a.size:
                out[k] = {"mean_ms": float(a.mean()), "p95_ms": float(np.percentile(a, 95))}
        return out

    def table(self):
        s = self.stats(self.all)
        order = [k for k in STAGES if k in s] + sorted(k for k in s if k not in STAGES and k != "frame")
        rows = [f"{'stage':<10}{'mean ms':>9}{'p95 ms':>9}"] + [f"{k:<10}{s[k]['mean_ms']:>9.2f}{s[k]['p95_ms']:>9.2f}" for k in order]
        if "frame" in s:
            rows.append(f"{'frame':<10}{s['frame']['mean_ms']:>9.2f}{s['frame']['p95_ms']:>9.2f}   ({1000.0 / max(s['frame']['mean_ms'], 1e-9):.1f} fps)")
        return "\n".join(rows)

    def write(self, path):
        path.write_text(json.dumps(self.stats(self.all), indent=1))


class _Span:
    __slots__ = ("p", "n", "t")

    def __init__(self, p, n):
        self.p, self.n = p, n

    def __enter__(self):
        self.t = time.perf_counter()

    def __exit__(self, *a):
        self.p.add(self.n, time.perf_counter() - self.t)
