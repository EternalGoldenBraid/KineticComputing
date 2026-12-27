"""Per-hand diagnostics for the dev panel (key D) and the trial log: detection rate over a sliding window, mean node speed, and each
hand's share of the force on the sphere (its pointers' gust at the sphere, and the sum). Numbers only."""

from collections import deque

import numpy as np

from .gust import gust_force


class HandDiag:
    def __init__(self, window: float = 2.0):
        self.window, self.seen = window, -1
        self.hist: dict[int, deque] = {}  # slot -> (t, ok)
        self.prev: dict[int, tuple] = {}  # slot -> (t, X (N, 2), ok (N,))
        self.speed: dict[int, float] = {}
        self.force: dict[int, np.ndarray] = {}

    def observe(self, st) -> None:
        """One new pose sample (a SlotState): updates every slot's detection rate and mean node speed."""
        X = np.asarray(st.X, float)
        for s in range(len(X)):
            ok = np.asarray(st.m[s]) >= 0.5
            h = self.hist.setdefault(s, deque())
            h.append((st.t, bool(ok.size and ok.mean() >= 0.5)))
            while h and h[0][0] < st.t - self.window:
                h.popleft()
            prev = self.prev.get(s)
            if prev is not None and prev[2].shape != ok.shape:  # the source changed
                prev = None
            if prev is not None and st.t > prev[0] and (both := ok & prev[2]).any():
                self.speed[s] = float(np.linalg.norm(X[s][both, :2] - prev[1][both], axis=1).mean() / (st.t - prev[0]))
            elif not ok.any():
                self.speed[s] = 0.0
            self.prev[s] = (st.t, X[s][:, :2].copy(), ok)

    def set_forces(self, r, tracker, p, u, ell: float, n_nodes: int, gain: float = 1.0) -> None:
        """Splits the pointer force at the sphere position `r` by the slot each pointer's cluster belongs to."""
        self.force = {}
        if tracker is None or p is None or not len(p):
            return
        for k, j in enumerate(np.asarray(tracker.ids, int)[: len(p)]):
            slot = int(tracker.clusters[j][0] // n_nodes)
            f = gust_force(r, p[k], u[k], ell, gain)[:2]
            self.force[slot] = self.force.get(slot, np.zeros(2)) + f

    def ok_rate(self, s: int) -> float:
        h = self.hist.get(s)
        return float(np.mean([o for _, o in h])) if h else 0.0

    def snapshot(self) -> dict:
        slots = sorted(self.hist)
        f = [self.force.get(s, np.zeros(2)) for s in slots]
        return {"ok": [round(self.ok_rate(s), 3) for s in slots], "speed": [round(self.speed.get(s, 0.0), 4) for s in slots],
                "force": [[round(float(x), 3) for x in v] for v in f], "force_sum": [round(float(x), 3) for x in (np.sum(f, axis=0) if f else np.zeros(2))]}

    def lines(self) -> list[str]:
        s = self.snapshot()
        out = [f"hand {k} ok {100 * o:.0f}% v {v:.2f} F {f[0]:+.1f} {f[1]:+.1f}" for k, (o, v, f) in enumerate(zip(s["ok"], s["speed"], s["force"]))]
        return out + [f"both hands F {s['force_sum'][0]:+.2f} {s['force_sum'][1]:+.2f}"] if out else []
