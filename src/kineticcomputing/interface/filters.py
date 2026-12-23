"""One-Euro filter (Casiez et al., CHI 2012): adaptive low-pass for noisy tracked points.

The cutoff rises with the signal's speed, so a still hand is smoothed hard (little jitter) and a fast hand
passes with little lag. Parameters: `min_cutoff` (Hz) sets still-hand smoothing, `beta` sets how fast the cutoff
grows with speed, `d_cutoff` (Hz) smooths the speed estimate. Works on vectors; time comes from the caller.
"""

import math

import numpy as np


class OneEuro:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 3.0, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self._x = self._dx = self._t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t: float) -> np.ndarray:
        x = np.asarray(x, float)
        if self._x is None or t <= self._t:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = t - self._t
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = self._dx + a_d * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self._dx))
        a = self._alpha(cutoff, dt)
        self._x = self._x + a * (x - self._x)
        self._t = t
        return self._x.copy()

    def restart(self, rows, x) -> None:
        """Re-seed the given leading-axis rows from x and leave the other rows alone (a new identity in one slot)."""
        if self._x is not None:
            for r in rows:
                self._x[r], self._dx[r] = x[r], 0.0
