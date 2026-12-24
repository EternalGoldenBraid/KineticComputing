"""App glue for Cairn's `hexcell.HexLattice` (WP7.19): labels, editable wells, and the stop-cell readout.

The cue cell is for the trial loop and the logs only; nothing here is an input to the predictor.
"""

import dataclasses

import numpy as np

from .hexcell import HexLattice, cell_probabilities

CONTROLS = ["SPC", "DEL", "ENT", ".", ",", "?", "!", "'", "-", "1", "2", "3"]
LETTERS = [chr(65 + i) for i in range(26)]
SPACING = 0.28  # centre spacing in cube half-sides: radius 3 then just fits the square (corner extent 3.5 a)
STOP_SD = 0.08  # isotropic spread of the stop point when the path model gives no covariance (the TPC rollout has none)


def parse_labels(text: str | None, n: int = 37) -> tuple:
    """Letters A-Z plus a few controls (default), or custom: 'abc' = one per character, 'a,b,SPC' = comma separated."""
    names = (LETTERS + CONTROLS) if not text else ([t for t in text.split(",") if t] if "," in text else list(text))
    return tuple(names[i] if i < len(names) else "" for i in range(n))


class Cells:
    """The lattice plus its editable well parameters (`depth` 0 = readout only, physics unchanged)."""

    def __init__(self, labels: str | None = None, depth: float = 0.0, w: float | None = None, radius: int = 3, a: float = SPACING):
        self._labels, self._R, self._a = labels, radius, a
        self.depth, self.w = depth, w if w is not None else a / 4
        self._lat = None

    @property
    def lat(self) -> HexLattice:
        key = (self.depth, self.w)
        if self._lat is None or self._lat[0] != key:
            n = 3 * self._R * (self._R + 1) + 1
            self._lat = (key, HexLattice(R=self._R, a=self._a, depth=self.depth, w=self.w, labels=parse_labels(self._labels, n)))
        return self._lat[1]

    def force(self, r) -> np.ndarray:
        return self.lat.force(np.asarray(r, float))

    def cell_of(self, r) -> int:
        return int(self.lat.cell_of(np.asarray(r, float)[:2]))

    def probs(self, path_means, cov=None) -> np.ndarray:
        """p(cell) of the stop point: the Gaussian at the last point of a rolled path (x, y), sum 1."""
        C = np.eye(2) * STOP_SD**2 if cov is None else np.asarray(cov, float)[:2, :2] + (0.0 if cov is None else 1e-6) * np.eye(2)
        return cell_probabilities(self.lat, np.asarray(path_means)[-1, :2], C, n=41)

    def top(self, p: np.ndarray, k: int = 3) -> list:
        return [[int(i), self.lat.label(int(i)), round(float(p[i]), 3)] for i in np.argsort(p)[::-1][:k]]
