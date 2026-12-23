"""Slot assignment for multi-person / multi-hand state (WP7.15, proposal). No camera or estimator imports.

The state is a preallocated tensor X (S, N, 3) with presence mask m (S, N). Each frame the detector returns a variable
list of detections; `SlotAssigner` keeps their identity across frames by giving each one a slot, `fill_slots`
writes them into (X, m), and everything downstream sees only (X, m): an empty slot is m = 0.

Matching is Hungarian on anchor distance (the anchor is a body-part point per detection, e.g. shoulder midpoint for a
person or wrist for a hand), with a constant-velocity prediction of each slot's anchor. A hard gate `max_dist` and, when both
sides carry a label (hand handedness), a label-equality constraint. A slot unseen for `timeout` seconds is freed.
`SlotUpdate.started` lists slots that begin a new identity this frame (reset their One-Euro / calibration state);
`freed` lists slots released by timeout. Detections beyond capacity get slot None (dropped, explicit).
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

_BIG = 1e6


@dataclass
class SlotUpdate:
    slot_of: list  # per detection: slot index or None (over capacity)
    started: set = field(default_factory=set)  # slots with a new identity this frame: reset per-slot filters
    freed: set = field(default_factory=set)  # slots released by timeout this frame


class SlotAssigner:
    def __init__(self, capacity: int = 2, max_dist: float = 0.3, timeout: float = 0.5, predict: bool = True):
        self.capacity, self.max_dist, self.timeout, self.predict = capacity, max_dist, timeout, predict
        self._tr: dict[int, dict] = {}

    def reset(self):
        self._tr.clear()

    @property
    def occupied(self) -> set:
        return set(self._tr)

    def _expected(self, tr, t):
        return tr["a"] + (tr["v"] * (t - tr["t"]) if self.predict else 0.0)

    def assign(self, t: float, anchors, labels=None) -> SlotUpdate:
        """`anchors` (D, k) per detection; `labels` optional list of str ("" = unknown)."""
        anchors = np.asarray(anchors, float)
        anchors = anchors.reshape(len(anchors), -1) if len(anchors) else np.zeros((0, 1))
        labels = list(labels) if labels is not None else [""] * len(anchors)
        freed = {s for s, tr in self._tr.items() if t - tr["t"] > self.timeout}
        for s in freed:
            del self._tr[s]
        slot_of: list = [None] * len(anchors)
        slots = sorted(self._tr)
        if slots and len(anchors):
            cost = np.full((len(anchors), len(slots)), _BIG)
            for j, s in enumerate(slots):
                tr = self._tr[s]
                d = np.linalg.norm(anchors - self._expected(tr, t), axis=1)
                for i in range(len(anchors)):
                    if d[i] <= self.max_dist and not (labels[i] and tr["label"] and labels[i] != tr["label"]):
                        cost[i, j] = d[i]
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < _BIG:
                    slot_of[i] = slots[j]
        started = set()
        for i in range(len(anchors)):
            if slot_of[i] is None:
                free = [s for s in range(self.capacity) if s not in self._tr and s not in slot_of]
                if free:
                    slot_of[i] = free[0]
                    started.add(free[0])
                    self._tr[free[0]] = {"a": anchors[i], "v": np.zeros_like(anchors[i]), "t": t, "label": labels[i]}
        for i, s in enumerate(slot_of):
            if s is None:
                continue
            tr = self._tr[s]
            if s not in started:
                dt = t - tr["t"]
                if dt > 0:
                    tr["v"] = 0.5 * tr["v"] + 0.5 * (anchors[i] - tr["a"]) / dt
                tr["a"], tr["t"] = anchors[i], t
                tr["label"] = tr["label"] or labels[i]
        return SlotUpdate(slot_of, started, freed)


def fill_slots(capacity: int, n_nodes: int, update: SlotUpdate, lms, viss):
    """Write detections into (X (S, N, 3), m (S, N)); unassigned slots stay zero with mask 0."""
    X, m = np.zeros((capacity, n_nodes, 3)), np.zeros((capacity, n_nodes))
    for s, lm, vis in zip(update.slot_of, lms, viss):
        if s is not None:
            X[s], m[s] = lm, vis
    return X, m
