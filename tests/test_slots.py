import numpy as np

from kineticcomputing.interface.graph import MP_POSE33, POSE_SUBGRAPHS, block_adjacency
from kineticcomputing.interface.pose import synthetic_log
from kineticcomputing.interface.slots import SlotAssigner, fill_slots

SUB = {s.name: s for s in POSE_SUBGRAPHS}


def run(a, tracks, fps=30.0, labels=None):
    """tracks: list of callables t -> anchor or None (absent). Returns per-step list of {track index: slot}."""
    out, steps = [], int(max(tr.end for tr in tracks) * fps)
    for k in range(steps):
        t = k / fps
        present = [i for i, tr in enumerate(tracks) if tr.pos(t) is not None]
        u = a.assign(t, [tracks[i].pos(t) for i in present], None if labels is None else [labels[i] for i in present])
        out.append(dict(zip(present, u.slot_of)))
    return out


class Line:
    def __init__(self, p0, p1, t0, t1):
        self.p0, self.p1, self.t0, self.t1, self.end = np.array(p0, float), np.array(p1, float), t0, t1, t1

    def pos(self, t):
        if not self.t0 <= t <= self.t1:
            return None
        return self.p0 + (self.p1 - self.p0) * (t - self.t0) / (self.t1 - self.t0)


def test_entry_exit_and_timeout_free_a_slot():
    a = SlotAssigner(capacity=2, timeout=0.3)
    u = a.assign(0.0, [[0.2, 0.5]])
    assert u.slot_of == [0] and u.started == {0}
    u = a.assign(0.1, [[0.21, 0.5], [0.8, 0.5]])
    assert u.slot_of == [0, 1] and u.started == {1}
    u = a.assign(0.2, [[0.22, 0.5]])  # second person leaves: slot 1 stays reserved until the timeout
    assert u.slot_of == [0] and not u.freed
    a.assign(0.3, [[0.23, 0.5]])
    u = a.assign(0.45, [[0.24, 0.5]])
    assert u.freed == {1} and a.occupied == {0}
    assert a.assign(0.5, [[0.24, 0.5], [0.8, 0.5]]).started == {1}  # a newcomer reuses it and resets its filters


def test_over_capacity_is_dropped_explicitly():
    u = SlotAssigner(capacity=2).assign(0.0, [[0.1, 0.5], [0.5, 0.5], [0.9, 0.5]])
    assert u.slot_of.count(None) == 1 and sorted(s for s in u.slot_of if s is not None) == [0, 1]


def test_crossing_keeps_identity():
    tracks = [Line([0.1, 0.5], [0.9, 0.5], 0, 2), Line([0.9, 0.52], [0.1, 0.52], 0, 2)]
    res = run(SlotAssigner(capacity=2, max_dist=0.3), tracks)
    assert {r[0] for r in res} == {0} and {r[1] for r in res} == {1}


def test_labels_keep_hands_apart_when_they_cross():
    tracks = [Line([0.4, 0.5], [0.6, 0.5], 0, 1), Line([0.6, 0.5], [0.4, 0.5], 0, 1)]
    res = run(SlotAssigner(capacity=2, predict=False), tracks, labels=["Left", "Right"])
    assert {r[0] for r in res} == {0} and {r[1] for r in res} == {1}


def test_gap_longer_than_timeout_starts_a_new_identity():
    a = SlotAssigner(capacity=2, timeout=0.2)
    a.assign(0.0, [[0.5, 0.5]])
    u = a.assign(0.5, [[0.5, 0.5]])
    assert u.freed == {0} and u.started == {0}


def test_fill_and_subgraph_slots_treat_empty_slots_as_masked():
    fr = synthetic_log(seconds=1)[0]
    a = SlotAssigner(capacity=3)
    u = a.assign(0.0, [[0.0, 0.0]])
    X, m = fill_slots(3, 33, u, [fr.lm], [fr.vis])
    Xn, mn = SUB["upper_body"].normalise_slots(X, m)
    assert Xn.shape == (3, SUB["upper_body"].n, 3)
    assert mn[0].min() > 0 and not mn[1:].any() and not Xn[1:].any()
    np.testing.assert_allclose(Xn[0], SUB["upper_body"].normalise(fr.lm))


def test_block_adjacency_has_no_cross_slot_edges():
    A = block_adjacency(MP_POSE33, 2)
    n = MP_POSE33.n
    assert A.shape == (2 * n, 2 * n) and (A == A.T).all()
    assert A[:n, n:].sum() == 0 and A[n:, :n].sum() == 0 and A[:n, :n].sum() == 2 * len(MP_POSE33.edges)


def test_empty_frames_are_valid_and_still_time_out_slots():
    a = SlotAssigner(capacity=2, timeout=0.2)
    a.assign(0.0, [[0.5, 0.5]])
    assert a.assign(0.1, []).slot_of == [] and a.occupied == {0}
    u = a.assign(0.5, [])
    assert u.freed == {0} and a.occupied == set()
    assert a.assign(0.6, [[0.5, 0.5]]).started == {0}
