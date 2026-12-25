"""Slot state of the tracked people or hands (WP7.15): X (S, N, 3) normalised nodes and m (S, N) presence, one frame.

`SlotState` is what Flux reads. A single-person input is one filled slot (`single`); the multi-person inputs fill up to
`capacity` slots through `slots.SlotAssigner`. It also carries what the dev panel and the viewer read from an input's
mapper (`pose`, `n_seen`, `n_missing`, `mirror`), taken from the first occupied slot.
"""

import numpy as np

MIN_VIS = 0.5


class SlotState:
    def __init__(self, capacity: int = 1, n_nodes: int = 0, mirror: bool = False, full: float = 1.0):
        self.capacity, self.mirror, self.full = capacity, mirror, full
        self.X, self.m = np.zeros((capacity, n_nodes, 3)), np.zeros((capacity, n_nodes))
        self.img = np.zeros((capacity, n_nodes, 2))
        self.n_seen = self.n_missing = 0
        self.selection = None  # graph.Selection of the pose input (None: every node); inputs with their own normaliser apply it themselves
        self.t, self.started, self.norms = 0.0, set(), None  # norms: per-slot normaliser objects, when the input has them

    def set(self, t: float, X, m, img=None, started=()) -> None:
        self.t, self.X, self.m = t, np.asarray(X, float), np.asarray(m, float)
        self.img = np.zeros(self.X.shape[:2] + (2,)) if img is None else np.asarray(img, float)
        self.started |= set(started)
        self.n_seen += 1
        self.n_missing += not self.occupied.any()

    def take_started(self) -> set:
        s, self.started = self.started, set()
        return s

    @property
    def occupied(self) -> np.ndarray:
        return (self.m >= MIN_VIS).any(axis=1)

    @property
    def first(self) -> int | None:
        occ = np.flatnonzero(self.occupied)
        return int(occ[0]) if len(occ) else None

    @property
    def pose(self) -> np.ndarray | None:
        s = self.first
        return None if s is None else self.X[s]

    @property
    def normalise_fn(self):
        s = self.first
        return None if s is None or self.norms is None else self.norms[s]

    @property
    def count(self) -> str:
        return f"{int(self.occupied.sum())}/{self.capacity}"


def slots_of(inp, selection=None) -> SlotState:
    """The input's slot state; a single-person input (one pose, hand or face through its mapper) is one filled slot."""
    if getattr(inp, "slots", None) is not None:
        inp.slots.selection = selection
        return inp.slots
    m = inp.map
    st = SlotState(1, 0, m.mirror, m.full)
    st.n_seen, st.n_missing, st.t = m.n_seen, m.n_missing, m._t or 0.0
    if m.pose is not None:
        vis = (getattr(inp, "graph", None) or (None, None))[1]
        st.X = m.pose[None]
        xy = (getattr(inp, "graph", None) or (None, None))[0]
        st.img = np.zeros((1, len(m.pose), 2)) if xy is None or len(xy) != len(m.pose) else np.asarray(xy, float)[None]
        st.m = (np.ones((1, len(m.pose))) if vis is None or len(vis) != len(m.pose) else np.asarray(vis, float)[None])
        st.norms = [m.normalise_fn]
        if selection is not None and st.X.shape[1] == len(selection.mask()):
            st.m = st.m * selection.mask()  # already shoulder-normalised: mask only, the origin and unit stay
    return st
