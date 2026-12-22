"""Body-part-agnostic keypoint graph (WP7.7, proposal): named skeletons, subgraphs and visibility-driven selection.

A Skeleton names the nodes an estimator outputs and the edges between them. A Subgraph is a named node subset of one
skeleton with `required` nodes (must be visible for the subgraph to be usable) and an `anchor` pair that defines the
body-relative origin and unit (the role the shoulders play in `pose.normalise`).
`SubgraphSelector` picks the richest usable subgraph within a node budget, with hysteresis against flicker.
No estimator or camera imports; arrays are (N, 3) landmarks and (N,) visibilities as in the pose log.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Skeleton:
    name: str
    names: tuple[str, ...]
    edges: tuple[tuple[int, int], ...]

    @property
    def n(self) -> int:
        return len(self.names)

    def idx(self, *names: str) -> tuple[int, ...]:
        return tuple(self.names.index(n) for n in names)


_MP_POSE = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index", "right_index",
    "left_thumb", "right_thumb", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
)
_MP_POSE_EDGES = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26),
    (26, 28), (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32), (15, 17), (15, 19), (15, 21), (17, 19),
    (16, 18), (16, 20), (16, 22), (18, 20), (0, 11), (0, 12),
)
_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
_HAND = ("wrist",) + tuple(f"{f}_{j}" for f in _FINGERS for j in ("cmc_mcp", "pip_mcp", "dip_ip", "tip"))
# MediaPipe hand order: wrist, then four joints per finger. Thumb has CMC, MCP, IP, tip; the others MCP, PIP, DIP, tip.
_HAND_EDGES = tuple(
    e for f in range(5) for e in ((0, 1 + 4 * f), (1 + 4 * f, 2 + 4 * f), (2 + 4 * f, 3 + 4 * f), (3 + 4 * f, 4 + 4 * f))
)

MP_POSE33 = Skeleton("mp_pose33", _MP_POSE, _MP_POSE_EDGES)
HAND21 = Skeleton("hand21", _HAND, _HAND_EDGES)
SKELETONS = {s.name: s for s in (MP_POSE33, HAND21)}


@dataclass(frozen=True)
class Subgraph:
    name: str
    skeleton: Skeleton
    nodes: tuple[int, ...]
    required: tuple[int, ...]  # all must be visible
    anchor: tuple[int, int]  # origin = midpoint, unit = distance

    def __post_init__(self):
        if not set(self.required) <= set(self.nodes) or not set(self.anchor) <= set(self.nodes):
            raise ValueError(f"{self.name}: required and anchor nodes must belong to nodes")

    @property
    def n(self) -> int:
        return len(self.nodes)

    def usable(self, vis: np.ndarray | None, min_vis: float = 0.5) -> bool:
        return vis is not None and bool(np.all(vis[list(self.required)] >= min_vis))

    def normalise(self, lm: np.ndarray, flip: tuple[float, float, float] = (1.0, -1.0, -1.0)) -> np.ndarray | None:
        """Nodes only, origin at the anchor midpoint, unit = anchor distance; None if the anchor is degenerate.

        `flip` converts the estimator frame (y down, z away) to y up, z toward the camera, as `pose.normalise`.
        """
        a, b = lm[self.anchor[0]], lm[self.anchor[1]]
        scale = float(np.linalg.norm(a - b))
        if scale < 1e-3:
            return None
        return (lm[list(self.nodes)] - 0.5 * (a + b)) / scale * np.array(flip)


def _pose_presets() -> tuple[Subgraph, ...]:
    s = MP_POSE33
    sh = s.idx("left_shoulder", "right_shoulder")
    hips = s.idx("left_hip", "right_hip")
    torso = sh + hips
    right_hand = s.idx("right_wrist", "right_pinky", "right_index", "right_thumb")
    right_arm = s.idx("right_elbow") + right_hand
    left_arm = s.idx("left_elbow", "left_wrist", "left_pinky", "left_index", "left_thumb")
    head = tuple(range(0, 11))
    wrist = s.idx("right_wrist")
    return (
        Subgraph("full_body", s, tuple(range(s.n)), sh + hips + wrist, sh),
        Subgraph("upper_body", s, tuple(sorted(head + sh + left_arm + right_arm + hips)), sh + wrist, sh),
        Subgraph("hand_torso", s, tuple(sorted(sh + hips + right_hand)), sh + wrist, sh),
        Subgraph("hand_torso_nohips", s, tuple(sorted(sh + right_hand)), sh + wrist, sh),
        Subgraph("hand", s, tuple(sorted(right_hand)), wrist, s.idx("right_wrist", "right_index")),
    )


POSE_SUBGRAPHS = _pose_presets()


@dataclass
class SubgraphSelector:
    """Richest usable subgraph with at most `budget` nodes; falls back to None when nothing is usable.

    Hysteresis: moving to a *poorer* subgraph needs `down_frames` consecutive frames where the current one is unusable
    (a one-frame flicker does not switch); moving to a richer one needs `up_frames` consecutive frames of it being usable.
    Candidates are ordered richest first.
    """

    candidates: tuple[Subgraph, ...] = POSE_SUBGRAPHS
    budget: int | None = None
    min_vis: float = 0.5
    down_frames: int = 3
    up_frames: int = 10
    current: Subgraph | None = None
    _down: int = field(default=0, repr=False)
    _up: int = field(default=0, repr=False)
    _target: Subgraph | None = field(default=None, repr=False)

    def _best(self, vis) -> Subgraph | None:
        for c in sorted(self.candidates, key=lambda c: -c.n):
            if (self.budget is None or c.n <= self.budget) and c.usable(vis, self.min_vis):
                return c
        return None

    def update(self, vis: np.ndarray | None) -> Subgraph | None:
        best = self._best(vis)
        if self.current is None:
            self.current = best
        elif not self.current.usable(vis, self.min_vis) or (self.budget is not None and self.current.n > self.budget):
            self._up, self._down = 0, self._down + 1
            if self._down >= self.down_frames:
                self.current, self._down = best, 0
        else:
            self._down = 0
            if best is not None and best.n > self.current.n:
                self._up = self._up + 1 if best is self._target else 1
                self._target = best
                if self._up >= self.up_frames:
                    self.current, self._up = best, 0
            else:
                self._up = 0
        return self.current
