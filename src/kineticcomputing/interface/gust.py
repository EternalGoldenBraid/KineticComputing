"""Local gust effector on the planar substrate (WP7.20, proposal): one pointer per cluster of a coarsened skeleton graph.

    labels, J = coarsen(graph, level)        level 0: every node its own cluster; each level up pools the graph (see `coarsen`)
    p_j = sum_{n in j} w_n r_n / sum w_n     pointer of cluster j (Selection weights); u_j = its velocity
    G(r) = sum_j K(|r - p_j|) u_j gain,      K(d) = exp(-d^2 / 2 ell^2)

Each pointer is a source of force; ell is a fixed constant here (open: scale it with the cluster extent). `mode` is the
switch for a later sink (force toward p_j); only "source" is implemented. Only the coarsest level makes a single pointer.
A single pointer is the special case p (2,), u (2,): every function takes one pointer or arrays p, u of shape (J, 2).
Nothing reads a cue.

Carrier. The wave substrate stays as the carrier: `set_flux_drive` writes G(r) on the plane grid (the same on every z
layer, no z component) as `flux.drive` instead of the Gaussian node injection of the flux, and the unchanged
`Flux.step` turns it into F, P; the sphere samples F as before. It adds no state, the planar `wind_tpc.Substrate` is the
same law, and a uniform gust is the uniform wind (with `shaped=True` the dead zone and saturation of `Flux.shape` apply
to the summed drive, and ell -> infinity with one pointer and gain 1 is the drive of a uniform flux with v_mean = u).
The predictor's wind state s = (F, P) is the carrier state: causal, cue free, local where the gust acted.

`gust_force(r, p, u, ell, gain)` is the same G(r) as an instantaneous push for use without a carrier (the sphere force
m r'' = G(r) - grad U - gamma r'). Pure numpy.
"""

from functools import lru_cache

import numpy as np

V_DEAD = 0.03
V_FULL = 0.3


def shape(v, v_dead: float = V_DEAD, v_full: float = V_FULL) -> np.ndarray:
    """Dead zone and saturation of Flux.shape, on the last axis: |v| below v_dead gives 0, above v_full gives unit length."""
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    g = np.clip((n - v_dead) / (v_full - v_dead), 0.0, 1.0)
    return np.where(n > 1e-9, v / np.maximum(n, 1e-9) * g, 0.0)


def pointer(nodes_pos, weights=None, ok=None):
    """p = weighted mean of the node positions (N, 2 or 3 -> 2); None if the total weight is 0 (nobody to point)."""
    pos = np.asarray(nodes_pos, float)[:, :2]
    w = np.ones(len(pos)) if weights is None else np.asarray(weights, float)
    if ok is not None:
        w = w * np.asarray(ok, float)
    s = w.sum()
    return None if s <= 0 else (w[:, None] * pos).sum(0) / s


def gust(r, p, u, ell: float, gain: float = 1.0, mode: str = "source", shaped: bool = False) -> np.ndarray:
    """G at points r (..., 2): sum_j K(|r - p_j|) u_j gain. p, u: one pointer (2,) or J pointers (J, 2); J = 0 gives 0."""
    if mode != "source":
        raise NotImplementedError("only mode='source' is implemented (a sink would point toward p)")
    r = np.asarray(r, float)[..., :2]
    P = np.asarray(p, float).reshape(-1, 2) if np.size(p) else np.zeros((0, 2))
    U = np.asarray(u, float).reshape(-1, 2) if np.size(u) else np.zeros((0, 2))
    d2 = ((r[..., None, :] - P) ** 2).sum(-1)
    g = np.einsum("...j,jc->...c", np.exp(-d2 / (2.0 * ell**2)), U)
    return gain * (shape(g) if shaped else g)


def gust_force(r, p, u, ell: float, gain: float = 1.0, mode: str = "source") -> np.ndarray:
    """The force (3,) on a sphere at r (2 or 3 numbers) from the pointers p, u (one or (J, 2)); the z component is 0."""
    return np.append(gust(np.asarray(r, float)[:2], p, u, ell, gain, mode), 0.0)


@lru_cache(maxsize=4)
def _plane(n: int) -> np.ndarray:
    g = np.linspace(-1.0, 1.0, n)
    out = np.stack(np.meshgrid(g, g, indexing="ij"), -1)
    out.flags.writeable = False
    return out


def set_flux_drive(flux, p, u, ell: float, gain: float = 1.0, mode: str = "source", shaped: bool = True) -> None:
    """Carrier hook: write G on the plane grid of a controlmode.Flux as its drive (call after observe, before step).

    p, u in cube coordinates (as flux.nodes), one pointer or (J, 2); p = None or empty (nobody in view) gives zero drive. The drive has the units of
    shape(v): Flux.step multiplies it by kappa, as for the uniform substrate."""
    flux.drive[:] = 0.0
    if p is None or np.size(p) == 0:
        return
    flux.drive[..., :2] = gust(_plane(flux.n), p, u, ell, gain, mode, shaped)[:, :, None, :]


class PointerTracker:
    """Pointer and its velocity from successive frames: p from `pointer`, u = (p_t - p_{t-1}) / dt, smoothed by the
    exponential factor `smooth` in [0, 1) (0 = none). u is 0 on the first frame and when the pointer was lost."""

    def __init__(self, smooth: float = 0.0):
        self.smooth = smooth
        self.p = None
        self.t = None
        self.u = np.zeros(2)

    def __call__(self, nodes_pos, weights, ok, t: float):
        p = pointer(nodes_pos, weights, ok)
        if p is None or self.p is None or t <= self.t:
            self.u = np.zeros(2)
        else:
            self.u = self.smooth * self.u + (1 - self.smooth) * (p - self.p) / (t - self.t)
        self.p, self.t = p, t
        return p, self.u.copy()


def _adjacency(graph, nodes=None) -> np.ndarray:
    """Symmetric 0/1 adjacency (N, N) of a Skeleton (edges), or of a given matrix; `nodes` restricts to the induced subgraph
    (the result is then indexed by position in `nodes`)."""
    if hasattr(graph, "edges"):
        A = np.zeros((graph.n, graph.n))
        for i, j in graph.edges:
            A[i, j] = A[j, i] = 1.0
    else:
        A = (np.asarray(graph, float) != 0).astype(float)
        A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)
    return A if nodes is None else A[np.ix_(nodes, nodes)]


def mirror_of(skeleton) -> np.ndarray:
    """Node permutation swapping left_X and right_X (other nodes fixed) of a Skeleton by name."""
    names = list(skeleton.names)
    out = np.arange(len(names))
    for i, n in enumerate(names):
        for a, b in (("left_", "right_"), ("right_", "left_")):
            if n.startswith(a) and b + n[len(a):] in names:
                out[i] = names.index(b + n[len(a):])
    return out


def _match(clusters: list[list[int]], A: np.ndarray, sigma=None) -> tuple[list[list[int]], bool]:
    """One round of heavy-edge matching: each cluster, in canonical order, merges with the unmatched neighbouring cluster
    sharing the most edges (ties: the canonical order). Returns the new clusters and whether any pair merged.

    `sigma` (a node permutation, an involution) makes the result mirror symmetric: a merge c + d is applied together with
    its image sigma(c) + sigma(d); a cluster that is not its own image merges into a mirror-invariant one together with its
    image (c + sigma(c) + d). The canonical order uses min(i, sigma(i)), so left and right do not differ."""
    sg = np.arange(len(A)) if sigma is None else np.asarray(sigma)
    key = lambda c: (min(min(i, sg[i]) for i in clusters[c]), min(clusters[c]))
    B = np.zeros((len(clusters), len(A)))
    for c, nodes in enumerate(clusters):
        B[c, nodes] = 1.0
    W = B @ A @ B.T
    np.fill_diagonal(W, 0.0)
    where = {frozenset(c): j for j, c in enumerate(clusters)}
    mir = [where[frozenset(int(sg[i]) for i in c)] for c in clusters]
    done, out, merged = np.zeros(len(clusters), bool), [], False
    for c in sorted(range(len(clusters)), key=key):
        if done[c]:
            continue
        done[c] = True
        inv = mir[c] == c
        cand = [d for d in range(len(clusters)) if not done[d] and W[c, d] > 0 and d != c]
        if cand:
            d = max(cand, key=lambda d: (W[c, d], tuple(-x for x in key(d))))
            if not inv and mir[c] == d:
                groups = [[c, d]]
            elif inv and mir[d] == d:
                groups = [[c, d]]
            elif inv:
                groups = [[c, d, mir[d]]]
            elif mir[d] == d:
                groups = [[c, mir[c], d]]
            else:
                groups = [[c, d], [mir[c], mir[d]]]
            for g in groups:
                done[g] = True
                out.append(sorted(sum((clusters[x] for x in g), [])))
            merged = True
        else:
            out.append(clusters[c])
            if not inv:
                done[mir[c]] = True
                out.append(clusters[mir[c]])
    return sorted(out, key=lambda x: x[0]), merged


def _clusters(graph, level: int, nodes=None, rounds: int = 1, mirror="auto") -> list[list[int]]:
    ids = list(range(len(_adjacency(graph)))) if nodes is None else sorted(int(n) for n in nodes)
    A = _adjacency(graph, ids if nodes is not None else None)
    sigma = None
    if isinstance(mirror, str) and mirror == "auto":
        mirror = mirror_of(graph) if hasattr(graph, "edges") else None
    if mirror is not None:
        pos = {n: k for k, n in enumerate(ids)}
        sigma = np.array([pos.get(int(mirror[n]), k) for k, n in enumerate(ids)])  # a node whose mirror is not selected is its own
    clusters = [[i] for i in range(len(ids))]
    for _ in range(max(level, 0)):
        if len(clusters) <= 1:
            break
        any_merge = False
        for _ in range(rounds):
            clusters, merged = _match(clusters, A, sigma)
            any_merge |= merged
        if not any_merge:
            clusters = [sorted(sum(clusters, []))]
    return [[ids[i] for i in c] for c in clusters]


def coarsen(graph, level: int = 0, nodes=None, rounds: int = 1, mirror="auto"):
    """Coarsen the graph to `level`: returns (labels, n_clusters), labels an int array over all graph nodes (cluster index
    by lowest node id, -1 for nodes not selected).

    Level 0: every selected node is its own cluster (one pointer each). Each level up is `rounds` (default 1) rounds of
    heavy-edge matching: a cluster merges with its neighbour sharing the most edges (ties: lowest id), so a level roughly
    halves the count; with rounds = 2 a 4x4 grid goes 16 -> 4 (2x2 blocks) -> 1 per level, like image pooling. With the
    default, the 4x4 grid takes 16 -> 8 (row pairs) -> 4 (2x2 blocks) -> 2 -> 1. Components that do not touch (two hands
    without the torso) never merge by matching; they are joined only when nothing else can merge: the top level is
    always a single pointer. Levels beyond the top stay at the top. `graph` is a Skeleton or a symmetric adjacency matrix
    (graph.block_adjacency for several slots); `nodes` restricts to the induced subgraph of a Selection.

    Mirror symmetry: for a Skeleton, `mirror=\"auto\"` pairs left_X with right_X (a permutation can be given instead, None
    turns it off) and the matching merges a pair of clusters together with its mirror image, so the clusters of a
    symmetric body are mirror images and symmetric motion gives zero net drive at the midline. A node whose mirror is not
    selected counts as its own mirror."""
    n_all = graph.n if hasattr(graph, "edges") else len(graph)
    labels = np.full(n_all, -1, int)
    cl = _clusters(graph, level, nodes, rounds, mirror)
    for j, c in enumerate(cl):
        labels[list(c)] = j
    return labels, len(cl)


def top_level(graph, nodes=None, rounds: int = 1, mirror="auto") -> int:
    """The smallest level at which `coarsen` gives a single pointer."""
    lv = 0
    while len(_clusters(graph, lv, nodes, rounds, mirror)) > 1:
        lv += 1
    return lv


def _sided(fmt: str, *names: str) -> list[list[str]]:
    return [[f"{side}_{n}" for n in names] for side in ("left", "right")] if fmt == "sided" else [list(names)]


def _pose_levels() -> list[list[list[str]]]:
    """Fixed anatomical clusters of mp_pose33, per level 1.. (nodes not listed stay single). Left/right come in pairs,
    so the clusters are mirror images; head and torso are one mirror-invariant cluster each from level 2."""
    S = lambda *n: _sided("sided", *n)  # noqa: E731
    face = [["nose"], ["mouth_left", "mouth_right"], *S("eye_inner", "eye", "eye_outer"), *S("ear")]
    head = ["nose", "mouth_left", "mouth_right", *(f"{s}_{n}" for s in ("left", "right") for n in ("eye_inner", "eye", "eye_outer", "ear"))]
    torso = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
    l1 = [*face, *S("thumb"), *S("pinky", "index"), *S("heel", "foot_index")]
    l2 = [head, torso, *S("wrist", "thumb", "pinky", "index"), *S("ankle", "heel", "foot_index")]
    l3 = [head, torso, *S("elbow", "wrist", "thumb", "pinky", "index"), *S("knee", "ankle", "heel", "foot_index")]
    l4 = [head + torso, *[sum(g, []) for g in zip(S("elbow", "wrist", "thumb", "pinky", "index"), S("knee", "ankle", "heel", "foot_index"))]]
    return [l1, l2, l3, l4]


def _hand_levels() -> list[list[list[str]]]:
    fingers = ("thumb", "index", "middle", "ring", "pinky")
    joints = lambda f: (("cmc", "mcp", "ip", "tip") if f == "thumb" else ("mcp", "pip", "dip", "tip"))  # noqa: E731
    l1 = [g for f in fingers for g in ([f"{f}_{j}" for j in joints(f)[:2]], [f"{f}_{j}" for j in joints(f)[2:]])]
    l2 = [[f"{f}_{j}" for j in joints(f)] for f in fingers]
    l3 = [l2[0], [n for g in l2[1:] for n in g] + ["wrist"]]
    return [l1, l2, l3]


ANATOMICAL = {"mp_pose33": _pose_levels, "hand21": _hand_levels}


def anatomical_top_level(skeleton) -> int:
    """The level at which `coarsen_anatomical` gives a single pointer (one above the last table level)."""
    return len(ANATOMICAL[skeleton.name]()) + 1


def coarsen_anatomical(skeleton, level: int = 0, nodes=None):
    """Fixed anatomical clusters; returns (labels, n_clusters) like `coarsen` (-1 for unselected nodes, clusters without a
    selected node vanish, cluster index by lowest node id). mp_pose33, each side with its mirror image:
    level 0 every node; 1 face parts (nose, mouth, eyes, ears), thumb, pinky+index, foot (heel+toe); 2 hand (wrist and
    fingers), foot (ankle+foot), head, torso (shoulders+hips), elbow, knee; 3 arm (elbow+hand), leg (knee+foot), head,
    torso; 4 left side (arm+leg), right side, centre (head+torso); 5 one pointer. The hands stay separate until the top.
    hand21: 1 finger halves, 2 five fingers, 3 thumb | rest+wrist, 4 one pointer. Levels beyond the top stay at the top."""
    table = ANATOMICAL[skeleton.name]()
    top = len(table) + 1
    sel = set(range(skeleton.n) if nodes is None else (int(i) for i in nodes))
    labels = np.full(skeleton.n, -1, int)
    if level >= top:
        groups = [sorted(sel)]
    else:
        groups = [[i] for i in sorted(sel)]
        if level >= 1:
            assigned = {}
            for g in table[min(level, len(table)) - 1]:
                ids = [skeleton.names.index(n) for n in g]
                for i in ids:
                    assigned[i] = ids[0]
            by = {}
            for i in sorted(sel):
                by.setdefault(assigned.get(i, i), []).append(i)
            groups = list(by.values())
    for j, g in enumerate(sorted(g for g in groups if g)):
        labels[g] = j
    return labels, len([g for g in groups if g])


def pointers(nodes_pos, weights, ok, labels):
    """Pointers of the clusters in `labels`: (P (J, 2), ids), the weighted mean positions (weights default to 1, `ok`
    masks) of the clusters that have weight, and their cluster indices. nodes_pos is (N, 2 or 3), indexed like labels."""
    pos = np.asarray(nodes_pos, float)[:, :2]
    labels = np.asarray(labels)
    w = np.ones(len(pos)) if weights is None else np.asarray(weights, float)
    if ok is not None:
        w = w * np.asarray(ok, float)
    J = int(labels.max()) + 1 if labels.size else 0
    k = labels >= 0
    lab = labels[k]
    ws = np.bincount(lab, weights=w[k], minlength=J)
    ids = np.flatnonzero(ws > 0)
    S = np.stack([np.bincount(lab, weights=w[k] * pos[k, d], minlength=J) for d in (0, 1)], axis=1)
    return S[ids] / ws[ids, None], ids


class MultiPointerTracker:
    """Pointers and velocities of the clusters from successive frames: p_j = weighted mean of the cluster's nodes, u_j the
    weighted mean of their finite-difference velocities over nodes seen in both frames (so a node dropping out does not
    jerk the pointer), exponentially smoothed by `smooth` in [0, 1); `hold` (seconds, default 0 = off) keeps a pointer that
    has just lost all its nodes at its last position and velocity. Returns (P (J, 2), U (J, 2)) for the clusters with
    weight; `.ids` are their cluster indices. A pointer's u is 0 on its first frame."""

    def __init__(self, labels, smooth: float = 0.0, hold: float = 0.0):
        self.hold = hold
        self._last = {}
        self.labels = np.asarray(labels)
        self.clusters = [np.flatnonzero(self.labels == j) for j in range(int(self.labels.max()) + 1)]
        self.smooth = smooth
        self.prev = None
        self.prev_ok = None
        self.t = None
        self.u = np.zeros((len(self.clusters), 2))
        self.seen = np.zeros(len(self.clusters), bool)
        self.ids = np.zeros(0, int)

    def __call__(self, nodes_pos, weights, ok, t: float):
        pos = np.asarray(nodes_pos, float)[:, :2]
        ok = np.ones(len(pos), bool) if ok is None else np.asarray(ok, bool)
        w = np.ones(len(pos)) if weights is None else np.asarray(weights, float)
        P, ids = pointers(pos, w, ok, self.labels)
        U = np.zeros((len(self.clusters), 2))
        if self.prev is not None and t > self.t:
            both = ok & self.prev_ok
            vel = np.where(both[:, None], (pos - self.prev) / (t - self.t), 0.0)
            P2, ids2 = pointers(vel, w, both, self.labels)  # weighted mean of the velocities over nodes seen in both frames
            U[ids2] = P2
        active = np.zeros(len(self.clusters), bool)
        active[ids] = True
        first = ~(self.seen & active)
        self.u = np.where(first[:, None], 0.0, self.smooth * self.u + (1 - self.smooth) * U)
        self.u[~active] = 0.0
        self.seen, self.prev, self.prev_ok, self.t, self.ids = active, pos.copy(), ok.copy(), t, ids
        Uo = self.u[ids].copy()
        if self.hold > 0:  # a pointer lost for less than `hold` seconds keeps its last position and velocity
            for k, j in enumerate(ids):
                self._last[int(j)] = (P[k], Uo[k], t)
            keep = [j for j, (_, _, t0) in self._last.items() if j not in set(ids.tolist()) and t - t0 <= self.hold]
            self._last = {j: v for j, v in self._last.items() if t - v[2] <= self.hold}
            if keep:
                P = np.vstack([P] + [self._last[j][0] for j in keep])
                Uo = np.vstack([Uo] + [self._last[j][1] for j in keep])
                self.ids = np.concatenate([ids, keep]).astype(int)
        return P, Uo
