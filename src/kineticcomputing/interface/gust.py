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


def set_flux_drive(flux, p, u, ell: float, gain: float = 1.0, mode: str = "source", shaped: bool = True) -> None:
    """Carrier hook: write G on the plane grid of a controlmode.Flux as its drive (call after observe, before step).

    p, u in cube coordinates (as flux.nodes), one pointer or (J, 2); p = None or empty (nobody in view) gives zero drive. The drive has the units of
    shape(v): Flux.step multiplies it by kappa, as for the uniform substrate."""
    flux.drive[:] = 0.0
    if p is None or np.size(p) == 0:
        return
    g = np.linspace(-1.0, 1.0, flux.n)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    flux.drive[..., :2] = gust(np.stack([gx, gy], -1), p, u, ell, gain, mode, shaped)[:, :, None, :]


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


def _match(clusters: list[list[int]], A: np.ndarray) -> tuple[list[list[int]], bool]:
    """One round of heavy-edge matching: each cluster, in order of its lowest node, merges with the unmatched neighbouring
    cluster sharing the most edges (ties: the lowest). Returns the new clusters and whether any pair merged."""
    B = np.zeros((len(clusters), len(A)))
    for c, nodes in enumerate(clusters):
        B[c, nodes] = 1.0
    W = B @ A @ B.T
    np.fill_diagonal(W, 0.0)
    done, out, merged = np.zeros(len(clusters), bool), [], False
    for c in range(len(clusters)):
        if done[c]:
            continue
        done[c] = True
        cand = np.flatnonzero((W[c] > 0) & ~done)
        if len(cand):
            j = cand[np.argmax(W[c, cand])]
            done[j] = True
            out.append(sorted(clusters[c] + clusters[j]))
            merged = True
        else:
            out.append(clusters[c])
    return sorted(out, key=lambda x: x[0]), merged


def _clusters(graph, level: int, nodes=None, rounds: int = 1) -> list[list[int]]:
    ids = list(range(len(_adjacency(graph)))) if nodes is None else sorted(int(n) for n in nodes)
    A = _adjacency(graph, ids if nodes is not None else None)
    clusters = [[i] for i in range(len(ids))]
    for _ in range(max(level, 0)):
        if len(clusters) <= 1:
            break
        any_merge = False
        for _ in range(rounds):
            clusters, merged = _match(clusters, A)
            any_merge |= merged
        if not any_merge:
            clusters = [sorted(sum(clusters, []))]
    return [[ids[i] for i in c] for c in clusters]


def coarsen(graph, level: int = 0, nodes=None, rounds: int = 1):
    """Coarsen the graph to `level`: returns (labels, n_clusters), labels an int array over all graph nodes (cluster index
    by lowest node id, -1 for nodes not selected).

    Level 0: every selected node is its own cluster (one pointer each). Each level up is `rounds` (default 1) rounds of
    heavy-edge matching: a cluster merges with its neighbour sharing the most edges (ties: lowest id), so a level roughly
    halves the count; with rounds = 2 a 4x4 grid goes 16 -> 4 (2x2 blocks) -> 1 per level, like image pooling. With the
    default, the 4x4 grid takes 16 -> 8 (row pairs) -> 4 (2x2 blocks) -> 2 -> 1. Components that do not touch (two hands
    without the torso) never merge by matching; they are joined only when nothing else can merge: the top level is
    always a single pointer. Levels beyond the top stay at the top. `graph` is a Skeleton or a symmetric adjacency matrix
    (graph.block_adjacency for several slots); `nodes` restricts to the induced subgraph of a Selection.

    Matching follows node order, so the clusters of a symmetric body are not mirror images of each other."""
    n_all = graph.n if hasattr(graph, "edges") else len(graph)
    labels = np.full(n_all, -1, int)
    cl = _clusters(graph, level, nodes, rounds)
    for j, c in enumerate(cl):
        labels[list(c)] = j
    return labels, len(cl)


def top_level(graph, nodes=None, rounds: int = 1) -> int:
    """The smallest level at which `coarsen` gives a single pointer."""
    lv = 0
    while len(_clusters(graph, lv, nodes, rounds)) > 1:
        lv += 1
    return lv


def pointers(nodes_pos, weights, ok, labels):
    """Pointers of the clusters in `labels`: (P (J, 2), ids), the weighted mean positions (weights default to 1, `ok`
    masks) of the clusters that have weight, and their cluster indices. nodes_pos is (N, 2 or 3), indexed like labels."""
    pos = np.asarray(nodes_pos, float)[:, :2]
    labels = np.asarray(labels)
    w = np.ones(len(pos)) if weights is None else np.asarray(weights, float)
    if ok is not None:
        w = w * np.asarray(ok, float)
    P, ids = [], []
    for j in range(int(labels.max()) + 1 if labels.size else 0):
        c = labels == j
        if w[c].sum() > 0:
            P.append((w[c, None] * pos[c]).sum(0) / w[c].sum())
            ids.append(j)
    return np.array(P).reshape(-1, 2), np.array(ids, int)


class MultiPointerTracker:
    """Pointers and velocities of the clusters from successive frames: p_j = weighted mean of the cluster's nodes, u_j the
    weighted mean of their finite-difference velocities over nodes seen in both frames (so a node dropping out does not
    jerk the pointer), exponentially smoothed by `smooth` in [0, 1). Returns (P (J, 2), U (J, 2)) for the clusters with
    weight; `.ids` are their cluster indices. A pointer's u is 0 on its first frame."""

    def __init__(self, labels, smooth: float = 0.0):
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
            for j, c in enumerate(self.clusters):
                wb = (w[c] * both[c]).sum()
                U[j] = (w[c, None] * both[c, None] * vel[c]).sum(0) / wb if wb > 0 else 0.0
        active = np.zeros(len(self.clusters), bool)
        active[ids] = True
        first = ~(self.seen & active)
        self.u = np.where(first[:, None], 0.0, self.smooth * self.u + (1 - self.smooth) * U)
        self.u[~active] = 0.0
        self.seen, self.prev, self.prev_ok, self.t, self.ids = active, pos.copy(), ok.copy(), t, ids
        return P, self.u[ids].copy()
