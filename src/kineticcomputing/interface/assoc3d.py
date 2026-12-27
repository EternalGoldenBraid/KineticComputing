"""Pose-graph-agnostic multi-instance cross-camera association and 3D fusion (WP7.26c).

Associates M detected instances of any keypoint graph (Skeleton(n, edges): one or two hands,
full body MP_POSE33, face, etc.) across calibrated cameras and across time, and maintains one
Fuser3D(n) track per active instance.

Cross-camera pairing cost combines:
1. Mean pixel reprojection error of DLT-triangulated shared visible nodes (encodes epipolar + cheirality).
2. Rigid edge-length consistency over `edges` (generalising bone length to arbitrary graph edges;
   per-edge `edge_sigma` lets deformable edges such as mouth opening carry wide tolerance or inf).
3. Soft optional estimator label tie-breaker (e.g. handedness for hands; empty for body/face).

Across frames, detections in each camera match active 3D tracks via Hungarian assignment on projected
3D reprojection error (with constant-velocity prediction from Fuser3D), and unmatched detections form
new tracks via cross-camera Hungarian assignment on `pair_cost`.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .camgeom import normalise, triangulate
from .fuse3d import Camera3D, Fuser3D, Posterior3D

_BIG = 1e6


@dataclass(frozen=True)
class Obs2D:
    """One detected pose-graph instance in one camera (pixel coordinates)."""

    y_px: np.ndarray  # (N, 2) pixel coordinates
    conf: np.ndarray  # (N,) confidence in [0, 1]
    ok: np.ndarray  # (N,) bool visibility mask
    label: str = ""  # optional soft label (e.g. "Left"/"Right" for hands; "" for body/face)


@dataclass
class Track3D:
    """One tracked 3D pose-graph instance backed by its own Fuser3D(n)."""

    slot: int
    fuser: Fuser3D
    post: Posterior3D | None = None
    t_last: float = -1e9
    label: str = ""
    edge_len: np.ndarray | None = None  # (E,) running EMA of finite 3D edge lengths


def _edge_lengths(X: np.ndarray, edges) -> np.ndarray:
    if not edges:
        return np.empty(0, float)
    e = np.asarray(edges, int)
    d = np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1)
    return np.where(np.isfinite(d), d, np.nan)


def pair_cost(
    cam_a: Camera3D,
    cam_b: Camera3D,
    obs_a: Obs2D,
    obs_b: Obs2D,
    edges=(),
    edge_sigma=None,
    ref_edge_len=None,
    label_penalty: float = 2.0,
) -> tuple[float, np.ndarray]:
    """Cross-camera pairing cost (in px-equivalent units) and triangulated (N, 3) points.

    Lower is better; returns (inf, all-NaN) when no shared nodes triangulate in front of both cameras.
    """
    ya, yb = np.asarray(obs_a.y_px, float), np.asarray(obs_b.y_px, float)
    n = len(ya)
    X_full = np.full((n, 3), np.nan)
    both = np.asarray(obs_a.ok, bool) & np.asarray(obs_b.ok, bool) & np.isfinite(ya).all(1) & np.isfinite(yb).all(1)
    if not both.any():
        return float("inf"), X_full
    pa, pb = cam_a.pose, cam_b.pose
    idx = np.flatnonzero(both)
    X = triangulate(pa.P, pb.P, normalise(ya[idx], pa.K), normalise(yb[idx], pb.K))
    za = (X @ pa.R.T + pa.t)[:, 2]
    zb = (X @ pb.R.T + pb.t)[:, 2]
    front = np.isfinite(X).all(1) & (za > 1e-4) & (zb > 1e-4)
    if front.sum() == 0:
        return float("inf"), X_full
    X_full[idx[front]] = X[front]
    # Reprojection error in both cameras over in-front triangulated nodes
    ea = np.linalg.norm(pa.project(X[front]) - ya[idx[front]], axis=1)
    eb = np.linalg.norm(pb.project(X[front]) - yb[idx[front]], axis=1)
    reproj = float(np.median(0.5 * (ea + eb)))
    # Penalise if many shared nodes triangulated behind a camera (classic wrong-pairing signature)
    behind_frac = 1.0 - float(front.sum()) / float(len(idx))
    cost = reproj + 200.0 * behind_frac
    # Edge-length consistency (bone length generalised to arbitrary graph edges)
    if edges:
        L = _edge_lengths(X_full, edges)
        fin = np.isfinite(L) & (L > 1e-9)
        if fin.any():
            sig = np.full(len(edges), 0.25) if edge_sigma is None else np.asarray(edge_sigma, float)
            active = fin & np.isfinite(sig) & (sig > 0)
            if ref_edge_len is not None:
                ref = np.asarray(ref_edge_len, float)
                m = active & np.isfinite(ref) & (ref > 1e-9)
                if m.any():
                    cost += float(np.mean(np.abs(L[m] - ref[m]) / (ref[m] * sig[m]))) * 10.0
            elif active.sum() >= 3:
                # Without prior lengths, penalise extreme scale blow-ups (epipole degeneracy from wrong pairings)
                med = float(np.median(L[active]))
                if med > 1e-9:
                    ratio = L[active] / med
                    cost += float(np.mean(np.maximum(ratio - 6.0, 0.0))) * 10.0
    if obs_a.label and obs_b.label and obs_a.label != obs_b.label:
        cost += label_penalty
    return cost, X_full


def _track_reproj_cost(cam: Camera3D, tr: Track3D, obs: Obs2D, t: float, label_penalty: float = 2.0) -> float:
    """Median pixel distance between `obs` and track `tr`'s constant-velocity predicted 3D pose in `cam`."""
    if tr.post is None:
        return float("inf")
    dt = max(t - tr.t_last, 0.0)
    vel = np.where(np.isfinite(tr.post.vel), tr.post.vel, 0.0)
    X_pred = tr.post.mean + vel * min(dt, 0.25)
    uv = cam.pose.project(X_pred)
    y = np.asarray(obs.y_px, float)
    m = np.asarray(obs.ok, bool) & np.isfinite(y).all(1) & np.isfinite(uv).all(1)
    if not m.any():
        return float("inf")
    err = float(np.median(np.linalg.norm(uv[m] - y[m], axis=1)))
    if tr.label and obs.label and tr.label != obs.label:
        err += label_penalty
    return err


class MultiFuser3D:
    """Calibrated multi-instance 3D fuser for any pose graph `Skeleton(n, edges)`."""

    def __init__(
        self,
        n_nodes: int,
        cams: dict[str, Camera3D],
        edges=(),
        edge_sigma=None,
        capacity: int = 2,
        max_reproj_px: float = 45.0,
        timeout: float = 0.5,
        label_penalty: float = 2.0,
        fuser_kwargs: dict | None = None,
    ):
        self.n = int(n_nodes)
        self.cams = dict(cams)
        self.edges = tuple((int(a), int(b)) for a, b in edges)
        self.edge_sigma = None if edge_sigma is None else np.asarray(edge_sigma, float)
        self.capacity = int(capacity)
        self.max_reproj_px = float(max_reproj_px)
        self.timeout = float(timeout)
        self.label_penalty = float(label_penalty)
        self.fuser_kwargs = dict(fuser_kwargs or {})
        self.tracks: dict[int, Track3D] = {}

    def reset(self) -> None:
        self.tracks.clear()

    def _free_slot(self) -> int | None:
        for s in range(self.capacity):
            if s not in self.tracks:
                return s
        return None

    def _spawn(self, t: float) -> Track3D | None:
        slot = self._free_slot()
        if slot is None:
            return None
        tr = Track3D(slot=slot, fuser=Fuser3D(self.n, self.cams, **self.fuser_kwargs), t_last=t)
        self.tracks[slot] = tr
        return tr

    def update(self, t: float, dets: dict[str, list[Obs2D]]) -> dict[int, Posterior3D]:
        """Associate per-camera detections `dets` ({cam: [Obs2D, ...]}) and update all active tracks.

        Returns `{slot: Posterior3D}` for every track updated on this frame.
        """
        # Expire stale tracks
        for s in [k for k, tr in self.tracks.items() if t - tr.t_last > self.timeout]:
            del self.tracks[s]

        cam_names = [c for c in self.cams if c in dets]
        unmatched: dict[str, list[int]] = {c: list(range(len(dets[c]))) for c in cam_names}
        assigned: dict[int, dict[str, Obs2D]] = {}  # slot -> {cam: Obs2D}

        # Step 1: match detections in each camera to existing active tracks via projected 3D pose
        active_slots = sorted(self.tracks)
        if active_slots:
            for c in cam_names:
                obs_list = dets[c]
                if not obs_list:
                    continue
                cost = np.full((len(obs_list), len(active_slots)), _BIG)
                for i, obs in enumerate(obs_list):
                    for j, s in enumerate(active_slots):
                        d = _track_reproj_cost(self.cams[c], self.tracks[s], obs, t, self.label_penalty)
                        if d <= self.max_reproj_px:
                            cost[i, j] = d
                matched_i = set()
                for i, j in zip(*linear_sum_assignment(cost)):
                    if cost[i, j] < _BIG:
                        s = active_slots[j]
                        assigned.setdefault(s, {})[c] = obs_list[i]
                        matched_i.add(i)
                unmatched[c] = [i for i in unmatched[c] if i not in matched_i]

            # Cross-camera sanity check: if >=2 tracks received observations from the same pair of cameras,
            # verify no track-swap gives a substantially better epipolar + edge-length fit.
            if len(cam_names) >= 2:
                self._verify_pairings(cam_names[0], cam_names[1], assigned)

        # Step 2: form new tracks from unmatched detections via cross-camera Hungarian assignment on pair_cost
        clusters: list[tuple[dict[str, Obs2D], np.ndarray | None]] = []
        if len(cam_names) >= 2:
            c0, c1 = cam_names[0], cam_names[1]
            u0, u1 = unmatched[c0], unmatched[c1]
            if u0 and u1:
                cost = np.full((len(u0), len(u1)), _BIG)
                tri: dict[tuple[int, int], np.ndarray] = {}
                for i, idx0 in enumerate(u0):
                    for j, idx1 in enumerate(u1):
                        d, X = pair_cost(
                            self.cams[c0], self.cams[c1], dets[c0][idx0], dets[c1][idx1],
                            self.edges, self.edge_sigma, label_penalty=self.label_penalty,
                        )
                        if d <= self.max_reproj_px:
                            cost[i, j] = d
                            tri[(i, j)] = X
                used0, used1 = set(), set()
                for i, j in zip(*linear_sum_assignment(cost)):
                    if cost[i, j] < _BIG:
                        clusters.append(({c0: dets[c0][u0[i]], c1: dets[c1][u1[j]]}, tri[(i, j)]))
                        used0.add(u0[i])
                        used1.add(u1[j])
                unmatched[c0] = [x for x in u0 if x not in used0]
                unmatched[c1] = [x for x in u1 if x not in used1]

            # Attach unmatched detections from additional cameras (3+) to confirmed clusters by projection
            for c in cam_names[2:]:
                if not clusters or not unmatched[c]:
                    continue
                rem = []
                for idx in unmatched[c]:
                    obs = dets[c][idx]
                    best_k, best_d = None, self.max_reproj_px
                    for k, (cl, X) in enumerate(clusters):
                        if c in cl or X is None:
                            continue
                        uv = self.cams[c].pose.project(X)
                        m = np.asarray(obs.ok, bool) & np.isfinite(obs.y_px).all(1) & np.isfinite(uv).all(1)
                        if m.any():
                            d = float(np.median(np.linalg.norm(uv[m] - obs.y_px[m], axis=1)))
                            if d < best_d:
                                best_k, best_d = k, d
                    if best_k is not None:
                        clusters[best_k][0][c] = obs
                    else:
                        rem.append(idx)
                unmatched[c] = rem

        # Remaining single-camera unmatched detections become monocular tracks if slots remain
        for c in cam_names:
            for idx in unmatched[c]:
                clusters.append(({c: dets[c][idx]}, None))

        for cl, _ in clusters:
            tr = self._spawn(t)
            if tr is None:
                break
            assigned[tr.slot] = cl

        # Step 3: update each track's Fuser3D and running edge lengths
        out: dict[int, Posterior3D] = {}
        for s, obs_by_cam in sorted(assigned.items()):
            tr = self.tracks[s]
            post = tr.fuser.update(t, {c: (o.y_px, o.conf, o.ok) for c, o in obs_by_cam.items()})
            tr.post = post
            tr.t_last = t
            labels = {o.label for o in obs_by_cam.values() if o.label}
            if len(labels) == 1:
                tr.label = next(iter(labels))
            if self.edges and len(obs_by_cam) >= 2:
                L = _edge_lengths(post.mean, self.edges)
                if tr.edge_len is None:
                    tr.edge_len = L
                else:
                    fin = np.isfinite(L)
                    tr.edge_len = np.where(
                        fin,
                        np.where(np.isfinite(tr.edge_len), 0.8 * tr.edge_len + 0.2 * L, L),
                        tr.edge_len,
                    )
            out[s] = post
        return out

    def _verify_pairings(self, c0: str, c1: str, assigned: dict[int, dict[str, Obs2D]]) -> None:
        """If two active tracks both received observations in (c0, c1), reject a swap if cross-camera epipolar + edge cost disagrees."""
        both_slots = [s for s, m in assigned.items() if c0 in m and c1 in m]
        if len(both_slots) < 2:
            return
        k = len(both_slots)
        cost = np.full((k, k), _BIG)
        for i, si in enumerate(both_slots):
            for j, sj in enumerate(both_slots):
                d, _ = pair_cost(
                    self.cams[c0], self.cams[c1], assigned[si][c0], assigned[sj][c1],
                    self.edges, self.edge_sigma, ref_edge_len=self.tracks[si].edge_len,
                    label_penalty=self.label_penalty,
                )
                cost[i, j] = d
        cur_cost = sum(cost[i, i] for i in range(k))
        ri, cj = linear_sum_assignment(cost)
        opt_cost = sum(cost[i, j] for i, j in zip(ri, cj))
        if opt_cost + 5.0 < cur_cost:  # only swap when geometry clearly favours it
            old_c1 = {s: assigned[s][c1] for s in both_slots}
            for i, j in zip(ri, cj):
                assigned[both_slots[i]][c1] = old_c1[both_slots[j]]
