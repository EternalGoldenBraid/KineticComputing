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

from collections import deque
from dataclasses import dataclass, field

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

    def set_pose(self, cam: str, pose) -> None:
        """Update one camera's pose across the multi-fuser and all active 3D tracks (preserving sd/bias)."""
        prev = self.cams.get(cam)
        new_cam = Camera3D(pose, sd=prev.sd, bias=prev.bias) if prev is not None else Camera3D(pose)
        self.cams[cam] = new_cam
        for tr in self.tracks.values():
            tr.fuser.cams[cam] = new_cam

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


@dataclass
class Track2D:
    """One persistent 2D pose-graph track in a single camera (normalised [0, 1] coordinates)."""

    tid: int
    pts: np.ndarray  # (N, 2) last observed normalised coordinates
    ok: np.ndarray  # (N,) bool
    vel: np.ndarray  # (N, 2) EMA 2D velocity (units/s)
    t_last: float
    speed: float = 0.0  # centroid + global 2D translation speed (units/s)
    pose_rate: float = 0.0  # internal articulation rate relative to centroid (units/s)
    energy: float = 0.0  # speed + pose_rate


class Tracker2D:
    """Per-camera 2D tracker that keeps persistent track IDs across frames independent of detector order or labels."""

    def __init__(self, max_jump: float = 0.25, timeout: float = 0.5, vel_alpha: float = 0.4):
        self.max_jump = float(max_jump)
        self.timeout = float(timeout)
        self.vel_alpha = float(vel_alpha)
        self.tracks: dict[int, Track2D] = {}
        self._next_tid = 0

    def reset(self) -> None:
        self.tracks.clear()
        self._next_tid = 0

    def update(self, t: float, dets: list[tuple[np.ndarray, np.ndarray, object]]) -> list[tuple[int, object, float, float, float]]:
        """Match `dets` = `[(pts_norm (N,2), ok (N,), payload), ...]` to persistent 2D tracks.

        Returns `[(tid, payload, energy, speed, pose_rate), ...]`.
        """
        t = float(t)
        for tid in [k for k, tr in self.tracks.items() if t - tr.t_last > self.timeout]:
            del self.tracks[tid]

        tids = sorted(self.tracks)
        matched_det: dict[int, int] = {}  # det_idx -> tid
        if tids and dets:
            cost = np.full((len(dets), len(tids)), _BIG)
            for i, (pts, ok, _) in enumerate(dets):
                pts = np.asarray(pts, float)
                ok = np.asarray(ok, bool)
                for j, tid in enumerate(tids):
                    tr = self.tracks[tid]
                    dt = min(max(t - tr.t_last, 0.0), 0.15)
                    pred = tr.pts + tr.vel * dt
                    both = ok & tr.ok & np.isfinite(pts).all(1) & np.isfinite(pred).all(1)
                    if not both.any():
                        continue
                    d = float(np.median(np.linalg.norm(pts[both] - pred[both], axis=1)))
                    if d <= self.max_jump:
                        cost[i, j] = d
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < _BIG:
                    matched_det[i] = tids[j]

        out: list[tuple[int, object, float, float, float]] = []
        for i, (pts, ok, payload) in enumerate(dets):
            pts = np.asarray(pts, float)
            ok = np.asarray(ok, bool)
            if i in matched_det:
                tid = matched_det[i]
                tr = self.tracks[tid]
                dt = max(t - tr.t_last, 1e-3)
                both = ok & tr.ok & np.isfinite(pts).all(1) & np.isfinite(tr.pts).all(1)
                if both.any():
                    dp = pts[both] - tr.pts[both]
                    c_new = np.mean(pts[both], axis=0)
                    c_old = np.mean(tr.pts[both], axis=0)
                    speed = float(np.linalg.norm(c_new - c_old) / dt)
                    rel_new = pts[both] - c_new
                    rel_old = tr.pts[both] - c_old
                    pose_rate = float(np.mean(np.linalg.norm(rel_new - rel_old, axis=1)) / dt)
                    inst_vel = np.zeros_like(tr.vel)
                    inst_vel[both] = dp / dt
                    tr.vel = (1.0 - self.vel_alpha) * tr.vel + self.vel_alpha * inst_vel
                else:
                    speed, pose_rate = 0.0, 0.0
                tr.pts = np.where(ok[:, None] & np.isfinite(pts), pts, tr.pts)
                tr.ok = ok.copy()
                tr.t_last = t
                tr.speed = speed
                tr.pose_rate = pose_rate
                tr.energy = speed + pose_rate
                out.append((tid, payload, tr.energy, tr.speed, tr.pose_rate))
            else:
                tid = self._next_tid
                self._next_tid += 1
                self.tracks[tid] = Track2D(
                    tid=tid,
                    pts=pts.copy(),
                    ok=ok.copy(),
                    vel=np.zeros_like(pts, float),
                    t_last=t,
                )
                out.append((tid, payload, 0.0, 0.0, 0.0))
        return out


def _best_two_assignments(score: np.ndarray) -> tuple[dict[int, int], float, float]:
    """Maximise total `score[i, j]` over 1-to-1 assignments; return `(best_map, best_score, second_best_score)`."""
    m, n = score.shape
    k = min(m, n)
    if k == 0:
        return {}, 0.0, 0.0
    cost = -np.asarray(score, float)
    ri, cj = linear_sum_assignment(cost)
    best_map = {int(i): int(j) for i, j in zip(ri, cj)}
    best_score = float(sum(score[i, j] for i, j in best_map.items()))
    if k == 1 and max(m, n) == 1:
        return best_map, best_score, -float("inf")
    # Second-best distinct assignment via single-edge exclusion (exact for small M, N)
    second = -float("inf")
    for i_ex, j_ex in best_map.items():
        c2 = cost.copy()
        c2[i_ex, j_ex] = _BIG
        r2, c2_j = linear_sum_assignment(c2)
        if any(c2[a, b] >= _BIG * 0.5 for a, b in zip(r2, c2_j)):
            continue
        s2 = float(sum(score[a, b] for a, b in zip(r2, c2_j)))
        if s2 > second:
            second = s2
    return best_map, best_score, second


@dataclass
class PairingStep:
    """Result of feeding one multi-camera frame into `TrackPairer`."""

    status: str  # "single" | "undecided" | "decided" | "revised"
    source: str  # "single" | "temporal" | "geometry" | "temporal+geometry" | "none"
    margin: float
    frames: list[tuple[float, dict[str, object]]] = field(default_factory=list)  # (t, {cam: payload}) ready for BA
    revised: bool = False  # True when a previously decided pairing flipped and `frames` are re-assigned history


class TrackPairer:
    """Persistent cross-camera track-pairing hypothesis over time (pose-graph agnostic).

    Uses per-camera `Tracker2D` IDs (never detector order or handedness labels).
    - Before calibration: accumulates temporal motion-energy/pose-rate coincidence and Pearson correlation.
    - Once rough calibration exists (`cams` supplied): adds `pair_cost` (epipolar/reprojection + edge length).
    - Buffers undecided frames out of BA; decides only when best-vs-second-best margin >= `decide_margin`.
    - Supports loop-closure revision over time: if later evidence flips the decided pairing by >= `revise_margin`,
      re-assigns buffered historical frames under the new pairing and reports `revised=True`.
    """

    def __init__(
        self,
        ref: str,
        edges=(),
        edge_sigma=None,
        window: int = 50,
        motion_thresh: float = 0.08,
        min_active_frames: int = 5,
        decide_margin: float = 2.0,
        revise_margin: float = 2.5,
        max_buffer: int = 120,
        max_jump: float = 0.25,
        timeout: float = 0.5,
    ):
        self.ref = ref
        self.edges = tuple((int(a), int(b)) for a, b in edges)
        self.edge_sigma = None if edge_sigma is None else np.asarray(edge_sigma, float)
        self.window = int(window)
        self.motion_thresh = float(motion_thresh)
        self.min_active_frames = int(min_active_frames)
        self.decide_margin = float(decide_margin)
        self.revise_margin = float(revise_margin)
        self.max_buffer = int(max_buffer)
        self.max_jump = float(max_jump)
        self.timeout = float(timeout)

        self.trackers: dict[str, Tracker2D] = {}
        # Per non-ref camera `cam`:
        # - pair_hist[cam][(tid_ref, tid_cam)] = deque of (e_ref, e_cam, geo_or_nan)
        # - decided[cam] = dict[tid_ref -> tid_cam] | None
        # - buf[cam] = deque of (t, {tid_ref: payload}, {tid_cam: payload})
        # - flushed[cam] = set of frame seqs already emitted for the current hypothesis
        self.pair_hist: dict[str, dict[tuple[int, int], deque]] = {}
        self.decided: dict[str, dict[int, int] | None] = {}
        self.buf: dict[str, deque] = {}
        self._flushed: dict[str, set[int]] = {}
        self._seq = 0

    def reset(self) -> None:
        self.trackers.clear()
        self.pair_hist.clear()
        self.decided.clear()
        self.buf.clear()
        self._flushed.clear()
        self._seq = 0

    def _tracker(self, cam: str) -> Tracker2D:
        if cam not in self.trackers:
            self.trackers[cam] = Tracker2D(max_jump=self.max_jump, timeout=self.timeout)
        return self.trackers[cam]

    def _pair_score(self, samples: deque) -> tuple[float, bool, bool]:
        """Return `(score, has_temporal, has_geo)` for one `(tid_ref, tid_cam)` candidate pair."""
        if not samples:
            return 0.0, False, False
        ea = np.array([s[0] for s in samples], float)
        eb = np.array([s[1] for s in samples], float)
        geo = np.array([s[2] for s in samples], float)

        t_score, has_t = 0.0, False
        active = np.maximum(ea, eb) > self.motion_thresh
        n_act = int(active.sum())
        if n_act >= self.min_active_frames:
            has_t = True
            aa = np.minimum(ea[active] / self.motion_thresh, 1.0)
            ab = np.minimum(eb[active] / self.motion_thresh, 1.0)
            # +1 when both active, -1 when one active and one still
            act_term = float(np.mean(1.0 - 2.0 * np.abs(aa - ab)))
            corr_term = 0.0
            sa, sb = float(np.std(ea)), float(np.std(eb))
            if sa > 0.1 * self.motion_thresh and sb > 0.1 * self.motion_thresh:
                corr_term = float(np.clip(np.corrcoef(ea, eb)[0, 1], -1.0, 1.0))
            weight = min(n_act, 30) / 10.0
            t_score = (act_term + corr_term) * weight

        g_score, has_g = 0.0, False
        g_fin = geo[np.isfinite(geo)]
        if len(g_fin) >= 1:
            has_g = True
            # Lower pair_cost is better: 2 px -> -0.2, 50 px -> -5.0; scaled gently by sample count
            g_score = float(-np.median(np.minimum(g_fin, 100.0)) / 10.0) * min(len(g_fin), 5) / 2.0

        return t_score + g_score, has_t, has_g

    def update(
        self,
        t: float,
        dets: dict[str, list[tuple[np.ndarray, np.ndarray, object]]],
        cams: dict[str, Camera3D] | None = None,
        sizes: dict[str, tuple[float, float]] | None = None,
    ) -> PairingStep:
        """Process one time-paired multi-camera frame.

        `dets`: `{cam: [(pts_norm (N, 2), ok (N,), payload), ...]}`
        `cams`: optional `{cam: Camera3D}` when rough calibration is available (adds geometric evidence).
        `sizes`: optional `{cam: (w, h)}` pixel sizes used when converting `pts_norm` to pixels for `pair_cost`.
        """
        t = float(t)
        self._seq += 1
        seq = self._seq
        tracked: dict[str, list[tuple[int, object, float, float, float]]] = {}
        raw_pts: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
        for cam, items in dets.items():
            res = self._tracker(cam).update(t, items)
            tracked[cam] = res
            raw_pts[cam] = {tid: (np.asarray(items[idx][0], float), np.asarray(items[idx][1], bool)) for idx, (tid, *_) in enumerate(res)}

        ref_list = tracked.get(self.ref, [])
        others = [c for c in tracked if c != self.ref and tracked[c]]
        if not ref_list or not others:
            return PairingStep("undecided", "none", 0.0)

        # Single-instance fast path: every present camera sees <= 1 instance
        if len(ref_list) == 1 and all(len(tracked[c]) == 1 for c in others):
            frame = {self.ref: ref_list[0][1]}
            for c in others:
                frame[c] = tracked[c][0][1]
            return PairingStep("single", "single", float("inf"), frames=[(t, frame)])

        # Multi-instance path: accumulate temporal + optional geometric evidence per (ref, cam)
        ref_tids = [x[0] for x in ref_list]
        ref_energy = {x[0]: x[2] for x in ref_list}
        ref_payload = {x[0]: x[1] for x in ref_list}

        out_frames: list[tuple[float, dict[str, object]]] = []
        any_revised = False
        all_decided = True
        min_margin = float("inf")
        used_t, used_g = False, False

        for cam in others:
            cam_list = tracked[cam]
            cam_tids = [x[0] for x in cam_list]
            cam_energy = {x[0]: x[2] for x in cam_list}
            cam_payload = {x[0]: x[1] for x in cam_list}

            hist = self.pair_hist.setdefault(cam, {})
            buf = self.buf.setdefault(cam, deque(maxlen=self.max_buffer))
            flushed = self._flushed.setdefault(cam, set())
            buf.append((seq, t, dict(ref_payload), dict(cam_payload)))

            has_geo_cams = bool(cams and self.ref in cams and cam in cams)
            sz_r = np.asarray(sizes[self.ref], float) if (sizes and self.ref in sizes) else np.array([640.0, 480.0])
            sz_c = np.asarray(sizes[cam], float) if (sizes and cam in sizes) else np.array([640.0, 480.0])

            for tr in ref_tids:
                for tc in cam_tids:
                    g_val = np.nan
                    if has_geo_cams:
                        pr, okr = raw_pts[self.ref][tr]
                        pc, okc = raw_pts[cam][tc]
                        oa = Obs2D(pr * sz_r, np.ones(len(pr)), okr)
                        ob = Obs2D(pc * sz_c, np.ones(len(pc)), okc)
                        g_val, _ = pair_cost(cams[self.ref], cams[cam], oa, ob, self.edges, self.edge_sigma)
                    dq = hist.setdefault((tr, tc), deque(maxlen=self.window))
                    dq.append((ref_energy[tr], cam_energy[tc], g_val))

            score = np.zeros((len(ref_tids), len(cam_tids)), float)
            for i, tr in enumerate(ref_tids):
                for j, tc in enumerate(cam_tids):
                    s, ht, hg = self._pair_score(hist.get((tr, tc), ()))
                    score[i, j] = s
                    used_t = used_t or ht
                    used_g = used_g or hg

            best_idx, best_s, second_s = _best_two_assignments(score)
            margin = best_s - second_s
            min_margin = min(min_margin, margin)
            best_map = {ref_tids[i]: cam_tids[j] for i, j in best_idx.items()}

            cur = self.decided.get(cam)
            if cur is None:
                if margin >= self.decide_margin and best_map:
                    self.decided[cam] = best_map
                    # Flush buffered frames under the newly decided pairing
                    for b_seq, b_t, b_ref, b_cam in buf:
                        if b_seq in flushed:
                            continue
                        for tr, tc in best_map.items():
                            if tr in b_ref and tc in b_cam:
                                out_frames.append((b_t, {self.ref: b_ref[tr], cam: b_cam[tc]}))
                        flushed.add(b_seq)
                else:
                    all_decided = False
            else:
                # Check if the current pairing covers active tracks or if evidence flipped strongly
                cur_on_active = {tr: cur[tr] for tr in ref_tids if tr in cur and cur[tr] in cam_tids}
                if cur_on_active != best_map and margin >= self.revise_margin and best_map:
                    # Loop-closure revision: flip hypothesis and re-assign buffered frames
                    self.decided[cam] = best_map
                    any_revised = True
                    flushed.clear()
                    for b_seq, b_t, b_ref, b_cam in buf:
                        for tr, tc in best_map.items():
                            if tr in b_ref and tc in b_cam:
                                out_frames.append((b_t, {self.ref: b_ref[tr], cam: b_cam[tc]}))
                        flushed.add(b_seq)
                else:
                    # Keep using decided pairing for this frame (only for currently active mapped tracks)
                    active_map = cur_on_active or best_map if margin >= self.decide_margin else cur_on_active
                    if active_map:
                        for tr, tc in active_map.items():
                            if tr in ref_payload and tc in cam_payload:
                                out_frames.append((t, {self.ref: ref_payload[tr], cam: cam_payload[tc]}))
                        flushed.add(seq)
                    else:
                        all_decided = False

        src = "temporal+geometry" if (used_t and used_g) else ("geometry" if used_g else ("temporal" if used_t else "none"))
        if any_revised:
            return PairingStep("revised", src, min_margin, frames=out_frames, revised=True)
        if all_decided and out_frames:
            return PairingStep("decided", src, min_margin, frames=out_frames)
        return PairingStep("undecided", src, 0.0 if not np.isfinite(min_margin) else min_margin)


@dataclass
class UnifiedStep:
    """Result of one tick through `UnifiedStream` across all active pose-graph skeletons."""

    steps: dict[str, PairingStep] = field(default_factory=dict)  # skeleton name -> PairingStep
    tracks: dict[str, dict[int, Posterior3D]] = field(default_factory=dict)  # skeleton name -> {slot: Posterior3D}
    poses_pushed: bool = False
    pose_gate_reason: str = ""


class UnifiedStream:
    """Unified cross-camera association, calibration feed, gated pose push, and 3D fusion across arbitrary pose graphs.

    Combines one `TrackPairer` and one `MultiFuser3D` per registered `Skeleton` (`hand21`, `mp_pose33`, `face10`, ...).
    Talks to Cairn's `OnlineCalibrator` contract (`register_skeleton`, `update_track`, `revise_track`, `poses_for_push`)
    with graceful fallback to the legacy single-skeleton `update()`/`state()`/`reset()` API until all pieces land.
    """

    def __init__(self, ref: str, cal=None, sizes: dict[str, tuple[float, float]] | None = None):
        self.ref = ref
        self.cal = cal
        self.sizes: dict[str, tuple[float, float]] = dict(sizes or {})
        self.skeletons: dict[str, object] = {}  # name -> Skeleton
        self.edge_sigmas: dict[str, tuple[float, ...] | None] = {}
        self.pairers: dict[str, TrackPairer] = {}
        self.fusers: dict[str, MultiFuser3D] = {}
        self.poses: dict[str, object] = {}  # cam_tag -> CameraPose (accepted by gate)
        self.pose_gate_reason: str = ""

    def register(self, skeleton, edge_sigma=None) -> None:
        """Register a `Skeleton` (e.g. HAND21, MP_POSE33, FACE10) for association, calibration, and 3D fusion."""
        name = skeleton.name
        if name in self.skeletons:
            return
        self.skeletons[name] = skeleton
        self.edge_sigmas[name] = edge_sigma
        self.pairers[name] = TrackPairer(ref=self.ref, edges=skeleton.edges, edge_sigma=edge_sigma)
        if self.poses:
            self._ensure_fuser(name)
        if self.cal is not None and hasattr(self.cal, "register_skeleton"):
            self.cal.register_skeleton(name, skeleton.edges, sigma=edge_sigma)

    def _ensure_fuser(self, name: str) -> MultiFuser3D | None:
        if len(self.poses) < 2:
            return None
        if name not in self.fusers:
            sk = self.skeletons[name]
            cams = {tag: Camera3D(pose) for tag, pose in self.poses.items()}
            self.fusers[name] = MultiFuser3D(sk.n, cams, edges=sk.edges, edge_sigma=self.edge_sigmas.get(name))
        return self.fusers[name]

    def _sync_poses(self) -> bool:
        """Poll the calibrator's gated pose push and apply accepted poses to all active `MultiFuser3D` instances."""
        if self.cal is None:
            return False
        accepted = None
        if hasattr(self.cal, "poses_for_push"):
            accepted = self.cal.poses_for_push()
            self.pose_gate_reason = str(getattr(self.cal, "pose_push_reason", "") or "")
        elif hasattr(self.cal, "state"):
            st = self.cal.state()
            cand = {}
            for tag, s in st.items():
                v = s.get("verdict") if isinstance(s, dict) else getattr(s, "verdict", None)
                p = s.get("pose") if isinstance(s, dict) else getattr(s, "pose", None)
                if p is not None and v in ("reference", "agree"):
                    cand[tag] = p
            if len(cand) >= 2:
                accepted = cand
                self.pose_gate_reason = "agree"
        if not accepted:
            return False
        changed = False
        for tag, pose in accepted.items():
            prev = self.poses.get(tag)
            if prev is None or not (np.allclose(prev.R, pose.R) and np.allclose(prev.t, pose.t)):
                changed = True
            self.poses[tag] = pose
            if tag not in self.sizes and getattr(pose, "K", None) is not None:
                self.sizes[tag] = (float(2 * pose.K[0, 2]), float(2 * pose.K[1, 2]))
        for name in self.skeletons:
            mf = self._ensure_fuser(name)
            if mf is not None:
                for tag, pose in accepted.items():
                    if tag in mf.cams:
                        mf.set_pose(tag, pose)
                    else:
                        mf.cams[tag] = Camera3D(pose)
                        for tr in mf.tracks.values():
                            tr.fuser.cams[tag] = Camera3D(pose)
        return changed

    def update(
        self,
        t: float,
        dets_by_skel: dict[str, dict[str, list[tuple[np.ndarray, np.ndarray, object]]]],
        sizes: dict[str, tuple[float, float]] | None = None,
    ) -> UnifiedStep:
        """Process one time-aligned multi-camera frame across one or more skeletons.

        `dets_by_skel[skel_name][cam_tag]` is a list of `(pts_norm (N, 2), ok (N,), payload)` tuples.
        """
        if sizes:
            self.sizes.update(sizes)
        cams_3d = {tag: Camera3D(pose) for tag, pose in self.poses.items()} if len(self.poses) >= 2 else None
        steps: dict[str, PairingStep] = {}
        tracks: dict[str, list[Track3D]] = {}

        for name, dets in dets_by_skel.items():
            if name not in self.pairers:
                continue
            step = self.pairers[name].update(t, dets, cams=cams_3d, sizes=self.sizes or None)
            steps[name] = step
            if self.cal is not None:
                if step.revised:
                    if hasattr(self.cal, "purge_track"):
                        for tid in range(4):
                            self.cal.purge_track(f"{name}:{tid}")
                    elif hasattr(self.cal, "revise_track"):
                        self.cal.revise_track(name)
                    elif hasattr(self.cal, "reset"):
                        self.cal.reset()
                # Emit associated frames to the calibrator
                for idx, (ft, frame_obs) in enumerate(step.frames):
                    have = {}
                    for tag, payload in frame_obs.items():
                        if payload is None:
                            continue
                        pts = getattr(payload, "pts", None)
                        ok = getattr(payload, "ok", None)
                        if pts is None and isinstance(payload, tuple) and len(payload) >= 2:
                            pts, ok = payload[0], payload[1]
                        if pts is not None and ok is not None:
                            have[tag] = (np.asarray(pts, float), np.asarray(ok, bool))
                    if not have:
                        continue
                    if hasattr(self.cal, "update_track"):
                        self.cal.update_track(ft, f"{name}:{idx}", name, have)
                    elif name == "hand21" and hasattr(self.cal, "update"):
                        self.cal.update(ft, have)

        pushed = self._sync_poses()

        for name, dets in dets_by_skel.items():
            mf = self._ensure_fuser(name)
            if mf is None:
                continue
            dets_px: dict[str, list[Obs2D]] = {}
            for tag, items in dets.items():
                if tag not in self.poses:
                    continue
                sz = np.asarray(self.sizes.get(tag, (640.0, 480.0)), float)
                obs_list = []
                for pts, ok, payload in items:
                    p = np.asarray(pts, float) * sz
                    o = np.asarray(ok, bool)
                    conf_val = float(getattr(payload, "conf", getattr(payload, "score", 1.0))) if payload is not None else 1.0
                    label = str(getattr(payload, "label", getattr(payload, "handedness", "")) or "") if payload is not None else ""
                    obs_list.append(Obs2D(p, np.full(len(p), conf_val), o, label=label))
                dets_px[tag] = obs_list
            if dets_px:
                tracks[name] = mf.update(t, dets_px)

        return UnifiedStep(steps=steps, tracks=tracks, poses_pushed=pushed, pose_gate_reason=self.pose_gate_reason)


