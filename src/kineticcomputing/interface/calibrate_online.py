"""Online multi-camera calibration against a reference camera (WP7.25, proposal). Numbers only, no frames.

    cal = OnlineCalibrator([K0, K1, K2], ref=0)           # cameras may be added or removed at any time
    cal.update(t, {0: (pts0_px, ok0), 1: (pts1_px, ok1)})  # same node index in every camera; ok may be None
    cal.state()[1] -> {pose, calibrated, verdict, reasons, n_frames, reproj_px, rotation_sd_deg, direction_sd_deg, placeholder}
    layout('sphere', 4) -> placeholder CameraPose list, used until a camera's pose is estimated

The reference camera is the world frame. A bounded window of diverse frames is kept (near-duplicates are dropped, the most redundant
frame is evicted when full). Every `solve_every` accepted frames each non-reference camera is solved against the reference with
`camgeom.calibrate`; the pairwise solutions are put on one scale (the lowest calibrated camera has |t| = 1, or metric if `scale` is
given), and a bundle adjustment over all poses and shared 3D points refines them. Adding a camera solves only that camera; the
others keep their poses. `save`/`load` keep the solution as JSON (poses, intrinsics, verdicts, camera identities; no frames) so a later
session starts from it and keeps refining; `identity_matches` says whether a file fits the cameras now detected and `drift_check`
whether a loaded pose still explains the live matches. `update` is meant for a worker thread at a few Hz: a solve costs about a second per camera."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .camgeom import CameraPose, calibrate, intrinsics, normalise, sampson


DEFAULT_DIR = Path("data/calibration")  # gitignored with data/
SAME_DEVICE = "same device as the reference (for example RGB and IR of one integrated camera): the baseline is tiny, so the pose is unreliable"


def _num(a):
    return None if a is None else np.asarray(a, float).tolist()


def _nan(x):
    return None if x is None or not np.isfinite(x) else float(x)


def default_path(identities, date: str | None = None, directory=DEFAULT_DIR) -> Path:
    """File name from the sorted camera identities and the date, e.g. data/calibration/calib-<labels>-20261226.json."""
    ids = sorted(f"{d.get('label', 'cam')}-{d.get('width', 0)}x{d.get('height', 0)}" for d in identities)
    slug = re.sub(r"[^A-Za-z0-9]+", "-", "_".join(ids)).strip("-").lower()[:80]
    return Path(directory) / f"calib-{slug}-{date or datetime.now(timezone.utc).strftime('%Y%m%d')}.json"


def identity_matches(saved, devices) -> dict:
    """Which saved cameras correspond to the devices detected now. `saved`: {cam: identity}, a loaded calibrator, or a path;
    `devices`: [{label, width, height, index}]. A saved camera matches a device with the same label and resolution; ties go to the
    nearest index. Returns {saved cam: device position in `devices` or None}; use `all(v is not None ...)` before applying a file."""
    if isinstance(saved, (str, Path)):
        saved = {int(k): v["identity"] for k, v in json.loads(Path(saved).read_text())["cameras"].items()}
    elif isinstance(saved, OnlineCalibrator):
        saved = saved.identities
    free, out = set(range(len(devices))), {}
    for cam, ident in sorted(saved.items()):
        cand = [j for j in free if devices[j].get("label") == ident.get("label")
                and (devices[j].get("width"), devices[j].get("height")) == (ident.get("width"), ident.get("height"))]
        j = min(cand, key=lambda j: abs(devices[j].get("index", j) - ident.get("index", cam))) if cand else None
        out[cam] = j
        free.discard(j)
    return out


def look_at(position, target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0)):
    """World -> camera (R, t) for a camera at `position` looking at `target` (camera x right, y down, z forward)."""
    f = np.asarray(target, float) - np.asarray(position, float)
    f = f / np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, float))
    if np.linalg.norm(r) < 1e-6:
        r = np.cross(f, np.array([1.0, 0, 0]))
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    return R, -R @ np.asarray(position, float)


def layout(kind: str, n: int, radius: float = 1.0, K_list=None) -> list:
    """Placeholder poses for n uncalibrated cameras, facing the origin. 'square': a grid in the plane z = -radius looking along +z;
    'sphere': a Fibonacci spiral, uniform on a sphere of the given radius."""
    if kind == "sphere":
        k = np.arange(n) + 0.5
        phi, theta = np.arccos(1 - 2 * k / max(n, 1)), np.pi * (1 + 5**0.5) * k
        pos = radius * np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)
    elif kind == "square":
        m = int(np.ceil(np.sqrt(max(n, 1))))
        g = (np.arange(m) - (m - 1) / 2) * 2 * radius / max(m, 1)
        pos = np.array([[g[i % m], g[i // m], -radius] for i in range(n)])
    else:
        raise ValueError(f"unknown layout {kind!r}")
    out = []
    for i, p in enumerate(pos):
        R, t = look_at(p, (p[0], p[1], 0.0) if kind == "square" else (0, 0, 0))
        out.append(CameraPose(R, t, None if K_list is None else K_list[i]))
    return out


def _triangulate_n(poses, obs):
    """Linear multi-view triangulation of one point. poses: [CameraPose]; obs: [(x, y) normalised]."""
    A = []
    for pose, (x, y) in zip(poses, obs):
        P = pose.P
        A += [x * P[2] - P[0], y * P[2] - P[1]]
    X = np.linalg.svd(np.array(A))[2][-1]
    return X[:3] / X[3] if abs(X[3]) > 1e-12 else np.full(3, np.nan)


class OnlineCalibrator:
    def __init__(self, K_list, ref: int = 0, window: int = 60, min_frames: int = 8, solve_every: int = 8, refine_every: int = 16,
                 min_div_px: float = 8.0, thresh_px: float = 3.0, boot: int = 8, scale=None, max_points: int = 300, seed: int = 0,
                 refine_focal: bool = False, focal_prior: float = 0.2, focal_weak_rel: float = 0.05, bone_px: float = 20.0,
                 min_verdict_frames: int = 25):
        self.K = {i: np.asarray(K, float) for i, K in enumerate(K_list)}
        self.ref, self.window, self.min_frames = ref, window, min_frames
        self.solve_every, self.refine_every, self.min_div, self.thresh = solve_every, refine_every, min_div_px, thresh_px
        self.boot, self.scale, self.max_points, self.seed = boot, scale, max_points, seed
        self.refine_focal, self.focal_prior, self.focal_weak_rel, self.bone_px = refine_focal, focal_prior, focal_weak_rel, bone_px
        self.min_verdict_frames = min_verdict_frames
        self.known, self._est, self._focal, self._node_px = {}, {}, {}, {}
        self.skeletons, self._bones = {}, {}  # name -> {edges, sigma (relative bone-length sd; inf excludes), known {(a, b): metres}}
        self.active = set(self.K)
        self.frames, self._next_id, self._accepted = [], 0, 0
        self.bg_frames, self._next_bg = [], -1  # static background pseudo-frames (negative ids), never hand frames
        self._info, self._pose = {}, {}
        self._since, self._joint, self._saved, self._live, self._matches = {}, {}, {}, {}, {}
        self.identities, self.K_source, self._unit = {}, {i: "fov-guess" for i in self.K}, 1.0
        self._layout = layout("sphere", len(self.K), K_list=list(self.K.values()))

    layout = staticmethod(layout)

    def set_identity(self, i: int, label: str, width: int, height: int, index: int | None = None) -> None:
        self.identities[i] = {"label": label, "width": int(width), "height": int(height), "index": i if index is None else int(index)}

    def set_intrinsics(self, i: int, K, source: str) -> None:
        self.K[i], self.K_source[i] = np.asarray(K, float), source

    def use_device_intrinsics(self, i: int, directory=None) -> str:
        """K for camera i from a saved checkerboard calibration of this device, else the spec-FOV table, else a 60 deg guess."""
        from .intrinsics import DEFAULT_DIR, guess_intrinsics, load_intrinsics

        ident = self.identities[i]
        got = load_intrinsics(ident, directory or DEFAULT_DIR)
        if got is not None:
            self.set_intrinsics(i, got.K, f"checkerboard ({got.n_views} views, {got.rms_px:.2f} px rms)")
        else:
            K, src = guess_intrinsics(ident["label"], ident["width"], ident["height"])
            self.set_intrinsics(i, K, src)
        return self.K_source[i]

    # known geometry
    def set_known_baseline(self, cam: int, distance: float, direction=None) -> None:
        """A measured distance (m) from the reference camera centre to this camera, optionally the unit direction of the camera centre in the reference frame (centre = -R^T t, not the translation t).

        The distance fixes the metric scale (unless known bone lengths do) and `ground_truth_check` reports the estimate's error."""
        d = None if direction is None else np.asarray(direction, float) / np.linalg.norm(direction)
        self.known[cam] = {"distance": float(distance), "direction": d, "pose": None}
        self._apply_known()  # rescale existing poses now, not at the next solve

    def set_known_pose(self, cam: int, pose: CameraPose) -> None:
        """A fully known pose (reference frame, x_cam = R X + t, metres). It replaces the estimate in `state()`; the estimate is kept
        for `ground_truth_check`."""
        self.known[cam] = {"distance": float(np.linalg.norm(pose.t)), "direction": pose.centre / np.linalg.norm(pose.centre), "pose": pose}
        self._apply_known()

    DEFAULT = "default"

    def register_skeleton(self, name: str, edges, sigma=None, known=None) -> None:
        """A pose graph (hand, body, face, ...) whose bones have constant length shared by every frame and track of that skeleton in
        the bundle adjustment. Node ids are local to the skeleton. sigma: relative bone-length sd per edge (scalar, sequence or None
        for 0.05); inf or a negative value excludes a deformable edge (jaw, brow, spine). known: {(a, b): metres} fixes the scale
        independently of any baseline."""
        edges = [tuple(map(int, e)) for e in edges]
        sg = np.full(len(edges), 0.05) if sigma is None else np.broadcast_to(np.asarray(sigma, float), (len(edges),)).copy()
        self.skeletons[name] = {"edges": edges, "sigma": sg, "known": {tuple(map(int, k)): float(v) for k, v in (known or {}).items()}}

    def set_bones(self, edges, known=None) -> None:
        """Bones of the default skeleton (see `register_skeleton`); known: {(a, b): metres} fixes the scale (a hand span)."""
        self.register_skeleton(self.DEFAULT, edges, None, known)

    @property
    def bones(self) -> list:
        return list(self.skeletons.get(self.DEFAULT, {}).get("edges", []))

    @property
    def bone_known(self) -> dict:
        return dict(self.skeletons.get(self.DEFAULT, {}).get("known", {}))

    def _bone_list(self) -> list:
        """Flat [(skeleton, a, b, sigma, known metres | None)] of every bone that takes part in the fit."""
        return [(n, a, b, float(sg), sk["known"].get((a, b))) for n, sk in self.skeletons.items()
                for (a, b), sg in zip(sk["edges"], sk["sigma"]) if np.isfinite(sg) and sg > 0]

    @staticmethod
    def _bkey(skel, a, b):
        return (a, b) if skel == OnlineCalibrator.DEFAULT else (skel, a, b)

    def purge_track(self, track_id) -> int:
        """Drop the frames of a track whose association was revised; returns how many were removed."""
        n = len(self.frames)
        self.frames = [f for f in self.frames if f.get("track") != track_id]
        return n - len(self.frames)

    def _apply_known(self):
        scale_cam = None if any(b[4] for b in self._bone_list()) else next((i for i in sorted(self.known) if i in self._pose), None)
        if scale_cam is not None:
            s = self.known[scale_cam]["distance"] / max(np.linalg.norm(self._pose[scale_cam].t), 1e-12)
            for i, p in list(self._pose.items()):
                self._pose[i] = CameraPose(p.R, p.t * s, p.K)
            self._unit *= s
        self._scale_cam = scale_cam
        for i, k in self.known.items():
            if i in self._pose and self._pose[i] is not k["pose"]:  # keep the estimate apart from an already applied entry
                self._est[i] = self._pose[i]
                if k["pose"] is not None:
                    self._pose[i] = k["pose"]

    def ground_truth_check(self) -> dict:
        """Estimate versus entered geometry per camera: {direction_err_deg, rotation_err_deg, baseline_err (relative, m/m), scale_from}.

        Direction and rotation are scale-free, so they are always independent evidence. The baseline length is only a check when the
        scale comes from somewhere else (known bones, or another camera's entry); otherwise it is fixed to the entry and err is None."""
        out = {}
        for i, k in self.known.items():
            est = self._est.get(i, self._pose.get(i))
            if est is None:
                continue
            t = est.centre / max(np.linalg.norm(est.centre), 1e-12)  # direction convention: the camera centre in the reference frame
            row = {"direction_err_deg": None, "rotation_err_deg": None, "baseline_err": None,
                   "scale_from": "bones" if any(b[4] for b in self._bone_list()) else f"camera {self._scale_cam}" if getattr(self, "_scale_cam", None) is not None else None}
            if k["direction"] is not None:
                row["direction_err_deg"] = float(np.degrees(np.arccos(np.clip(t @ k["direction"], -1, 1))))
            if k["pose"] is not None:
                row["rotation_err_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(est.R @ k["pose"].R.T) - 1) / 2, -1, 1))))
            if row["scale_from"] is not None and row["scale_from"] != f"camera {i}":
                row["baseline_err"] = float((np.linalg.norm(est.t) - k["distance"]) / k["distance"])
            out[i] = row
        return out

    # skeleton consistency
    def _skel_frames(self, skeleton):
        return [f for f in self.frames if f.get("skel", self.DEFAULT) == skeleton]

    def points3d(self, cams=None, skeleton: str = DEFAULT) -> np.ndarray:
        """(T, N, 3) multi-view triangulation of every retained frame with the current poses; NaN where fewer than two cameras saw a node."""
        cams = [i for i in (cams or sorted(self._pose | {self.ref: None})) if i in self.active and (i == self.ref or i in self._pose)]
        poses = {i: (CameraPose(np.eye(3), np.zeros(3), self.K[i]) if i == self.ref else self._pose[i]) for i in cams}
        frames = self._skel_frames(skeleton)
        n = max((len(f["obs"][i][0]) for f in frames for i in f["obs"]), default=0)
        out = np.full((len(frames), n, 3), np.nan)
        for t, f in enumerate(frames):
            for k in range(n):
                cs = [i for i in cams if i in f["obs"] and f["obs"][i][1][k]]
                if len(cs) >= 2:
                    out[t, k] = _triangulate_n([poses[i] for i in cs], [normalise(f["obs"][i][0][k][None], self.K[i])[0] for i in cs])
        return out

    def bone_stats(self, edges=None, skeleton: str = DEFAULT) -> list:
        """Triangulated bone length per bone over the retained frames: mean, sd, cv, n. A wrong calibration stretches bones with motion."""
        from .fuse3d import bone_stats

        sk = self.skeletons.get(skeleton, {"edges": []})
        return bone_stats(self.points3d(skeleton=skeleton), edges if edges is not None else sk["edges"])

    def bone_report(self) -> dict:
        """Bone lengths estimated inside the bundle adjustment ({bone: {length, sd (over frames), n, known}}) and the per-node median
        reprojection error in px from its last run (landmark noise per node)."""
        return {"bones": dict(self._bones), "node_px": dict(self._node_px)}

    # camera set
    def add_camera(self, i: int, K=None) -> None:
        if K is not None or i not in self.K:
            self.K[i] = np.asarray(K if K is not None else intrinsics(640, 480), float)
            self._layout = layout("sphere", max(self.K) + 1, K_list=[self.K.get(j) for j in range(max(self.K) + 1)])
        self.active.add(i)
        self._since[i] = self.solve_every  # solve soon; other cameras keep their poses

    def remove_camera(self, i: int) -> None:
        self.active.discard(i)

    # data
    def _novelty(self, pts, ok, skel=DEFAULT):
        best = np.inf
        for f in self._skel_frames(skel):
            q, qo = f["obs"][self.ref]
            m = ok & qo
            if m.sum() >= 4:
                best = min(best, float(np.mean(np.linalg.norm(pts[m] - q[m], axis=1))))
        return best

    def _evict(self, skel=DEFAULT):
        fr = self._skel_frames(skel)
        n = len(fr)
        nn = np.full(n, np.inf)
        for a in range(n):
            pa, oa = fr[a]["obs"][self.ref]
            for b in range(a + 1, n):
                pb, ob = fr[b]["obs"][self.ref]
                m = oa & ob
                if m.sum() >= 4:
                    d = float(np.mean(np.linalg.norm(pa[m] - pb[m], axis=1)))
                    nn[a], nn[b] = min(nn[a], d), min(nn[b], d)
        self.frames.remove(fr[int(np.argmin(nn))])

    def update_track(self, t: float, track_id, skeleton: str, obs: dict) -> bool:
        """One tick of one associated track of a registered skeleton (hand, body, face, ...): {cam: (uv (N, 2) px, ok (N,))}."""
        return self.update(t, obs, skeleton=skeleton, track=track_id)

    def update(self, t: float, obs: dict, skeleton: str = DEFAULT, track=None) -> bool:
        """Offer one synchronised set of matches. Returns True if the frame was kept. May re-solve and refine."""
        clean = {}
        for i, (pts, ok) in obs.items():
            if i not in self.active:
                continue
            p = np.asarray(pts, float)
            o = np.ones(len(p), bool) if ok is None else np.asarray(ok, bool)
            clean[i] = (p, o & np.all(np.isfinite(p), 1))
        if self.ref not in clean or len(clean) < 2 or clean[self.ref][1].sum() < 4:
            return False
        if self._skel_frames(skeleton) and self._novelty(*clean[self.ref], skeleton) < self.min_div:
            return False
        if len(self._skel_frames(skeleton)) >= self.window:
            self._evict(skeleton)
        self.frames.append({"id": self._next_id, "t": t, "obs": clean, "skel": skeleton, "track": track})
        self._next_id += 1
        self._accepted += 1
        for i in clean:
            self._since[i] = self._since.get(i, 0) + 1
        self._solve()
        return True

    def _all(self):
        return self.frames + self.bg_frames

    def add_background_matches(self, cam_a: int, cam_b: int, uv_a, uv_b, chunk: int = 20, max_chunks: int = 40) -> bool:
        """Static background correspondences (pixels) between two cameras, one of which is the reference (`bgfeatures.BackgroundMatcher`).

        They enter the same solve and bundle adjustment as the hand matches (each point its own 3D point, soft-L1 loss), split into
        pseudo-frames of `chunk` points so the frame bootstrap works, and can initialise the extrinsics before any hand frame exists.
        They never count as hand frames and never form bones. Scale: a camera pair solved from background alone is only up to scale;
        pairs are tied together by points shared with other cameras (hand frames) or by a known baseline / bone."""
        if self.ref not in (cam_a, cam_b) or cam_a == cam_b:
            return False
        other = cam_b if cam_a == self.ref else cam_a
        if other not in self.active or self.ref not in self.active:
            return False
        a, b = (np.asarray(uv_a, float), np.asarray(uv_b, float)) if cam_a == self.ref else (np.asarray(uv_b, float), np.asarray(uv_a, float))
        ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        a, b = a[ok], b[ok]
        if len(a) < 8:
            return False
        order = np.random.default_rng(self.seed + abs(self._next_bg)).permutation(len(a))
        for k in range(0, len(a) - chunk + 1, chunk):
            idx = order[k:k + chunk]
            self.bg_frames.append({"id": self._next_bg, "t": None, "bg": True,
                                   "obs": {self.ref: (a[idx], np.ones(chunk, bool)), other: (b[idx], np.ones(chunk, bool))}})
            self._next_bg -= 1
            self._since[other] = self._since.get(other, 0) + 1
        del self.bg_frames[:max(len(self.bg_frames) - max_chunks, 0)]
        self._accepted += 1
        self._solve()
        return True

    # solving
    def _pair_frames(self, i):
        fr, ids = [], []
        for f in self._all():
            if i in f["obs"]:
                (a, oa), (b, ob) = f["obs"][self.ref], f["obs"][i]
                if (oa & ob).sum() >= 6:
                    fr.append((a, b, oa & ob))
                    ids.append(f["id"])
        return fr, ids

    def _solve(self):
        solved = False
        for i in sorted(self.active - {self.ref}):
            fr, ids = self._pair_frames(i)
            if len(fr) < self.min_frames or self._since.get(i, 0) < self.solve_every:
                continue
            self._since[i] = 0
            if i in self._saved and i not in self._live:  # judge the loaded pose on live data before it is replaced
                live = self._epipolar_px(i)
                if np.isfinite(live):
                    self._live[i] = live
            try:
                c = calibrate(self.K[self.ref], self.K[i], fr, scale=self.scale, thresh_px=self.thresh, boot=self.boot, seed=self.seed)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if not c.defined:  # warm-up: keep any earlier pose, report the match count instead of garbage numbers
                self._matches[i] = len(c.points)
                continue
            keys = {(ids[f], int(n)): x for f, n, x in zip(c.frame, c.node, c.points)}
            self._info[i] = {"cal": c, "keys": keys, "n_frames": len(fr)}
            self._pose[i] = CameraPose(c.pose2.R, c.pose2.t * self._unit, self.K[i])
            solved = True
        if solved:
            self._unify_scale()
        if solved or self._accepted % self.refine_every == 0:
            self._refine()
            self._apply_known()

    def _unify_scale(self):
        """Put every pairwise solution on the scale of the lowest calibrated camera (a no-op if metric scale is given)."""
        if self.scale:
            return
        cams = sorted(i for i in self._info if i in self.active)
        if len(cams) < 2:
            return
        a = cams[0]
        ref_t = self._info[a]["cal"].pose2.t * self._unit
        self._pose[a] = CameraPose(self._info[a]["cal"].pose2.R, ref_t, self.K[a])
        for i in cams[1:]:
            shared = set(self._info[a]["keys"]) & set(self._info[i]["keys"])
            c = self._info[i]["cal"]
            if len(shared) >= 8:
                ratio = np.median([np.linalg.norm(self._info[a]["keys"][k]) / max(np.linalg.norm(self._info[i]["keys"][k]), 1e-12)
                                   for k in shared])
                self._pose[i] = CameraPose(c.pose2.R, c.pose2.t * ratio * self._unit, self.K[i])
                self._info[i]["scale"] = float(ratio)

    def _observations(self, cams):
        """Keys (frame id, node) seen by >= 2 of the cameras, with the pixel observation of each, thinned to max_points."""
        seen = {}
        for f in self._all():
            for i in cams:
                if i in f["obs"]:
                    p, o = f["obs"][i]
                    for n in np.flatnonzero(o):
                        seen.setdefault((f["id"], int(n)), {})[i] = p[n]
        keys = [k for k, v in seen.items() if len(v) >= 2]
        if len(keys) > self.max_points:
            keys = [keys[j] for j in np.random.default_rng(self.seed).choice(len(keys), self.max_points, replace=False)]
        return [(k, seen[k]) for k in keys]

    def _refine(self):
        for i, k in self.known.items():  # the entered pose is a check, not an input: refine from the estimate
            if i in self._est:
                self._pose[i] = self._est[i]
        cams = [self.ref] + [i for i in sorted(self._pose) if i in self.active and i != self.ref]
        if len(cams) < 2 or len(self._all()) < self.min_frames:
            return
        data = self._observations(cams)
        if len(data) < 12:
            return
        movers = cams[1:]
        poses0 = {i: self._pose[i] for i in movers}
        poses0[self.ref] = CameraPose(np.eye(3), np.zeros(3), self.K[self.ref])
        X0 = []
        for _, o in data:
            cs = list(o)
            X0.append(_triangulate_n([poses0[i] for i in cs], [normalise(o[i][None], self.K[i])[0] for i in cs]))
        X0 = np.array(X0)
        good = np.isfinite(X0).all(1) & (X0[:, 2] > 0)
        data, X0 = [d for d, g in zip(data, good) if g], X0[good]
        if len(data) < 12:
            return
        nm, npt, nc = len(movers), len(data), len(cams)
        # bones shared by every frame: rows (point a, point b, bone index) where both ends were triangulated in the same frame
        index = {k: j for j, (k, _) in enumerate(data)}
        bl = self._bone_list()
        skel_of = {f["id"]: f.get("skel", self.DEFAULT) for f in self.frames}
        by_node = {}
        for e, (sk, a, b, _, _) in enumerate(bl):
            by_node.setdefault((sk, a), []).append((e, b))
        brow = [(index[(f, a)], index[(f, b)], e) for (f, a), j in index.items() if f >= 0 for e, b in by_node.get((skel_of.get(f), a), [])
                if (f, b) in index]
        brow = np.array(brow, int).reshape(-1, 3)
        nb = len(bl) if len(brow) else 0
        bw = np.array([0.05 / bl[e][3] for e in brow[:, 2]]) if nb else np.zeros(0)  # weight relative to the default sigma
        used = sorted(set(brow[:, 2])) if nb else []
        L0 = np.full(len(bl), np.nan)
        for e in used:
            r = brow[brow[:, 2] == e]
            L0[e] = np.median(np.linalg.norm(X0[r[:, 0]] - X0[r[:, 1]], axis=1))
        known = {e: bl[e][4] for e in used if bl[e][4]}
        if known:  # fix the scale from the known bones before the fit: points and translations scale together
            s = float(np.median([known[e] / L0[e] for e in known]))
            X0, L0 = X0 * s, L0 * s
            poses0 = {i: CameraPose(p.R, p.t * s, p.K) for i, p in poses0.items()}
        anchor_norm = np.linalg.norm(poses0[movers[0]].t)
        fit_scale = not self.scale and not known
        pidx = {i: 6 * k for k, i in enumerate(movers)}
        o_pt, o_f, o_L = 6 * nm, 6 * nm + 3 * npt, 6 * nm + 3 * npt + (nc if self.refine_focal else 0)
        npar = o_L + (len(bl) if nb else 0)
        nobs = sum(len(o) for _, o in data)
        nres = 2 * nobs + int(fit_scale) + (nc if self.refine_focal else 0) + (len(brow) + len(known) if nb else 0)
        sp = lil_matrix((nres, npar), dtype=int)
        r = 0
        for j, (_, o) in enumerate(data):
            for i in o:
                sp[r:r + 2, o_pt + 3 * j:o_pt + 3 * j + 3] = 1
                if i != self.ref:
                    sp[r:r + 2, pidx[i]:pidx[i] + 6] = 1
                if self.refine_focal:
                    sp[r:r + 2, o_f + cams.index(i)] = 1
                r += 2
        if fit_scale:
            sp[r, pidx[movers[0]] + 3:pidx[movers[0]] + 6] = 1
            r += 1
        if self.refine_focal:
            for k in range(nc):
                sp[r + k, o_f + k] = 1
            r += nc
        for a, b, e in brow:
            sp[r, o_pt + 3 * a:o_pt + 3 * a + 3] = 1
            sp[r, o_pt + 3 * b:o_pt + 3 * b + 3] = 1
            sp[r, o_L + e] = 1
            r += 1
        for e in known:
            sp[r, o_L + e] = 1
            r += 1
        x0 = np.concatenate([np.concatenate([Rotation.from_matrix(poses0[i].R).as_rotvec(), poses0[i].t]) for i in movers] + [X0.ravel()]
                            + ([np.zeros(nc)] if self.refine_focal else []) + ([np.nan_to_num(L0, nan=1.0)] if nb else []))

        cam_of = np.array([movers.index(i) if i != self.ref else -1 for _, o in data for i in o])
        cidx = np.array([cams.index(i) for _, o in data for i in o])
        pt_of = np.array([j for j, (_, o) in enumerate(data) for _ in o])
        cams_of = [i for _, o in data for i in o]
        Y = np.array([y for _, o in data for y in o.values()])
        foc0 = np.array([[self.K[i][0, 0], self.K[i][1, 1]] for i in cams_of])
        cen = np.array([self.K[i][:2, 2] for i in cams_of])
        ke = np.array(list(known), int)
        kv = np.array([known[e] for e in known])

        def poses_of(x):
            ps = {self.ref: poses0[self.ref]}
            for i in movers:
                v = x[pidx[i]:pidx[i] + 6]
                ps[i] = CameraPose(Rotation.from_rotvec(v[:3]).as_matrix(), v[3:], self.K[i])
            return ps

        def resid(x):
            Rs = np.concatenate([Rotation.from_rotvec(x[:6 * nm].reshape(nm, 6)[:, :3]).as_matrix(), np.eye(3)[None]])
            ts = np.concatenate([x[:6 * nm].reshape(nm, 6)[:, 3:], np.zeros((1, 3))])
            Xs = x[o_pt:o_f if self.refine_focal else o_L].reshape(-1, 3)
            c = np.einsum("kij,kj->ki", Rs[cam_of], Xs[pt_of]) + ts[cam_of]
            z = np.where(c[:, 2] > 1e-9, c[:, 2], 1e-9)
            foc = foc0 * (np.exp(x[o_f:o_f + nc])[cidx][:, None] if self.refine_focal else 1.0)
            out = [(c[:, :2] / z[:, None] * foc + cen - Y).ravel()]
            if fit_scale:
                out.append([1e3 * (np.linalg.norm(x[pidx[movers[0]] + 3:pidx[movers[0]] + 6]) - anchor_norm)])
            if self.refine_focal:
                out.append(x[o_f:o_f + nc] / self.focal_prior)  # prior on log f with sd focal_prior, in units of ~1 px
            if nb:
                Lb = x[o_L:]
                d = np.linalg.norm(Xs[brow[:, 0]] - Xs[brow[:, 1]], axis=1)
                out.append(self.bone_px * bw * (d / np.maximum(Lb[brow[:, 2]], 1e-6) - 1))
                if len(ke):
                    out.append(1e3 * (Lb[ke] / kv - 1))
            return np.concatenate(out)

        try:
            sol = least_squares(resid, x0, jac_sparsity=sp, loss="soft_l1", f_scale=self.thresh, max_nfev=15, x_scale="jac")
        except (ValueError, np.linalg.LinAlgError):
            return
        ps = poses_of(sol.x)
        for i in movers:
            self._pose[i] = ps[i]
        res = resid(sol.x)
        pix = np.linalg.norm(res[:2 * nobs].reshape(-1, 2), axis=1)
        for k, i in enumerate(movers):
            e = pix[cam_of == k]
            if len(e):
                self._joint[i] = float(np.median(e))
        nodes = np.array([k[1] if k[0] >= 0 and skel_of.get(k[0]) == self.DEFAULT else -1 for k, o in data for _ in o])  # default skeleton only
        self._node_px = {int(n): float(np.median(pix[nodes == n])) for n in np.unique(nodes) if n >= 0}
        if self.refine_focal:
            self._refine_focal_result(sol, res, nobs, cams, o_f)
        if nb:
            Xs = sol.x[o_pt:o_f if self.refine_focal else o_L].reshape(-1, 3)
            self._bones = {}
            for e in used:
                rr = brow[brow[:, 2] == e]
                d = np.linalg.norm(Xs[rr[:, 0]] - Xs[rr[:, 1]], axis=1)
                self._bones[self._bkey(*bl[e][:3])] = {"length": float(sol.x[o_L + e]), "sd": float(d.std()), "n": int(len(d)),
                                                       "known": bool(bl[e][4])}

    def _refine_focal_result(self, sol, res, nobs, cams, o_f):
        """Focal sd from the fit's Jacobian (sigma from the robust pixel residual); a large relative sd means weakly determined."""
        J = sol.jac.toarray()
        sigma = max(1.4826 * float(np.median(np.abs(res[:2 * nobs]))), 0.3)
        try:
            cov = sigma**2 * np.linalg.pinv(J.T @ J)
        except np.linalg.LinAlgError:
            return
        for k, i in enumerate(cams):
            lf, sd = float(sol.x[o_f + k]), float(np.sqrt(max(cov[o_f + k, o_f + k], 0)))
            K = self.K[i].copy()
            K[0, 0] *= np.exp(lf)
            K[1, 1] *= np.exp(lf)
            self.K[i] = K
            self.K_source[i] = "refined in bundle adjustment"
            if i in self._pose:
                p = self._pose[i]
                self._pose[i] = CameraPose(p.R, p.t, K)
            self._focal[i] = {"f_px": float(K[0, 0]), "sd_px": float(K[0, 0] * sd), "weak": bool(sd > self.focal_weak_rel)}

    # output
    def _same_device(self, i):
        a, b = self.identities.get(self.ref), self.identities.get(i)
        return bool(a and b and a["label"] == b["label"])

    def _not_yet(self, n_frames, c) -> list:
        """Why the evidence is still too thin for a verdict: too few frames, nearly planar points, a poorly conditioned baseline or a
        rotation spread above the limit. Empty when the verdict may be given."""
        why = []
        if n_frames < self.min_verdict_frames:
            why.append(f"collecting frames for a verdict ({n_frames}/{self.min_verdict_frames})")
        if c.planarity < 0.02 or c.conditioning < 3e-3:
            why.append(f"points nearly planar (3D ratio {c.planarity:.3f}, conditioning {c.conditioning:.1e}): move the hand through depth")
        if c.parallax_deg < 2.0:
            why.append(f"baseline conditioning: parallax {c.parallax_deg:.1f} deg")
        if not np.isfinite(c.rotation_sd_deg) or c.rotation_sd_deg > 2.0:
            why.append(f"rotation spread {c.rotation_sd_deg:.1f} deg not yet below 2 deg")
        return why

    def state(self) -> dict:
        out = {}
        for i in sorted(self.active):
            base = {"K_source": self.K_source.get(i), "identity": self.identities.get(i), "loaded": False}
            if i in self._focal:
                base.update(focal_px=self._focal[i]["f_px"], focal_sd_px=self._focal[i]["sd_px"], focal_weak=self._focal[i]["weak"])
            if i == self.ref:
                out[i] = {**base, "pose": CameraPose(np.eye(3), np.zeros(3), self.K[i]), "calibrated": True, "placeholder": False,
                          "verdict": "reference", "reasons": [], "n_frames": len(self.frames), "reproj_px": 0.0,
                          "rotation_sd_deg": 0.0, "direction_sd_deg": 0.0}
                continue
            if i in self._pose and i in self._info:
                inf, c = self._info[i], self._info[i]["cal"]
                reproj = self._joint.get(i, max(c.reproj_px))
                reasons = list(c.reasons)
                if reproj > self.thresh and not any("reprojection" in w for w in reasons):
                    reasons.append(f"joint reprojection error {reproj:.1f} px above {self.thresh:g} px")
                st = {"pose": self._pose[i], "n_frames": inf["n_frames"], "reproj_px": reproj, "rotation_sd_deg": c.rotation_sd_deg,
                      "direction_sd_deg": c.direction_sd_deg}
                wait = self._not_yet(inf["n_frames"], c)
                if wait:  # too little evidence to call agree or disagree
                    st["verdict"] = "calibrating"
                    reasons = reasons + [w for w in wait if not any(k in w and k in r for k in ("planar", "arallax", "otation") for r in reasons)]
            elif i in self._saved:
                sv = self._saved[i]
                reasons = list(sv["reasons"]) + ["loaded from file, refining"]
                st = {"verdict": sv["verdict"], "pose": self._pose[i], "n_frames": sv["n_frames"], "reproj_px": self._joint.get(i, sv["reproj_px"]),
                      "rotation_sd_deg": sv["rotation_sd_deg"], "direction_sd_deg": sv["direction_sd_deg"]}
                base["loaded"] = True
            else:
                n = sum(1 for f in self._all() if i in f["obs"])
                pl = self._layout[i] if i < len(self._layout) else None
                m = self._matches.get(i)
                why = f"collecting frames ({n}/{self.min_frames})" if m is None else f"collecting matches ({m} usable so far)"
                out[i] = {**base, "pose": pl, "calibrated": False, "placeholder": True, "verdict": "calibrating" if n else "pending",
                          "reasons": [why], "n_frames": n, "reproj_px": float("nan"),
                          "rotation_sd_deg": float("nan"), "direction_sd_deg": float("nan")}
                continue
            if self._same_device(i):
                reasons.append(SAME_DEVICE)
            out[i] = {**base, **st, "calibrated": True, "placeholder": False, "reasons": reasons,
                      "verdict": "disagree" if self._same_device(i) else st.get("verdict") or ("agree" if not reasons else "disagree")}
        return out

    # persistence
    def save(self, path=None, now: str | None = None) -> Path:
        """Write the calibrated cameras as JSON (no frames). Default path: data/calibration/calib-<identities>-<date>.json."""
        st = self.state()
        anchor = next((i for i in sorted(st) if i != self.ref and st[i]["calibrated"]), None)
        stamp = now or datetime.now(timezone.utc).isoformat(timespec="seconds")
        cams = {}
        for i, v in st.items():
            if not v["calibrated"]:
                continue
            p = v["pose"]
            cams[str(i)] = {"identity": v["identity"], "K": _num(self.K[i]), "K_source": v["K_source"],
                            "pose": {"R": _num(p.R), "t": _num(p.t)}, "verdict": v["verdict"], "reasons": v["reasons"],
                            "uncertainty": {"rotation_sd_deg": _nan(v["rotation_sd_deg"]), "direction_sd_deg": _nan(v["direction_sd_deg"])},
                            "n_frames": v["n_frames"], "reproj_px": _nan(v["reproj_px"]), "epipolar_px": _nan(self._epipolar_px(i))}
        doc = {"version": 1, "saved": stamp, "ref": self.ref,
               "scale": {"known": bool(self.scale), "anchor_cam": anchor,
                         "anchor_norm": None if anchor is None else float(np.linalg.norm(st[anchor]["pose"].t))},
               "cameras": cams,
               "known": {str(i): {"distance": k["distance"], "direction": None if k["direction"] is None else _num(k["direction"]),
                                  "pose": None if k["pose"] is None else {"R": _num(k["pose"].R), "t": _num(k["pose"].t)}}
                         for i, k in self.known.items()},
               "skeletons": {n: {"edges": [list(e) for e in sk["edges"]], "sigma": [None if not np.isfinite(g) else float(g) for g in sk["sigma"]],
                                 "known": [[a, b, v] for (a, b), v in sk["known"].items()]} for n, sk in self.skeletons.items()}}
        path = Path(path) if path else default_path(list(self.identities.values()) or [{}], stamp[:10].replace("-", ""))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=1, allow_nan=False))
        return path

    @classmethod
    def load(cls, path, **kw) -> "OnlineCalibrator":
        """Start from a saved file: the poses are a starting point and keep being refined by new frames."""
        doc = json.loads(Path(path).read_text())
        ids = sorted(int(k) for k in doc["cameras"]) + [doc["ref"]]
        n = max(ids) + 1
        K = [np.eye(3)] * n
        for k, v in doc["cameras"].items():
            K[int(k)] = np.array(v["K"])
        oc = cls(K, ref=doc["ref"], **kw)
        oc.active = set(int(k) for k in doc["cameras"])
        oc._unit = doc["scale"]["anchor_norm"] or 1.0
        for k, v in doc["cameras"].items():
            i, nan = int(k), float("nan")
            oc.identities[i], oc.K_source[i] = v["identity"], v["K_source"]
            if i == doc["ref"]:
                continue
            oc._pose[i] = CameraPose(np.array(v["pose"]["R"]), np.array(v["pose"]["t"]), oc.K[i])
            u = v["uncertainty"]
            oc._saved[i] = {"verdict": v["verdict"], "reasons": [r for r in v["reasons"] if r != "loaded from file, refining"],
                            "n_frames": v["n_frames"], "reproj_px": nan if v["reproj_px"] is None else v["reproj_px"],
                            "epipolar_px": v.get("epipolar_px"),
                            "rotation_sd_deg": nan if u["rotation_sd_deg"] is None else u["rotation_sd_deg"],
                            "direction_sd_deg": nan if u["direction_sd_deg"] is None else u["direction_sd_deg"]}
        for k, v in doc.get("known", {}).items():  # entered geometry (older files have none)
            pose = None if v["pose"] is None else CameraPose(np.array(v["pose"]["R"]), np.array(v["pose"]["t"]), oc.K[int(k)])
            oc.known[int(k)] = {"distance": v["distance"], "direction": None if v["direction"] is None else np.array(v["direction"]), "pose": pose}
        for n, sk in doc.get("skeletons", {}).items():
            oc.register_skeleton(n, sk["edges"], [np.inf if g is None else g for g in sk["sigma"]], {(a, c): v for a, c, v in sk["known"]})
        if doc.get("bones"):  # files written before skeletons existed
            oc.set_bones([tuple(e) for e in doc["bones"]["edges"]], {(a, c): v for a, c, v in doc["bones"]["known"]})
        return oc

    def _epipolar_px(self, i):
        """Median epipolar (Sampson) distance in px of the stored matches under camera i's current pose; nan with too few matches."""
        if i not in self._pose:
            return float("nan")
        pose = self._pose[i]
        t = pose.t / max(np.linalg.norm(pose.t), 1e-12)
        E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ pose.R
        e = []
        for f in self._all():
            if i in f["obs"]:
                (a, oa), (b, ob) = f["obs"][self.ref], f["obs"][i]
                m = oa & ob
                if m.any():
                    e.append(sampson(E, normalise(a[m], self.K[self.ref]), normalise(b[m], self.K[i])) * pose.K[0, 0])
        return float(np.median(np.concatenate(e))) if e and sum(len(x) for x in e) >= 40 else float("nan")

    def drift_check(self, factor: float = 2.0, margin_px: float = 1.5) -> str:
        """'moved?' if a loaded camera's live epipolar error is well above the saved one (a camera was probably bumped), else 'ok'.
        Live error is measured on the current window under the loaded pose; 'ok' while there are too few frames to tell.
        The epipolar distance is blind to a shift along the epipolar lines (a camera turned about the axis perpendicular to the
        baseline), so 'ok' means "no evidence of movement", not "unmoved"."""
        for i, sv in self._saved.items():
            saved = sv.get("epipolar_px")
            live = self._live.get(i, self._epipolar_px(i))
            if saved is not None and np.isfinite(live) and live > max(factor * saved, saved + margin_px):
                return "moved?"
        return "ok"
