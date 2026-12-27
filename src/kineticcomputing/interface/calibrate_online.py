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
                 min_div_px: float = 8.0, thresh_px: float = 3.0, boot: int = 8, scale=None, max_points: int = 300, seed: int = 0):
        self.K = {i: np.asarray(K, float) for i, K in enumerate(K_list)}
        self.ref, self.window, self.min_frames = ref, window, min_frames
        self.solve_every, self.refine_every, self.min_div, self.thresh = solve_every, refine_every, min_div_px, thresh_px
        self.boot, self.scale, self.max_points, self.seed = boot, scale, max_points, seed
        self.active = set(self.K)
        self.frames, self._next_id, self._accepted = [], 0, 0
        self._info, self._pose = {}, {}
        self._since, self._joint, self._saved, self._live, self._matches = {}, {}, {}, {}, {}
        self.identities, self.K_source, self._unit = {}, {i: "fov-guess" for i in self.K}, 1.0
        self._layout = layout("sphere", len(self.K), K_list=list(self.K.values()))

    layout = staticmethod(layout)

    def set_identity(self, i: int, label: str, width: int, height: int, index: int | None = None) -> None:
        self.identities[i] = {"label": label, "width": int(width), "height": int(height), "index": i if index is None else int(index)}

    def set_intrinsics(self, i: int, K, source: str) -> None:
        self.K[i], self.K_source[i] = np.asarray(K, float), source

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
    def _novelty(self, pts, ok):
        best = np.inf
        for f in self.frames:
            q, qo = f["obs"][self.ref]
            m = ok & qo
            if m.sum() >= 4:
                best = min(best, float(np.mean(np.linalg.norm(pts[m] - q[m], axis=1))))
        return best

    def _evict(self):
        n = len(self.frames)
        nn = np.full(n, np.inf)
        for a in range(n):
            pa, oa = self.frames[a]["obs"][self.ref]
            for b in range(a + 1, n):
                pb, ob = self.frames[b]["obs"][self.ref]
                m = oa & ob
                if m.sum() >= 4:
                    d = float(np.mean(np.linalg.norm(pa[m] - pb[m], axis=1)))
                    nn[a], nn[b] = min(nn[a], d), min(nn[b], d)
        self.frames.pop(int(np.argmin(nn)))

    def update(self, t: float, obs: dict) -> bool:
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
        if self.frames and self._novelty(*clean[self.ref]) < self.min_div:
            return False
        if len(self.frames) >= self.window:
            self._evict()
        self.frames.append({"id": self._next_id, "t": t, "obs": clean})
        self._next_id += 1
        self._accepted += 1
        for i in clean:
            self._since[i] = self._since.get(i, 0) + 1
        self._solve()
        return True

    # solving
    def _pair_frames(self, i):
        fr, ids = [], []
        for f in self.frames:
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
        for f in self.frames:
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
        cams = [self.ref] + [i for i in sorted(self._pose) if i in self.active and i != self.ref]
        if len(cams) < 2 or len(self.frames) < self.min_frames:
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
        anchor_norm = np.linalg.norm(poses0[movers[0]].t)
        pidx = {i: 6 * k for k, i in enumerate(movers)}
        npar = 6 * len(movers) + 3 * len(data)
        nres = 2 * sum(len(o) for _, o in data) + 1
        sp = lil_matrix((nres, npar), dtype=int)
        r = 0
        for j, (_, o) in enumerate(data):
            for i in o:
                sp[r:r + 2, 6 * len(movers) + 3 * j:6 * len(movers) + 3 * j + 3] = 1
                if i != self.ref:
                    sp[r:r + 2, pidx[i]:pidx[i] + 6] = 1
                r += 2
        if not self.scale:
            sp[r, pidx[movers[0]] + 3:pidx[movers[0]] + 6] = 1
        x0 = np.concatenate([np.concatenate([Rotation.from_matrix(poses0[i].R).as_rotvec(), poses0[i].t]) for i in movers] + [X0.ravel()])

        cam_of = np.array([movers.index(i) if i != self.ref else -1 for _, o in data for i in o])
        pt_of = np.array([j for j, (_, o) in enumerate(data) for _ in o])
        cams_of = [i for _, o in data for i in o]
        Y = np.array([y for _, o in data for y in o.values()])
        foc = np.array([[self.K[i][0, 0], self.K[i][1, 1]] for i in cams_of])
        cen = np.array([self.K[i][:2, 2] for i in cams_of])
        nm = len(movers)

        def poses_of(x):
            ps = {self.ref: poses0[self.ref]}
            for i in movers:
                v = x[pidx[i]:pidx[i] + 6]
                ps[i] = CameraPose(Rotation.from_rotvec(v[:3]).as_matrix(), v[3:], self.K[i])
            return ps

        def resid(x):
            Rs = np.concatenate([Rotation.from_rotvec(x[:6 * nm].reshape(nm, 6)[:, :3]).as_matrix(), np.eye(3)[None]])
            ts = np.concatenate([x[:6 * nm].reshape(nm, 6)[:, 3:], np.zeros((1, 3))])
            X = x[6 * nm:].reshape(-1, 3)[pt_of]
            c = np.einsum("kij,kj->ki", Rs[cam_of], X) + ts[cam_of]
            z = np.where(c[:, 2] > 1e-9, c[:, 2], 1e-9)
            out = (c[:, :2] / z[:, None] * foc + cen - Y).ravel()
            if not self.scale:
                out = np.append(out, 1e3 * (np.linalg.norm(x[pidx[movers[0]] + 3:pidx[movers[0]] + 6]) - anchor_norm))
            return out

        try:
            sol = least_squares(resid, x0, jac_sparsity=sp, loss="soft_l1", f_scale=self.thresh, max_nfev=15, x_scale="jac")
        except (ValueError, np.linalg.LinAlgError):
            return
        ps = poses_of(sol.x)
        for i in movers:
            self._pose[i] = ps[i]
        pix = np.linalg.norm(resid(sol.x)[:2 * len(cams_of)].reshape(-1, 2), axis=1)
        for k, i in enumerate(movers):
            e = pix[cam_of == k]
            if len(e):
                self._joint[i] = float(np.median(e))

    # output
    def _same_device(self, i):
        a, b = self.identities.get(self.ref), self.identities.get(i)
        return bool(a and b and a["label"] == b["label"])

    def state(self) -> dict:
        out = {}
        for i in sorted(self.active):
            base = {"K_source": self.K_source.get(i), "identity": self.identities.get(i), "loaded": False}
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
            elif i in self._saved:
                sv = self._saved[i]
                reasons = list(sv["reasons"]) + ["loaded from file, refining"]
                st = {"verdict": sv["verdict"], "pose": self._pose[i], "n_frames": sv["n_frames"], "reproj_px": self._joint.get(i, sv["reproj_px"]),
                      "rotation_sd_deg": sv["rotation_sd_deg"], "direction_sd_deg": sv["direction_sd_deg"]}
                base["loaded"] = True
            else:
                n = sum(1 for f in self.frames if i in f["obs"])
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
               "cameras": cams}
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
        return oc

    def _epipolar_px(self, i):
        """Median epipolar (Sampson) distance in px of the stored matches under camera i's current pose; nan with too few matches."""
        if i not in self._pose:
            return float("nan")
        pose = self._pose[i]
        t = pose.t / max(np.linalg.norm(pose.t), 1e-12)
        E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ pose.R
        e = []
        for f in self.frames:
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
