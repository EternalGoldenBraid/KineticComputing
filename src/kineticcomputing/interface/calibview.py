"""WP7.25: camera selection as the calibration view. N detected cameras are placed on a square grid or a sphere, uncalibrated; toggling
one on starts online calibration for it, and its frustum moves from the placeholder to its estimated pose as matches arrive, with a
verdict and an uncertainty per camera. Landmarks and numbers only: no camera frame is ever drawn, saved or kept.

    chosen = run_camera_select(devices)       # list of device indices; the launcher calls this (key C)
    uv run python -m kineticcomputing.interface.calibview --demo    # synthetic cameras, no hardware

The geometry comes from `CairnCalibrator`, an adapter around Cairn's `calibrate_online.OnlineCalibrator`, or any object with this interface:
    add(tag) / remove(tag) / update(t, {tag: (pts (N, 2), ok (N,))}) / state() -> {tag: CamState-like} / layout(kind, n) -> (n, 3)
A state is a dict or object with: pose (camgeom.CameraPose or None), verdict ("uncalibrated" | "calibrating" | "agree" | "disagree"),
rotation_sd_deg, reproj_px, n_matches. Missing fields are shown as "-". `FakeCalibrator` stands in for demos and tests. Saving and loading need `save(path)`, `load(path)`, `drift_check()` on the calibrator; the adapter has none yet, so the save keys say so."""

import argparse
import json
from datetime import datetime
import time
from pathlib import Path

import numpy as np

from . import theme as T
from .calibsync import Delays, load_delays, pair_gap, save_delays
from .calibproof import ProofPanel, run_checkerboard_intrinsics

VERDICT_COLOUR = {"uncalibrated": T.DIM, "reference": T.SAGE, "calibrating": T.ACCENT, "agree": T.SAGE, "disagree": T.CLAY}
LAYOUTS = ("grid", "sphere")
FRUSTUM_DEPTH, FRUSTUM_HALF = 0.5, 0.18  # frustum drawn this far along the view axis, half-width at the far plane (scene units)
SMOOTH_S = 0.6  # time constant of the move from the placeholder to the estimated pose


def placeholder_layout(kind: str, n: int, radius: float = 1.5) -> np.ndarray:
    """(n, 3) uncalibrated positions: a square grid in the x-z plane or a Fibonacci sphere; all look at the origin."""
    if kind == "sphere":
        i = np.arange(n) + 0.5
        phi, theta = np.arccos(1 - 2 * i / max(n, 1)), np.pi * (1 + 5**0.5) * i
        return radius * np.stack([np.cos(theta) * np.sin(phi), np.cos(phi), np.sin(theta) * np.sin(phi)], 1)
    k = int(np.ceil(np.sqrt(max(n, 1))))
    ij = np.array([(i % k, i // k) for i in range(n)], float) - (k - 1) / 2
    return np.stack([ij[:, 0], np.zeros(n), ij[:, 1] - radius], 1) * 0.9 if n else np.zeros((0, 3))


def look_at(pos, target=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Rotation whose rows are the camera axes (x right, y down, z forward) for a camera at `pos` looking at `target`."""
    z = np.asarray(target, float) - np.asarray(pos, float)
    z = z / (np.linalg.norm(z) or 1.0)
    x = np.cross([0.0, -1.0, 0.0], z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def frustum_segments(centre, R, depth=FRUSTUM_DEPTH, half=FRUSTUM_HALF, aspect=0.75) -> np.ndarray:
    """(8, 2, 3) world segments: four edges from the optical centre to the far-plane corners, then the far rectangle."""
    corners = np.array([[-half, -half * aspect, depth], [half, -half * aspect, depth], [half, half * aspect, depth], [-half, half * aspect, depth]])
    w = np.asarray(centre, float) + corners @ np.asarray(R, float)  # R rows are camera axes, so world = centre + c @ R
    c = np.asarray(centre, float)
    return np.array([[c, w[i]] for i in range(4)] + [[w[i], w[(i + 1) % 4]] for i in range(4)])


class Orbit:
    """Orbit camera for the 3D scene (yaw, pitch about the origin, perspective)."""

    def __init__(self, yaw=0.5, pitch=0.35, dist=3.2, f=1.6):
        self.yaw, self.pitch, self.dist, self.f = yaw, pitch, dist, f

    def drag(self, dx, dy):
        self.yaw += dx * 0.01
        self.pitch = float(np.clip(self.pitch + dy * 0.01, -1.4, 1.4))

    def project(self, X, size) -> np.ndarray:
        """(N, 3) world -> (N, 2) pixels in a window of `size`; NaN behind the eye."""
        cy, sy, cp, sp = np.cos(self.yaw), np.sin(self.yaw), np.cos(self.pitch), np.sin(self.pitch)
        Ry = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
        Rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        c = np.asarray(X, float).reshape(-1, 3) @ (Rp @ Ry).T
        z = c[:, 2] + self.dist
        z = np.where(z > 0.05, z, np.nan)
        s = min(size) * self.f / 2
        return np.stack([size[0] / 2 + s * c[:, 0] / z, size[1] / 2 - s * c[:, 1] / z], 1)


class FakeCalibrator:
    """Stands in for `OnlineCalibrator` until it lands, and for demos: each added camera converges on a fixed true pose over `settle` s of updates."""

    def __init__(self, settle: float = 6.0, seed: int = 0):
        self.settle, self.on, self.age = settle, [], {}
        self.rng = np.random.default_rng(seed)
        self.truth = {}

    def layout(self, kind, n):
        return placeholder_layout(kind, n)

    def add(self, tag):
        if tag not in self.on:
            self.on.append(tag)
            self.age[tag] = 0.0
            k = len(self.truth)
            ang = 0.6 * (k + 1) * (1 if k % 2 == 0 else -1)
            self.truth[tag] = np.array([np.sin(ang) * 1.2, 0.1 * k, -np.cos(ang) * 1.2])

    def remove(self, tag):
        if tag in self.on:
            self.on.remove(tag)

    def save(self, path):
        Path(path).write_text(json.dumps({"cameras": list(self.on), "verdict": "calibrating", "saved_at": time.time(), "age": self.age, "truth": {k: v.tolist() for k, v in self.truth.items()}}))

    def load(self, path):
        d = json.loads(Path(path).read_text())
        self.on, self.age, self.truth = list(d["cameras"]), d["age"], {k: np.array(v) for k, v in d["truth"].items()}

    def update(self, t, obs):
        for tag, (pts, ok) in obs.items():
            if tag in self.age and np.any(ok):
                self.age[tag] += 0.1

    def state(self):
        out = {}
        for tag in self.on:
            a = min(self.age[tag] / self.settle, 1.0)
            pos = self.truth[tag] * a
            out[tag] = {"pose_centre": pos, "pose_R": look_at(pos) if a > 0 else None, "verdict": "uncalibrated" if a == 0 else "calibrating" if a < 1 else "agree",
                        "rotation_sd_deg": 20 * (1 - a) + 0.8, "reproj_px": 6 * (1 - a) + 1.2, "n_matches": int(300 * a)}
        return out


CAL_DIR = "data/calibration"


def list_saved(directory=CAL_DIR, devices=(), matcher=None) -> list[dict]:
    """Saved calibrations (`*.json`, newest first) as {path, date, cameras, verdict, match}. Only the header keys `cameras` (list of names or
    tags), `verdict` and `saved_at` (epoch s, else the file time) are read. `match` is True when every saved camera is among the current
    devices (by tag or name); `matcher(meta, devices)` (Cairn's identity_matches) replaces that test when given. Unreadable files are listed as such."""
    out = []
    for f in sorted(Path(directory).glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True):
        try:
            meta = json.loads(f.read_text())
            cams = meta.get("cameras", [])
            if isinstance(cams, dict):  # calibrate_online.save(): {index: {identity, verdict, ...}}
                vs = [c.get("verdict", "-") for c in cams.values()]
                meta = {**meta, "verdict": "agree" if vs and all(v in ("agree", "reference") for v in vs) else ("disagree" if "disagree" in vs else "calibrating")}
                if "saved" in meta:
                    try:
                        meta["saved_at"] = datetime.fromisoformat(meta["saved"]).timestamp()
                    except ValueError:
                        pass
                cams = [(c.get("identity") or {}).get("label", k) for k, c in cams.items()]
            cams = [str(c) for c in cams]
            ok = matcher(meta, devices) if matcher else bool(cams) and all(any(c in (d.tag, d.name) for d in devices) for c in cams)
            out.append({"path": str(f), "date": time.strftime("%Y-%m-%d %H:%M", time.localtime(meta.get("saved_at", f.stat().st_mtime))), "cameras": cams,
                        "verdict": meta.get("verdict", "-"), "match": bool(ok)})
        except (OSError, ValueError, AttributeError):
            out.append({"path": str(f), "date": "-", "cameras": [], "verdict": "unreadable", "match": False})
    return out


class CairnCalibrator:
    """Adapter from `calibrate_online.OnlineCalibrator` (integer camera positions, pixel points) to the tag-and-normalised-points interface of
    this view. The first camera toggled on becomes the reference (the world frame). Pixel size per tag from `sizes` (default 640x480); the
    intrinsics are the field-of-view guess for that size."""

    def __init__(self, devices, sizes=None, hfov_deg=60.0):
        from .calibrate_online import OnlineCalibrator
        from .camgeom import intrinsics

        self.devices, self.sizes, self.hfov = list(devices), dict(sizes or {}), hfov_deg
        self.k = {d.tag: i for i, d in enumerate(self.devices)}
        self.size = {d.tag: self.sizes.get(d.tag, (640, 480)) for d in self.devices}
        self.cal = OnlineCalibrator([intrinsics(*self.size[d.tag], hfov_deg) for d in self.devices], ref=0)
        self.cal.active = set()
        self.on = []
        self._identify()

    def _identify(self):
        for d in self.devices:
            self.cal.set_identity(self.k[d.tag], d.name, *self.size[d.tag], index=d.index)

    def _device_dicts(self):
        return [{"label": d.name, "width": self.size[d.tag][0], "height": self.size[d.tag][1], "index": d.index} for d in self.devices]

    def set_known_baseline(self, tag, metres, direction=None) -> None:
        """The measured distance (m) from the reference camera to `tag` (fixes the metric scale), optionally the centre direction in the reference frame."""
        self.cal.set_known_baseline(self.k[tag], metres, direction)

    def ground_truth_check(self) -> dict:
        names = {i: tag for tag, i in self.k.items()}
        return {names[i]: row for i, row in self.cal.ground_truth_check().items() if i in names}

    def metric(self) -> bool:
        """True once the scale is metric: a measured baseline, known bones or a given scale."""
        return bool(self.cal.known or self.cal.bone_known or self.cal.scale)

    def default_path(self, directory="data/calibration"):
        from .calibrate_online import default_path

        return default_path([self.cal.identities[self.k[t]] for t in self.on] or [{}], directory=directory)

    def save(self, path=None):
        """Write the calibrated cameras (poses, intrinsics, identities: device label, resolution, index; no frames)."""
        return str(self.cal.save(path))

    def load(self, path):
        """Start from a saved file: saved cameras are matched to the current devices by identity, switched on, and keep refining."""
        from .calibrate_online import OnlineCalibrator, identity_matches

        oc = OnlineCalibrator.load(path)
        where = identity_matches(oc.identities, self._device_dicts())
        if not where or any(j is None for j in where.values()):
            raise ValueError("saved cameras do not match the detected devices")
        self.k = {self.devices[j].tag: i for i, j in where.items()}
        free = iter(range(max(oc.K) + 1, max(oc.K) + 1 + len(self.devices)))
        for d in self.devices:
            if d.tag not in self.k:
                self.k[d.tag] = next(free)
        self.size = {d.tag: tuple(oc.identities[self.k[d.tag]][x] for x in ("width", "height")) if self.k[d.tag] in oc.identities else self.size[d.tag] for d in self.devices}
        self.cal = oc
        for d in self.devices:
            i = self.k[d.tag]
            if i not in oc.identities:
                oc.add_camera(i, self._K(d.tag))
                oc.active.discard(i)
            oc.set_identity(i, d.name, *self.size[d.tag], index=d.index)
        tags = {t: i for t, i in self.k.items() if i in where}
        self.on = [t for t, i in sorted(tags.items(), key=lambda x: x[1])]

    def _K(self, tag):
        from .camgeom import intrinsics

        return intrinsics(*self.size[tag], self.hfov)

    def identity_matches(self, meta, devices=None) -> bool:
        from .calibrate_online import identity_matches

        cams = meta.get("cameras") if isinstance(meta, dict) else None
        if not isinstance(cams, dict) or not cams:
            return False
        where = identity_matches({int(k): v["identity"] for k, v in cams.items() if v.get("identity")}, self._device_dicts())
        return bool(where) and all(j is not None for j in where.values())

    def drift_check(self):
        return self.cal.drift_check()

    def layout(self, kind, n):
        poses = self.cal.layout("square" if kind == "grid" else "sphere", n)
        return np.array([p.centre for p in poses])

    def add(self, tag):
        if tag not in self.on:
            if not self.on:
                self.cal.ref = self.k[tag]
            self.on.append(tag)
            i = self.k[tag]
            if self.cal.K_source.get(i) == "fov-guess":  # a saved checkerboard K of this device, else the spec-FOV table, else the blanket guess
                self.cal.use_device_intrinsics(i)
            self.cal.add_camera(i, self.cal.K[i])

    def remove(self, tag):
        if tag in self.on:
            self.on.remove(tag)
            self.cal.remove_camera(self.k[tag])
            if self.on and self.k[tag] == self.cal.ref:
                self.cal.ref = self.k[self.on[0]]  # the world frame moves to the next camera; poses re-solve against it

    def update(self, t, obs):
        self.cal.update(t, {self.k[tag]: (np.asarray(pts, float) * self.size[tag], ok) for tag, (pts, ok) in obs.items() if tag in self.on})

    def register_skeleton(self, name: str, edges, sigma=None, known=None) -> None:
        if hasattr(self.cal, "register_skeleton"):
            self.cal.register_skeleton(name, edges, sigma=sigma, known=known)

    def update_track(self, t: float, track_id, skeleton: str, obs: dict) -> None:
        """Feed one track's multi-camera normalised observations for `skeleton` into `OnlineCalibrator.update_track`."""
        mapped = {self.k[tag]: (np.asarray(pts, float) * self.size[tag], ok) for tag, (pts, ok) in obs.items() if tag in self.on}
        if not mapped:
            return
        if hasattr(self.cal, "update_track"):
            self.cal.update_track(t, track_id, skeleton, mapped)
        elif skeleton == "hand21":
            self.cal.update(t, mapped)

    def purge_track(self, track_id) -> int:
        if hasattr(self.cal, "purge_track"):
            return int(self.cal.purge_track(track_id))
        return 0

    def poses_for_push(self) -> dict | None:
        """Return `{tag: CameraPose}` only when gated for live 3D fusion."""
        if hasattr(self.cal, "poses_for_push"):
            raw = self.cal.poses_for_push()
            self.pose_push_reason = str(getattr(self.cal, "pose_push_reason", "") or "")
            if not raw:
                return None
            names = {i: tag for tag, i in self.k.items()}
            return {names[i]: p for i, p in raw.items() if i in names}
        st = self.state()
        out = {tag: s["pose"] for tag, s in st.items() if s.get("pose") is not None and s.get("verdict") in ("reference", "agree")}
        self.pose_push_reason = "agree" if len(out) >= 2 else "waiting for agree"
        return out if len(out) >= 2 else None

    def K_of(self, tag):
        return self.cal.K[self.k[tag]]

    def add_background_matches(self, tag_a: str, tag_b: str, uv_a, uv_b) -> bool:
        """Feed inlier background pixel matches (in each camera's calibration resolution) into OnlineCalibrator."""
        if tag_a not in self.on or tag_b not in self.on:
            return False
        return bool(self.cal.add_background_matches(self.k[tag_a], self.k[tag_b], uv_a, uv_b))

    def reset(self) -> None:
        """Clear accumulated calibration frames while keeping active cameras and known baselines (used on track-pairing revision)."""
        from .calibrate_online import OnlineCalibrator

        on = list(self.on)
        known = dict(self.cal.known)
        K_list = [self.cal.K[self.k[d.tag]] for d in self.devices]
        K_src = dict(self.cal.K_source)
        self.cal = OnlineCalibrator(K_list, ref=self.k[on[0]] if on else 0)
        self.cal.K_source.update(K_src)
        self.cal.known.update(known)
        self.cal.active = set()
        self.on = []
        self._identify()
        for tag in on:
            self.add(tag)

    def state(self):
        names = {i: tag for tag, i in self.k.items()}
        out = {}
        for i, st in self.cal.state().items():
            v = {"pending": "calibrating" if st["n_frames"] else "uncalibrated"}.get(st["verdict"], st["verdict"])
            out[names[i]] = {"pose": st["pose"], "verdict": v, "rotation_sd_deg": st["rotation_sd_deg"], "reproj_px": st["reproj_px"], "n_matches": st["n_frames"], "reasons": st["reasons"], "K_source": st.get("K_source")}
        return out


def _get(s, key, default=None):
    return s.get(key, default) if isinstance(s, dict) else getattr(s, key, default)


def pose_of(s):
    """(centre (3,), R) from a state: either camgeom.CameraPose under `pose` or `pose_centre` / `pose_R`; None while uncalibrated."""
    pose = _get(s, "pose")
    if pose is not None:
        return np.asarray(pose.centre, float), np.asarray(pose.R, float)
    c, R = _get(s, "pose_centre"), _get(s, "pose_R")
    return (np.asarray(c, float), np.asarray(R, float)) if c is not None and R is not None else None


class CameraSelect:
    """The screen's state, separate from pygame so it can be driven and tested without a window. `devices`: objects with .index, .tag, .name."""

    def __init__(self, devices, calibrator=None, on_toggle=None, layout="grid", cal_dir=CAL_DIR):
        self.devices, self.cal, self.on_toggle = list(devices), calibrator or FakeCalibrator(), on_toggle
        self.layout_kind, self.on, self.orbit = layout, [], Orbit()
        self.shown = {}  # tag -> (centre, R) currently drawn (eased toward the target)
        self.message = ""
        self.cal_dir, self.saved, self.pick = cal_dir, [], 0
        self.proof, self.proof_on, self.entering = ProofPanel(), False, None  # T shows the proof panel, U cycles the view, B enters a baseline
        self.delays, self.syncrun, self.gap = Delays(), None, (float('nan'), 0)  # Z: clap sync; delays are applied by the LiveFeed that pairs the frames
        self.feed_on, self.mirror, self.two_hands, self.pair_status = True, False, False, ""  # V: thumbnails, M: mirror, pair_status: multi-instance pairing state
        self.bg_state: dict[str, dict] = {}  # tag -> {n_inliers, inlier_ratio, ok, fallback, reasons} from WP7.26b BackgroundMatcher
        self.bg_pts: dict[str, np.ndarray] = {}  # tag -> (M, 2) normalised [0, 1] matched static background keypoints
        self.bg_local_pts: dict[str, np.ndarray] = {}  # tag -> (L, 2) normalised [0, 1] all local detected background keypoints
        self.bg_points3d: np.ndarray | None = None  # (M, 3) triangulated static background points in world coordinates
        self.fused_extra: list = []  # additional concurrently fused 3D skeletons: (pts (N, 3), edges) tuples
        self.graph_modes = (("hand21",), ("hand21", "face10"), ("hand21", "mp_pose33"), ("hand21", "mp_pose33", "face10"))
        self.graph_idx = 0
        self.refresh_saved()

    @property
    def graphs(self) -> tuple[str, ...]:
        return self.graph_modes[self.graph_idx]

    def cycle_graphs(self) -> tuple[str, ...]:
        self.graph_idx = (self.graph_idx + 1) % len(self.graph_modes)
        return self.graphs

    def set_baseline(self, text: str) -> str:
        """'tag metres [deg]' (the tag or its number on the screen), e.g. '2:IR 0.06' or '2 0.06 0': the known distance between the first camera and that one."""
        parts = text.split()
        try:
            tag = parts[0] if parts[0] in [d.tag for d in self.devices] else self.devices[int(parts[0]) - 1].tag
            m = float(parts[1])
            ang = float(parts[2]) if len(parts) > 2 else None
            if m <= 0:
                raise ValueError
        except (ValueError, IndexError):
            self.message = "baseline: type 'camera metres [degrees]', e.g. '2 0.06 0'"
            return self.message
        self.proof.baseline_in = (tag, m, ang)
        if hasattr(self.cal, "set_known_baseline"):
            direction = {0.0: (1.0, 0.0, 0.0), 180.0: (-1.0, 0.0, 0.0)}.get(ang)  # only sideways baselines have a direction without a sign ambiguity
            self.cal.set_known_baseline(tag, m, direction)
        self.proof.bones.reset(); self.proof.unc.reset(); self.proof.reproj.reset()  # samples from before the baseline are in another unit
        self.proof_on = True
        self.message = f"baseline to {tag}: {m:.3f} m" + ("" if ang is None else f" at {ang:.0f} deg")
        return self.message

    def refresh_saved(self) -> None:
        matcher = getattr(self.cal, "identity_matches", None)
        self.saved = list_saved(self.cal_dir, self.devices, matcher)
        self.pick = min(self.pick, max(len(self.saved) - 1, 0))

    def toggle_sync(self, feed=None) -> str:
        """Z: start a clap sync over the toggled cameras (clap three times), or cancel a running one. Audio stays in memory until `finish`."""
        if self.syncrun is not None:
            self.syncrun.close()
            self.syncrun = None
            if feed is not None:
                feed.syncrun = None
            self.message = "sync cancelled"
            return self.message
        cams = [d for d in self.devices if d.tag in self.on]
        if len(cams) < 2:
            self.message = "sync needs two cameras toggled on"
            return self.message
        self.syncrun = SYNC_FACTORY(cams, feed.t0 if feed is not None else time.perf_counter())
        if feed is not None:
            feed.syncrun = self.syncrun
        self.message = self.syncrun.status()
        return self.message

    def sync_tick(self, feed=None) -> None:
        run = self.syncrun
        if not run.ready():
            self.message = run.status()
            return
        self.message = run.finish()
        d = Delays.from_report(run.report, ref=self.on[0] if self.on else None)
        for tgt in (self.delays, feed.delays if feed is not None else None):
            if tgt is not None:
                tgt.__dict__.update(d.__dict__)
        self.syncrun = None
        if feed is not None:
            feed.syncrun = None

    def move_pick(self, d: int) -> None:
        if self.saved:
            self.pick = (self.pick + d) % len(self.saved)

    def save_now(self) -> str:
        if not hasattr(self.cal, "save"):
            self.message = "this calibrator cannot save"
            return self.message
        dp = getattr(self.cal, "default_path", None)
        path = dp(self.cal_dir) if dp else Path(self.cal_dir) / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            written = self.cal.save(str(path))
        except (ValueError, OSError) as e:
            self.message = f"cannot save: {e}"
            return self.message
        save_delays(written or path, self.delays)
        self.message = f"saved {written or path}"
        self.refresh_saved()
        return self.message

    def load_picked(self) -> str:
        """Load the picked saved calibration and keep refining it: its cameras are switched on."""
        if not self.saved or not hasattr(self.cal, "load"):
            self.message = "nothing to load"
            return self.message
        item = self.saved[self.pick]
        if not item["match"]:
            self.message = "does not fit the detected cameras"
            return self.message
        try:
            self.cal.load(item["path"])
        except (ValueError, OSError, KeyError) as e:
            self.message = f"cannot load: {e}"
            return self.message
        want = getattr(self.cal, "on", None)
        for k, d in enumerate(self.devices):
            if (d.tag in want) if want is not None else (d.tag in item["cameras"] or d.name in item["cameras"]):
                if d.tag not in self.on:
                    self.toggle(k)
        d = load_delays(item['path'])
        if d is not None:
            self.delays.__dict__.update(d.__dict__)
        self.message = f"loaded {item['path']}"
        return self.message

    def start_fresh(self) -> str:
        for k, d in enumerate(self.devices):
            if d.tag in self.on:
                self.toggle(k)
        for tag in list(getattr(self.cal, "on", [])):
            self.cal.remove(tag)
        self.message = "started fresh: toggle cameras to calibrate"
        return self.message

    def drift(self) -> str:
        """The 'moved?' warning from the calibrator's `drift_check()` (text or None), else empty."""
        f = getattr(self.cal, "drift_check", None)
        r = f() if f else None
        r = r if isinstance(r, str) else (str(_get(r, "message", r)) if r else "")
        return "" if r in ("", "ok") else r

    def toggle(self, k: int) -> None:
        if not 0 <= k < len(self.devices):
            return
        tag = self.devices[k].tag
        if tag in self.on:
            self.on.remove(tag)
            self.cal.remove(tag)
            self.shown.pop(tag, None)
            self.message = ""
            if self.on_toggle:
                self.on_toggle(self.devices[k], False)
        else:
            err = self.on_toggle(self.devices[k], True) if self.on_toggle else ""
            if err:
                self.message = f"{tag}: {err}"
                return
            self.on.append(tag)
            self.cal.add(tag)

    def toggle_layout(self) -> None:
        self.layout_kind = LAYOUTS[(LAYOUTS.index(self.layout_kind) + 1) % len(LAYOUTS)]

    def targets(self):
        """tag -> (centre, R, state or None): estimated pose for a calibrated camera, the placeholder for the rest."""
        place = np.asarray(self.cal.layout(self.layout_kind, len(self.devices)), float)
        st = self.cal.state()
        out = {}
        for k, d in enumerate(self.devices):
            s = st.get(d.tag)
            p = pose_of(s) if s is not None else None
            c, R = p if p is not None else (place[k], look_at(place[k]))
            out[d.tag] = (c, R, s)
        return out

    def step(self, dt: float) -> dict:
        """Ease every shown frustum toward its target; returns the targets."""
        tg = self.targets()
        a = 1 - np.exp(-dt / SMOOTH_S)
        for tag, (c, R, _) in tg.items():
            if tag not in self.shown:
                self.shown[tag] = (c.copy(), R.copy())
            c0, R0 = self.shown[tag]
            self.shown[tag] = (c0 + a * (c - c0), R0 + a * (R - R0))
        return tg

    def chosen(self) -> list[int]:
        return [d.index for d in self.devices if d.tag in self.on]

    def bg_text(self, label) -> tuple[str, bool] | None:
        """(line, ok) for the background features of the camera on this row, None for the reference or when nothing was tried."""
        st = self.bg_state.get(label.split()[0])
        if not st:
            return None
        if st.get("ok"):
            return f"   bg: {st['n_inliers']} matches ({100 * st['inlier_ratio']:.0f} % inliers), used", True
        why = "; ".join(st.get("reasons") or ["no background match"]).replace("too few background features", "few features")
        return "   bg: hand only - " + why, False

    def why(self, label, tg) -> list[str]:
        """The calibrator's reasons for the device whose row label starts with its tag."""
        tag = label.split()[0]
        s = tg[tag][2] if tag in self.on and tag in tg else None
        r = _get(s, "reasons") if s is not None else None
        return [str(x) for x in (r or [])]

    def rows(self, tg=None) -> list[tuple[str, str, tuple, str]]:
        """(label, verdict, colour, detail) per device for the side panel."""
        tg = tg or self.targets()
        rows = []
        for d in self.devices:
            s = tg[d.tag][2] if d.tag in self.on else None
            v = _get(s, "verdict", "uncalibrated") if s is not None else "off"
            sd, rp, nm = (_get(s, "rotation_sd_deg"), _get(s, "reproj_px"), _get(s, "n_matches")) if s is not None else (None, None, None)
            f = lambda x, u: "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1f}{u}"
            detail = "" if s is None else f"rot ±{f(sd, '°')}  reproj {f(rp, ' px')}  n {nm if nm is not None else '-'}"
            rows.append((f"{d.tag} {d.name}".strip(), v, VERDICT_COLOUR.get(v, T.DIM), detail))
        return rows


FEED_RECTS: list = []  # screen rects that showed a camera frame in the last draw: the UI driver blanks them (a camera frame is never saved)
THUMB_W = 192  # width of a kept frame (in memory, screen only)


def draw_feed(pg, surf, rect, frame, pts=None, ok=None, mirror=False, font=None, label="", conf_colour=None, bg_pts=None, extra_hands=(), bg_local_pts=None) -> None:
    """A camera thumbnail in `rect` with the detected hand skeleton(s) and static background features on it (normalised [0, 1]
    coordinates). Local features (`bg_local_pts`) are drawn faintly; shared cross-camera matches (`bg_pts`) are highlighted with
    pair-matched colours. `frame` is an RGB uint8 array (h, w, 3) or None; it is only blitted, never stored."""
    from .graph import HAND21

    rect = pg.Rect(rect)
    pg.draw.rect(surf, T.PANEL, rect)
    if frame is not None:
        img = pg.surfarray.make_surface(np.ascontiguousarray(np.asarray(frame, np.uint8).swapaxes(0, 1)))
        img = pg.transform.smoothscale(img, rect.size)
        surf.blit(pg.transform.flip(img, True, False) if mirror else img, rect)
        FEED_RECTS.append(rect.copy())
    elif font is not None:
        surf.blit(font.render("no frame", True, T.DIM), (rect.x + 6, rect.y + 6))
    old = surf.get_clip()
    surf.set_clip(rect.clip(old))
    if bg_local_pts is not None and len(bg_local_pts):
        L = np.asarray(bg_local_pts, float)
        L = L[np.isfinite(L).all(1)]
        if len(L):
            if mirror:
                L = np.stack([1 - L[:, 0], L[:, 1]], 1)
            L = np.stack([rect.x + L[:, 0] * rect.w, rect.y + L[:, 1] * rect.h], 1).astype(int)
            for x, y in L:
                pg.draw.circle(surf, T.MIST, (int(x), int(y)), 1)
    if bg_pts is not None and len(bg_pts):
        B = np.asarray(bg_pts, float)
        fin = np.isfinite(B).all(1)
        B = B[fin]
        if len(B):
            if mirror:
                B = np.stack([1 - B[:, 0], B[:, 1]], 1)
            B = np.stack([rect.x + B[:, 0] * rect.w, rect.y + B[:, 1] * rect.h], 1).astype(int)
            pair_cols = (T.GOLD, T.SAGE, T.ACCENT, T.CLAY, (120, 215, 225))
            for k, (x, y) in enumerate(B):
                pg.draw.circle(surf, T.BG, (int(x), int(y)), 4)
                pg.draw.circle(surf, pair_cols[k % len(pair_cols)], (int(x), int(y)), 2)
    hands = ([] if pts is None or ok is None else [(pts, ok, HAND21.edges, conf_colour or T.ACCENT)]) + [
        (item[0], item[1], item[2] if len(item) > 2 else HAND21.edges, item[3] if len(item) > 3 else (conf_colour or T.ACCENT))
        for item in extra_hands
    ]
    for h_pts, h_ok, h_edges, col in hands:
        if h_pts is None or h_ok is None or len(h_pts) != len(h_ok):
            continue
        P = np.nan_to_num(np.asarray(h_pts, float))
        if mirror:
            P = np.stack([1 - P[:, 0], P[:, 1]], 1)
        P = np.stack([rect.x + P[:, 0] * rect.w, rect.y + P[:, 1] * rect.h], 1)
        for i, j in h_edges:
            if h_ok[i] and h_ok[j]:
                pg.draw.line(surf, col, P[i], P[j], 2)
        for i in np.flatnonzero(h_ok):
            pg.draw.circle(surf, T.GOLD, P[i].astype(int), 3)
    surf.set_clip(old)
    pg.draw.rect(surf, T.BARK, rect, 1)
    if font is not None and label:
        surf.blit(font.render(label, True, T.TEXT), (rect.x + 4, rect.bottom - 18))


def feed_worker_class():
    """The capture worker class that also keeps a small frame for the screen: `sources.CameraWorker` as it is when it already has
    `latest_frame`, else a subclass whose reader thread keeps a THUMB_W-wide RGB copy of the newest frame in memory (never written anywhere)."""
    from . import sources

    base = sources.CameraWorker
    if hasattr(base, "latest_frame"):
        return base

    class FeedWorker(base):
        def _run(self):
            import cv2

            prev, self._thumb = None, None
            while not self._stop:
                ok, img = self._cap.read()
                if not ok:
                    break
                t = time.perf_counter() - self.t0
                self.mean = float(img[::16, ::16].mean()) / 255.0
                h, w = img.shape[:2]
                small = cv2.resize(img, (THUMB_W, max(1, THUMB_W * h // max(w, 1))))
                self._thumb = small[..., None].repeat(3, 2) if small.ndim == 2 else small[..., ::-1].copy()
                hfs = self._det.detect_all(img, t)
                if prev is not None:
                    self.fps = 0.9 * self.fps + 0.1 / max(t - prev, 1e-3)
                prev = t
                with self._lock:
                    self._last = (self._last[0] + 1, t, hfs)

        def latest_frame(self):
            return getattr(self, "_thumb", None)

    return FeedWorker


def HAND21_EDGES():
    from .graph import HAND21

    return HAND21.edges


def draw_scene(pg, surf, rect, orbit, devices, tg, shown, on, font, skeleton=None, rays=(), bars=None, bg_points=None, extra_skeletons=()) -> None:
    """The 3D scene into `rect` of `surf` (pure draw, no events): floor, the world origin, a frustum per device (estimated pose, or its
    placeholder when off or uncalibrated; colour = verdict), and optionally
      skeleton = (points (N, 3) with NaN for missing, edges): the fused 3D skeleton;
      bars = (N,) depth SD (scene units) drawn as a bar along the reference camera's axis (world z); rays = [(origin (3,), end (3,), colour)]."""
    rect = pg.Rect(rect)
    prev = surf.get_clip()
    surf.set_clip(rect)
    size, off = (rect.w, rect.h), np.array([rect.x, rect.y], float)
    proj = lambda P: orbit.project(P, size) + off
    for g in np.linspace(-2, 2, 9):
        for a, b in (((g, 0, -2), (g, 0, 2)), ((-2, 0, g), (2, 0, g))):
            p = proj(np.array([a, b]))
            if not np.isnan(p).any():
                pg.draw.line(surf, T.FAINT, p[0], p[1], 1)
    o = proj(np.zeros((1, 3)))[0]
    pg.draw.circle(surf, T.MIST, o.astype(int), 7, 2)
    surf.blit(font.render("hand", True, T.MIST), (o[0] + 10, o[1] - 6))
    for d in devices:
        c, R, s = tg[d.tag][0], tg[d.tag][1], tg[d.tag][2]
        c, R = shown.get(d.tag, (c, R))
        is_on = d.tag in on
        verdict = _get(s, "verdict", "uncalibrated") if (is_on and s is not None) else "off"
        col = VERDICT_COLOUR.get(verdict, T.DIM)
        for a, b in frustum_segments(c, R):
            p = proj(np.array([a, b]))
            if not np.isnan(p).any():
                pg.draw.line(surf, col, p[0], p[1], 3 if is_on else 1)
        pc = proj(np.asarray(c)[None])[0]
        if not np.isnan(pc).any():
            surf.blit(font.render(d.tag, True, col), (pc[0] + 6, pc[1] - 14))
    for a, b, col in rays:
        p = proj(np.array([a, b]))
        if not np.isnan(p).any():
            pg.draw.line(surf, col, p[0], p[1], 1)
    if bg_points is not None and len(bg_points):
        B = proj(np.asarray(bg_points, float))
        good = np.isfinite(B).all(1)
        for p in B[good]:
            pg.draw.circle(surf, T.MIST, p.astype(int), 2)
    skels = ([] if skeleton is None else [skeleton]) + list(extra_skeletons)
    for idx_s, (pts, edges) in enumerate(skels):
        P = proj(np.nan_to_num(pts, nan=0.0))
        bad = np.isnan(pts).any(1) | np.isnan(P).any(1)
        ecol = T.SAGE if idx_s == 0 else T.ACCENT
        for i, j in edges:
            if not (bad[i] or bad[j]):
                pg.draw.line(surf, ecol, P[i], P[j], 2)
        for k in np.flatnonzero(~bad):
            pg.draw.circle(surf, T.GOLD, P[k].astype(int), 3)
            if idx_s == 0 and bars is not None and np.isfinite(bars[k]):  # depth SD along the reference camera's optical axis (world z)
                q = proj((pts[k] + [0, 0, bars[k]])[None])[0]
                pg.draw.line(surf, T.ACCENT, P[k], q, 1)
    surf.set_clip(prev)


def _make_sync(cams, t0):
    """A real SyncRun on the microphones the system lists (tests replace this to feed audio themselves)."""
    import sounddevice as sd

    from .syncrun import SyncRun

    return SyncRun(cams, t0, [d["name"] for d in sd.query_devices() if d["max_input_channels"] > 0])


SYNC_FACTORY = _make_sync


def timing_lines(font, sel, width: int) -> list[str]:
    """The delay per camera and the paired gap, wrapped to `width` px (one camera per item, so three or more cameras take two lines)."""
    gap = "paired gap " + ("-" if not sel.gap[1] else f"{sel.gap[0]:.0f} ms (n={sel.gap[1]})")
    items = ["timing:"] + (sel.delays.text().split("  ") if sel.delays.active() else ["unsynced"]) + [gap]
    lines, cur = [], ""
    for it in items:
        trial = (cur + "   " + it) if cur else it
        if cur and font.size(trial)[0] > width:
            lines.append(cur)
            trial = it
        cur = trial
    return lines + [cur]


def draw(pg, surf, sel: CameraSelect, font, tg=None, thumbs=None, pane=None) -> None:
    tg = tg or sel.targets()
    surf.fill(T.BG)
    w, h = surf.get_size()
    scene = (w * 2 // 3, h)
    FEED_RECTS.clear()
    sk = (pane.fused, HAND21_EDGES()) if pane is not None and pane.fused is not None else None
    extra_sk = [
        item if isinstance(item, tuple) and len(item) == 2 else (item, HAND21_EDGES())
        for item in getattr(sel, "fused_extra", ())
    ]
    draw_scene(pg, surf, (0, 0, *scene), sel.orbit, sel.devices, tg, sel.shown, sel.on, font, skeleton=sk, rays=pane.rays if pane is not None else (), bg_points=sel.bg_points3d, extra_skeletons=extra_sk)
    if sel.feed_on and sel.on:  # a thumbnail per toggled camera along the bottom of the scene, landmarks + tracked bg features on it
        th = thumbs() if thumbs else {}
        tw = min(scene[0] // max(len(sel.on), 1) - 8, 240)
        for k, tag in enumerate(sel.on):
            item = th.get(tag, (None, None, None))
            frame, pts, ok = item[:3]
            extra = item[3] if len(item) > 3 else ()
            r = pg.Rect(8 + k * (tw + 8), scene[1] - 36 - tw * 3 // 4, tw, tw * 3 // 4)
            draw_feed(pg, surf, r, frame, pts, ok, sel.mirror, font, tag + (" (mirrored)" if sel.mirror else ""), bg_pts=sel.bg_pts.get(tag), extra_hands=extra, bg_local_pts=sel.bg_local_pts.get(tag))
    x0, y = scene[0] + 12, 16
    surf.blit(font.render(f"cameras ({sel.layout_kind})", True, T.TEXT), (x0, y))
    y += 26
    for k, (label, verdict, col, detail) in enumerate(sel.rows(tg)):
        surf.blit(font.render(f"{k + 1} [{'x' if verdict != 'off' else ' '}] {label}", True, T.TEXT if verdict != "off" else T.DIM), (x0, y))
        surf.blit(font.render(f"   {verdict}  {detail}", True, col), (x0, y + 16))
        y += 40
        why = sel.why(label, tg) if verdict in ("calibrating", "disagree") else []
        for line in why[:2]:  # what the calibrator is waiting for, one line each, cut to the panel
            txt = "   - " + line
            while font.size(txt)[0] > w - x0 - 8 and len(txt) > 8:
                txt = txt[:-2]
            surf.blit(font.render(txt + ("…" if len(txt) < len(line) + 5 else ""), True, T.DIM), (x0, y - 8))
            y += 14
        bg = sel.bg_text(label)
        if bg:  # background features (WP7.26b): the count that calibrates, or why the hand is used instead
            text, ok = bg
            full = text
            while font.size(text + ("…" if text != full else ""))[0] > w - x0 - 8 and len(text) > 8:
                text = text[:-2]
            text += "…" if text != full else ""
            surf.blit(font.render(text, True, T.SAGE if ok else T.DIM), (x0, y - 8))
            y += 14
    for line in timing_lines(font, sel, w - x0 - 8):
        surf.blit(font.render(line, True, T.TEXT if sel.delays.active() else T.CLAY), (x0, y))
        y += 18
    drift = sel.drift()
    if drift:
        surf.blit(font.render("moved? " + drift, True, T.CLAY), (x0, y))
        y += 22
    if sel.pair_status:
        col = T.SAGE if "paired" in sel.pair_status else T.CLAY
        surf.blit(font.render(sel.pair_status, True, col), (x0, y))
        y += 22
    elif sel.two_hands:
        surf.blit(font.render("2 hands: pairing undecided (move one hand)", True, T.CLAY), (x0, y))
        y += 22
    if sel.proof_on and pane is not None:
        sel.proof.draw(pg, surf, pg.Rect(x0 - 6, y, w - x0 + 2, h - 58 - y), font, pane.poses, pane.ref)
        saved = []
    else:
        saved = sel.saved[:6]
        surf.blit(font.render(f"saved calibrations ({sel.cal_dir})", True, T.TEXT), (x0, y + 4))
        y += 26
    for k, it in enumerate(saved):
        col = T.ACCENT if k == sel.pick else T.TEXT if it["match"] else T.DIM
        surf.blit(font.render(f"{'>' if k == sel.pick else ' '} {'✓' if it['match'] else '-'} {Path(it['path']).name}  {it['date']}", True, col), (x0, y))
        surf.blit(font.render(f"     {','.join(it['cameras']) or '-'}  {it['verdict']}", True, T.DIM), (x0, y + 16))
        y += 36
    if not sel.saved and not sel.proof_on:
        surf.blit(font.render("  none yet (S saves the current one)", True, T.DIM), (x0, y))
        y += 22
    if sel.message:
        surf.blit(font.render(sel.message, True, T.CLAY if "not" in sel.message or "cannot" in sel.message else T.SAGE), (x0, h - 50 if sel.proof_on else y + 6))
    if sel.entering is not None:
        surf.blit(font.render("baseline (camera metres [deg]): " + sel.entering + "_", True, T.ACCENT), (x0, h - 50))
    glabel = "+".join(g.replace("hand21", "hand").replace("mp_pose33", "pose").replace("face10", "face") for g in sel.graphs)
    foot = f"Z sync   T proof   U view   B baseline   G {glabel}   1-9 toggle   V feed {'on' if sel.feed_on else 'off'}   M mirror   L layout   drag orbit   [ ] saved   Y load   N fresh   S save   Enter use   Esc cancel"
    surf.blit(font.render(foot, True, T.DIM), (12, h - 22))


def run_camera_select(devices, calibrator=None, on_toggle=None, pump=None, size=(1100, 700), frames=None, cal_dir=CAL_DIR, thumbs=None) -> list[int]:
    """Open the screen; returns the chosen device indices on Enter, [] on Esc or when the window is closed. `pump(t)` is called every frame to feed the calibrator; `frames` caps the loop (tests)."""
    import os

    import pygame as pg

    pg.init()
    surf = pg.display.set_mode(size, pg.RESIZABLE) if frames is None or not os.environ.get("SDL_VIDEODRIVER") == "dummy" else pg.display.set_mode(size)
    pg.display.set_caption("kinetic: camera selection and calibration")
    font, clock = pg.font.Font(None, 20), pg.time.Clock()
    sel, n = CameraSelect(devices, calibrator, on_toggle, cal_dir=cal_dir), 0
    thumbs = thumbs or getattr(getattr(pump, "__self__", None), "thumbs", None)  # LiveFeed.pump brings its thumbnails along
    result = None
    feed = getattr(pump, "__self__", None)
    if feed is not None and getattr(feed, "pane", 0) is None:  # the screen computes its views (rays, uncertainty, bones) with a pane on its own state
        from .calibpane import CalibPane

        feed.pane = CalibPane(devices, calibrator, sel=sel)
    if feed is not None and hasattr(feed, "delays"):
        feed.delays = sel.delays  # one object: the screen shows what the pairing applies
    pane = getattr(feed, "pane", None)
    while result is None and (frames is None or n < frames):
        dt = clock.tick(30) / 1000
        for e in pg.event.get():
            if sel.entering is not None and e.type == pg.KEYDOWN:
                if e.key == pg.K_ESCAPE:
                    sel.entering = None
                elif e.key in (pg.K_RETURN, pg.K_KP_ENTER):
                    sel.set_baseline(sel.entering); sel.entering = None
                elif e.key == pg.K_BACKSPACE:
                    sel.entering = sel.entering[:-1]
                elif e.unicode and e.unicode.isprintable():
                    sel.entering += e.unicode
                continue
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                result = []
            elif e.type == pg.KEYDOWN and e.key in (pg.K_RETURN, pg.K_KP_ENTER):
                result = sel.chosen()
            elif e.type == pg.KEYDOWN and e.key == pg.K_l:
                sel.toggle_layout()
            elif e.type == pg.KEYDOWN and e.key == pg.K_v:
                sel.feed_on = not sel.feed_on
            elif e.type == pg.KEYDOWN and e.key == pg.K_m:
                sel.mirror = not sel.mirror
            elif e.type == pg.KEYDOWN and e.key == pg.K_t:
                sel.proof_on = not sel.proof_on
            elif e.type == pg.KEYDOWN and e.key == pg.K_u:
                sel.message = "view: " + sel.proof.cycle_view()
            elif e.type == pg.KEYDOWN and e.key == pg.K_b:
                sel.entering = ""
            elif e.type == pg.KEYDOWN and e.key == pg.K_z:
                sel.toggle_sync(feed)
            elif e.type == pg.KEYDOWN and e.key == pg.K_g:
                gs = sel.cycle_graphs()
                sel.message = "graphs: " + ", ".join(gs)
            elif e.type == pg.KEYDOWN and e.key == pg.K_k:  # optional and not advertised: the pose graph is enough, there is no checkerboard capture
                try:
                    run_checkerboard_intrinsics(sel.devices[0])
                except NotImplementedError as ex:
                    sel.message = f"cannot: {ex}"
            elif e.type == pg.KEYDOWN and e.key in (pg.K_LEFTBRACKET, pg.K_RIGHTBRACKET):
                sel.move_pick(-1 if e.key == pg.K_LEFTBRACKET else 1)
            elif e.type == pg.KEYDOWN and e.key == pg.K_y:
                sel.load_picked()
            elif e.type == pg.KEYDOWN and e.key == pg.K_n:
                sel.start_fresh()
            elif e.type == pg.KEYDOWN and e.key == pg.K_s:
                sel.save_now()
            elif e.type == pg.KEYDOWN and e.key == pg.K_p:
                sel.message = f"saved calibrations: {Path(sel.cal_dir).resolve()}"
            elif e.type == pg.KEYDOWN and pg.K_1 <= e.key <= pg.K_9:
                sel.toggle(e.key - pg.K_1)
            elif e.type == pg.MOUSEMOTION and e.buttons[0]:
                sel.orbit.drag(*e.rel)
        if pump:
            pump(time.perf_counter())
        if sel.syncrun is not None:
            sel.sync_tick(feed)
        if feed is not None:
            sel.two_hands = bool(getattr(feed, "two_hands", False))
            sel.pair_status = str(getattr(feed, "pair_status", ""))
            sel.bg_state = dict(getattr(feed, "bg_state", {}))
            sel.bg_pts = dict(getattr(feed, "bg_pts", {}))
            sel.bg_local_pts = dict(getattr(feed, "bg_local_pts", {}))
            sel.bg_points3d = getattr(feed, "bg_points3d", None)
            sel.fused_extra = list(getattr(feed, "fused_extra", ()))
            for wk in getattr(feed, "workers", {}).values():
                if hasattr(wk, "want_thumb"):
                    wk.want_thumb = sel.feed_on
                if hasattr(wk, "graphs"):
                    wk.graphs = sel.graphs
            if feed.pairer is not None:
                sel.gap = pair_gap(feed.pairer.skew)
        tg = sel.step(dt)
        draw(pg, surf, sel, font, tg, thumbs, pane)
        pg.display.flip()
        n += 1
    if sel.on and hasattr(sel.cal, "save"):  # auto-save on exit, so the next start can keep refining
        sel.save_now()
    pg.quit()
    return result if result is not None else sel.chosen()


class LiveFeed:
    """`on_toggle` hook for `CameraSelect` and a pump: opens a CameraWorker per toggled camera and feeds its hand landmarks to the calibrator."""

    def __init__(self, calibrator, to_ref=None, tol=0.04, pane=None):
        """`to_ref(tag, t)` maps a camera's app-clock stamp to the reference clock (e.g. `SyncResult.to_ref`); `pane` (a CalibPane) also gets each paired set."""
        self.cal, self.workers, self.t0, self.seq, self.to_ref, self.tol, self.pane = calibrator, {}, time.perf_counter(), {}, to_ref, tol, pane
        self.delays = Delays()
        self.to_ref = to_ref or (lambda tag, t: self.delays.to_ref(tag, t))
        self.syncrun = None  # a SyncRun while Z is active: it is given every hand the workers produce
        self.pairer, self.last, self.two_hands = None, {}, set()  # last: tag -> (pts, ok); two_hands: tags currently seeing >1 hand
        self.track_pairer, self.pair_status = None, ""  # persistent cross-camera TrackPairer + human-readable status for C screen
        self.unified = None  # UnifiedStream for non-hand pose graphs (mp_pose33, face10) + gated MultiFuser3D
        self._graph_fused: list = []  # latest fused 3D (pts, edges) tuples for non-hand pose graphs
        self.bg_matcher, self.bg_state, self._bg_last_t = None, {}, -1e9  # WP7.26b static background feature state per non-ref camera
        self.bg_pts: dict[str, np.ndarray] = {}  # tag -> (M, 2) normalised [0, 1] inlier background keypoints for thumbnail display
        self.bg_local_pts: dict[str, np.ndarray] = {}  # tag -> (L, 2) normalised [0, 1] local detected background keypoints
        self.bg_points3d: np.ndarray | None = None  # (M, 3) triangulated static background points for 3D scene display
        self.fused_extra: list[np.ndarray] = []  # additional concurrently fused 3D skeletons for the current frame
        self.bg_interval_s = 1.0  # run background feature extraction at ~1 Hz while calibrating, never 30 Hz
        self._last_boxes: dict[str, list[tuple[float, float, float, float]]] = {}  # normalised [0,1] hand boxes to mask out
        self._last_extra: dict[str, list] = {}  # tag -> [(pts, ok), ...] additional detected hands beyond the first

    def thumbs(self) -> dict:
        """{tag: (frame RGB or None, landmarks or None, ok or None, extra_hands)} for the screen: the frame is in memory only and is only drawn."""
        out = {}
        for tag, wk in self.workers.items():
            f = getattr(wk, "latest_frame", None)
            pts, ok = self.last.get(tag, (None, None))
            out[tag] = (f() if f else None, pts, ok, self._last_extra.get(tag, ()))
        return out

    def _pairer(self):
        from .calibpane import Pairer

        tags = list(self.workers)
        if self.pairer is None or set(self.pairer.tags) != set(tags):
            ref = self.pairer.ref if self.pairer and self.pairer.ref in tags else tags[0]
            self.pairer = Pairer(tags, ref, self.tol, to_ref=self.to_ref)
        return self.pairer

    def on_toggle(self, dev, on: bool) -> str:
        if on:
            try:
                wk = feed_worker_class()(dev, self.t0)
                if hasattr(wk, "want_bg_frame"):
                    wk.want_bg_frame = True
                if hasattr(wk, "want_thumb"):
                    wk.want_thumb = True
                self.workers[dev.tag] = wk
            except Exception as e:  # busy or missing device
                return f"cannot open ({e})"
        else:
            self.workers.pop(dev.tag).close() if dev.tag in self.workers else None
            self.two_hands.discard(dev.tag)
        return ""

    def _track_pairer(self, ref: str):
        from .assoc3d import TrackPairer
        from .graph import HAND21

        if self.track_pairer is None or self.track_pairer.ref != ref:
            self.track_pairer = TrackPairer(ref=ref, edges=HAND21.edges)
        return self.track_pairer

    def _unified(self, ref: str):
        from .assoc3d import UnifiedStream
        from .graph import EDGE_SIGMA, FACE10, MP_POSE33

        if self.unified is None or self.unified.ref != ref:
            sizes = dict(getattr(self.cal, "size", {}))
            self.unified = UnifiedStream(ref=ref, cal=self.cal, sizes=sizes)
            for sk in (MP_POSE33, FACE10):
                self.unified.register(sk, edge_sigma=EDGE_SIGMA[sk.name])
        return self.unified

    def _rough_cams(self) -> tuple[dict, dict]:
        """Return `(cams, sizes)` for cameras that already have a rough pose (`verdict != 'calibrating'`)."""
        if not hasattr(self.cal, "state"):
            return {}, {}
        from .fuse3d import Camera3D

        st = self.cal.state()
        cams, sizes = {}, {}
        for tag, s in st.items():
            pose = _get(s, "pose")
            verdict = _get(s, "verdict")
            if pose is not None and verdict not in (None, "uncalibrated", "calibrating"):
                w = float(2 * pose.K[0, 2]) if getattr(pose, "K", None) is not None else 640.0
                h = float(2 * pose.K[1, 2]) if getattr(pose, "K", None) is not None else 480.0
                cams[tag] = Camera3D(pose)
                sizes[tag] = (w, h)
        return cams, sizes

    def _step_background(self, t: float, ref: str) -> None:
        """Periodically (~1 Hz) extract & match static background features across RGB camera pairs (WP7.26b, in-memory only)."""
        if not hasattr(self.cal, "add_background_matches") or not hasattr(self.cal, "K_of"):
            return
        if t - self._bg_last_t < self.bg_interval_s or ref not in self.workers or len(self.workers) < 2:
            return
        self._bg_last_t = t
        st = self.cal.state() if hasattr(self.cal, "state") else {}
        others = [tag for tag in self.workers if tag != ref and _get(st.get(tag), "verdict") != "agree"]
        if not others:
            for wk in self.workers.values():
                if hasattr(wk, "want_bg_frame"):
                    wk.want_bg_frame = False
            return
        for tag in [ref, *others]:
            wk = self.workers[tag]
            if hasattr(wk, "want_bg_frame"):
                wk.want_bg_frame = True
        if self.bg_matcher is None:
            from .bgfeatures import BackgroundMatcher

            self.bg_matcher = BackgroundMatcher()

        def _extract_for(tag: str):
            wk = self.workers[tag]
            f_fn = getattr(wk, "latest_bg_frame", None) or getattr(wk, "latest_frame", None)
            frame = f_fn() if f_fn else None
            if frame is None:
                return None, None, None
            h, w = frame.shape[:2]
            boxes = [(x0 * w, y0 * h, x1 * w, y1 * h) for x0, y0, x1, y1 in self._last_boxes.get(tag, ())]
            feat = self.bg_matcher.extract(frame, boxes=boxes)
            if feat is not None and len(feat.uv):
                lstep = max(len(feat.uv) // 250, 1)
                self.bg_local_pts[tag] = np.asarray(feat.uv[::lstep], float) / np.array(feat.size, float)
            else:
                self.bg_local_pts.pop(tag, None)
            cal_w, cal_h = getattr(self.cal, "size", {}).get(tag, (w, h))
            sx, sy = float(w) / float(cal_w), float(h) / float(cal_h)
            K = np.asarray(self.cal.K_of(tag), float).copy()
            K[0] *= sx
            K[1] *= sy
            return feat, K, (float(cal_w) / float(w), float(cal_h) / float(h))

        f_ref, K_ref, sc_ref = _extract_for(ref)
        for tag in others:
            f_cam, K_cam, sc_cam = _extract_for(tag)
            if f_ref is None or f_cam is None:
                self.bg_state[tag] = {
                    "n_inliers": 0,
                    "inlier_ratio": 0.0,
                    "ok": False,
                    "fallback": True,
                    "reasons": ["a camera is grey/IR or has no frame"],
                }
                continue
            m = self.bg_matcher.match(f_ref, f_cam, K_ref, K_cam)
            self.bg_state[tag] = {
                "n_inliers": int(m.n_inliers),
                "inlier_ratio": float(m.inlier_ratio),
                "ok": bool(m.ok),
                "fallback": bool(not m.ok),
                "reasons": list(m.reasons),
            }
            if m.ok:
                uv_r = m.uv_a * np.array(sc_ref, float)
                uv_c = m.uv_b * np.array(sc_cam, float)
                self.cal.add_background_matches(ref, tag, uv_r, uv_c)
                # Store normalised inlier keypoints (capped to 200) for thumbnail overlay
                step_i = max(len(m.uv_a) // 200, 1)
                self.bg_pts[ref] = np.asarray(m.uv_a[::step_i], float) / np.array(f_ref.size, float)
                self.bg_pts[tag] = np.asarray(m.uv_b[::step_i], float) / np.array(f_cam.size, float)
                # Triangulate matched static background points into the 3D scene once poses exist
                st_now = self.cal.state() if hasattr(self.cal, "state") else {}
                p_ref = _get(st_now.get(ref), "pose")
                p_cam = _get(st_now.get(tag), "pose")
                if p_ref is not None and p_cam is not None:
                    from .camgeom import normalise, triangulate

                    X = triangulate(p_ref.P, p_cam.P, normalise(uv_r[::step_i], p_ref.K), normalise(uv_c[::step_i], p_cam.K))
                    zr = (X @ p_ref.R.T + p_ref.t)[:, 2]
                    zc = (X @ p_cam.R.T + p_cam.t)[:, 2]
                    good = np.isfinite(X).all(1) & (zr > 0.05) & (zc > 0.05) & (np.linalg.norm(X, axis=1) < 20.0)
                    if good.any():
                        self.bg_points3d = X[good]
            else:
                self.bg_pts.pop(tag, None)

    def pump(self, t: float) -> None:
        """New hands and active non-hand pose graphs from every worker are paired and associated across cameras."""
        from .calibpane import Obs
        from .graph import HAND21, SKELETONS

        if not self.workers:
            return
        pr = self._pairer()
        graph_dets: dict[str, dict[str, list]] = {}
        graph_t: float | None = None
        g_cols = {"mp_pose33": T.SAGE, "face10": T.GOLD}
        for tag, wk in self.workers.items():
            seq, tt, hands = wk.latest()
            if seq == self.seq.get(tag):
                continue
            self.seq[tag] = seq
            if self.syncrun is not None:
                self.syncrun.feed_hands(tag, tt, [x.img for x in hands if x.img is not None])
            valid = [x for x in hands if x.lm is not None and x.img is not None]
            if len(valid) > 1:
                self.two_hands.add(tag)
            else:
                self.two_hands.discard(tag)
            obs_list = [Obs(np.asarray(h.img, float), np.ones(len(h.img), bool), float(h.score), float(h.latency_ms)) for h in valid]
            self.last[tag] = (obs_list[0].pts, obs_list[0].ok) if obs_list else (None, None)
            extra = [(o.pts, o.ok, HAND21.edges, T.ACCENT) for o in obs_list[1:]]
            boxes = [
                (float(np.nanmin(o.pts[:, 0])), float(np.nanmin(o.pts[:, 1])), float(np.nanmax(o.pts[:, 0])), float(np.nanmax(o.pts[:, 1])))
                for o in obs_list if np.isfinite(o.pts).any()
            ]
            # Optional non-hand pose graphs (mp_pose33, face10) from CameraWorker.latest_graphs()
            lg_fn = getattr(wk, "latest_graphs", None)
            if lg_fn is not None:
                _, gt, gmap = lg_fn()
                if gmap:
                    graph_t = gt if graph_t is None else max(graph_t, gt)
                    for gname, gitems in gmap.items():
                        sk = SKELETONS.get(gname)
                        if sk is None or not gitems:
                            continue
                        col = g_cols.get(gname, T.SAGE)
                        for gpts, gok, gscore in gitems:
                            extra.append((gpts, gok, sk.edges, col))
                            if np.isfinite(gpts).any():
                                boxes.append((float(np.nanmin(gpts[:, 0])), float(np.nanmin(gpts[:, 1])), float(np.nanmax(gpts[:, 0])), float(np.nanmax(gpts[:, 1]))))
                            graph_dets.setdefault(gname, {}).setdefault(tag, []).append((gpts, gok, (gpts, gok)))
            self._last_extra[tag] = extra
            self._last_boxes[tag] = boxes
            pr.push(tag, tt, obs_list)
        self._step_background(t, pr.ref)

        if graph_dets:
            us = self._unified(pr.ref)
            ustep = us.update(graph_t if graph_t is not None else t, graph_dets, sizes=getattr(self.cal, "size", None))
            gf = []
            for gname, tmap in ustep.tracks.items():
                sk = SKELETONS.get(gname)
                if sk is None:
                    continue
                for post in tmap.values():
                    if post is not None and np.isfinite(post.mean).any():
                        gf.append((post.mean.copy(), sk.edges))
            self._graph_fused = gf
        else:
            self._graph_fused = []

        tp = self._track_pairer(pr.ref)
        hand_extra = []
        for tr, got in pr.pairs(float(self.to_ref(pr.ref, time.perf_counter() - self.t0)) if self.to_ref else time.perf_counter() - self.t0):
            dets = {tag: [(o.pts, o.ok, o) for o in (lst or [])] for tag, lst in got.items()}
            cams, sizes = self._rough_cams()
            step = tp.update(tr, dets, cams=cams if len(cams) >= 2 else None, sizes=sizes)
            multi = any(len(lst or []) > 1 for lst in got.values())
            if not multi:
                self.pair_status = ""
            elif step.status == "undecided":
                self.pair_status = "2 hands: pairing undecided (move one hand)"
            elif step.status == "revised":
                self.pair_status = f"2 hands: paired ({step.source}, revised)"
            else:
                self.pair_status = f"2 hands: paired ({step.source})"
            if step.revised and hasattr(self.cal, "reset"):
                self.cal.reset()
            cur_fused = []
            for ft, frame_obs in step.frames:
                if self.pane is not None:
                    self.pane.feed(ft, frame_obs)
                    if ft == tr and self.pane.fused is not None:
                        cur_fused.append((self.pane.fused.copy(), HAND21.edges))
                else:
                    have = {tag: (o.pts, o.ok) for tag, o in frame_obs.items() if o is not None}
                    if have:
                        self.cal.update(ft, have)
            hand_extra = cur_fused[:-1] if len(cur_fused) > 1 else []
        self.fused_extra = hand_extra + self._graph_fused

    def close(self):
        for wk in self.workers.values():
            wk.close()
        self.workers = {}


def frame_size(index: int, default=(640, 480)) -> tuple[int, int]:
    """The device's capture size from its properties (no frame is read); the default when it cannot be opened."""
    import cv2

    cap = cv2.VideoCapture(index)
    try:
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    return (w, h) if w > 0 and h > 0 else default


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--demo", action="store_true", help="synthetic cameras and a fake calibrator: no hardware")
    a = ap.parse_args(argv)
    from .sources import Cam

    if a.demo:
        devs = [Cam(0, "Integrated Camera", False), Cam(2, "Integrated Camera", True), Cam(4, "Logitech C930e", False)]
        print(run_camera_select(devs))
        return
    from . import cameras

    devs = [Cam(d.index, d.name, d.grey) for d in cameras.list_devices()]
    cal = CairnCalibrator(devs, sizes={d.tag: frame_size(d.index) for d in devs})
    feed = LiveFeed(cal)
    try:
        print(run_camera_select(devs, cal, feed.on_toggle, feed.pump))
    finally:
        feed.close()


if __name__ == "__main__":
    main()
