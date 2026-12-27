"""Live input switching: which source (hand, pose, face) and which cameras drive the app, changed while it runs.

`SwitchInput` is the one object the app holds as `inp`; it forwards everything to the current inner input and swaps it for a new one
(built by a factory) on `switch(...)`. `MultiCamHandInput` runs one capture+detector worker per camera (landmarks only, nothing is
saved) and, once per tick, combines the cameras' hand points. A camera counts as `ok` only with a NEW detection this tick (a dropout
or a repeated stale frame is not ok), the contract of the fusion code. The cameras are combined by one joint estimate
(`fuse_joint.JointFuser`: each camera a noisy observation of the same latent hand points; the slider is a trust ratio of their
noises), with the IR -> RGB map fitted online (`fuse_online.OnlineMapping`) once enough paired points are seen."""

import itertools
import threading
import time
from dataclasses import dataclass

import numpy as np

from .calib3d import project_to_plane
from .fist import FistTracker, person_hand
from .fuse_joint import Camera, JointFuser, trust_from_blend
from .fuse_online import OnlineMapping
from .fusionview import FusionView
from .hand import HandFrame
from .hand_input import HandInput

SOURCES = ("hand", "pose", "face")
MAX_CAMERAS = 2


@dataclass(frozen=True)
class Cam:
    index: int
    name: str = ""
    grey: bool = False

    @property
    def tag(self) -> str:
        return f"{self.index}:{'IR' if self.grey else 'RGB'}"


def subsets(devs, k: int = MAX_CAMERAS) -> list[tuple[Cam, ...]]:
    """Every selectable set of one or two cameras, RGB before IR inside a set: the choices of the `cameras` panel row."""
    out = []
    for n in range(1, min(k, len(devs)) + 1):
        out += [tuple(sorted(c, key=lambda d: (d.grey, d.index))) for c in itertools.combinations(devs, n)]
    return out


def label(cams) -> str:
    return "+".join(c.tag for c in cams)


def pointer_hand(hfs, fist, mirrored=False):
    """The hand that steers: the best-scoring one that is not a fist (any seen hand if all are fists), None without hands."""
    seen = [h for h in hfs if h.lm is not None]
    closed = {"Left": fist.left, "Right": fist.right}
    pool = [h for h in seen if not closed.get(person_hand(h.raw_handedness, mirrored), False)] or seen
    return max(pool, key=lambda h: h.score) if pool else None


class DelaysAligner:
    """Aligner for saved per-camera delays (`calibsync.Delays`, from the C screen's clap sync): every stamp is mapped to the reference camera's timeline,
    and `read` interpolates each camera at one instant, exactly like `syncalign.Aligner` does for a live :sync."""

    def __init__(self, delays, tags, keep_s: float = 1.0):
        from .fuse_online import Delay

        self.delays, self.tags = delays, list(tags)
        self.buf = {t: Delay(0.0, max_gap=0.15, keep_s=keep_s) for t in self.tags}

    def push(self, tag, t: float, x) -> float:
        ts = float(self.delays.to_ref(tag, t))
        self.buf[tag].push(ts, x)
        return ts

    def read(self, t_common: float) -> dict:
        return {tag: self.buf[tag].at(t_common) for tag in self.tags}


class CameraWorker:
    """One camera and one hand detector in a thread; `latest()` is (sequence number, time, hands). Landmarks only."""

    def __init__(self, cam: Cam, t0: float, max_people: int = 2):
        import cv2

        cv2.setNumThreads(1)
        from .hand import MediaPipeHand

        self.max_people = max(1, int(max_people))
        self.want_thumb, self._thumb = False, None  # the pane's thumbnail (a small copy, on screen only) is made only while it is shown
        self.want_bg_frame, self._bg_frame = False, None  # full/half-res RGB frame kept in memory only while WP7.26b background calibration runs
        self.graphs: tuple[str, ...] = ("hand21",)  # active pose-graph detectors: subset of ("hand21", "mp_pose33", "face10")
        self._pose_det, self._face_det, self._mp = None, None, None
        self._last_graphs: tuple[int, float, dict] = (0, 0.0, {})
        self.cam, self.t0, self.fps, self.mean = cam, t0, 0.0, 0.0  # mean: frame brightness 0..1 (a darkness warning; the frame itself is never kept)
        self._cap = cv2.VideoCapture(cam.index)
        if not self._cap.isOpened():
            raise SystemExit(f"cannot open camera {cam.index}")
        w, h = self._cap.get(cv2.CAP_PROP_FRAME_WIDTH), self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        self.aspect = w / h if w and h else 4 / 3
        self._det, self._stop, self._lock, self._last = MediaPipeHand(num_hands=max(2, 2 * self.max_people)), False, threading.Lock(), (0, 0.0, [])
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        prev = None
        while not self._stop:
            ok, img = self._cap.read()
            if not ok:
                break
            t = time.perf_counter() - self.t0
            self.mean = float(img[::16, ::16].mean()) / 255.0
            if self.want_thumb:
                tstep = 2 if img.shape[1] >= 640 else 1
                self._thumb = img[::tstep, ::tstep, ::-1].copy()
            elif self._thumb is not None:
                self._thumb = None
            if self.want_bg_frame:
                step = 2 if img.shape[1] > 640 else 1
                self._bg_frame = img[::step, ::step, ::-1].copy()
            elif self._bg_frame is not None:
                self._bg_frame = None
            hfs = self._det.detect_all(img, t) if "hand21" in self.graphs else []
            gmap: dict[str, list] = {}
            if "mp_pose33" in self.graphs:
                gmap["mp_pose33"] = self._detect_pose(img, t)
            if "face10" in self.graphs:
                gmap["face10"] = self._detect_face(img, t)
            if prev is not None:
                self.fps = 0.9 * self.fps + 0.1 / max(t - prev, 1e-3)
            prev = t
            with self._lock:
                seq = self._last[0] + 1
                self._last = (seq, t, hfs)
                self._last_graphs = (seq, t, gmap)

    def _detect_pose(self, img, t: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Lazy MediaPipe PoseLandmarker -> list of `(pts_norm (33, 2), ok (33,), score)`."""
        import cv2
        from pathlib import Path

        if self._pose_det is False:
            return []
        if self._pose_det is None:
            model = Path("data/models/pose_landmarker_lite.task")
            if not model.exists():
                self._pose_det = False
                return []
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            self._mp = mp
            self._pose_det = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model)), running_mode=vision.RunningMode.VIDEO, num_poses=self.max_people))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = self._pose_det.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), int(t * 1000))
        out = []
        for lm in (res.pose_landmarks or ()):
            pts = np.array([[p.x, p.y] for p in lm], float)
            vis = np.array([float(getattr(p, "visibility", 1.0)) for p in lm], float)
            in_frame = (pts[:, 0] >= 0.0) & (pts[:, 0] <= 1.0) & (pts[:, 1] >= 0.0) & (pts[:, 1] <= 1.0)
            ok = (vis >= 0.5) & in_frame
            out.append((pts, ok, float(np.mean(vis[ok])) if np.any(ok) else 0.0))
        return out

    def _detect_face(self, img, t: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Lazy MediaPipe FaceLandmarker -> list of `(pts_norm (10, 2), ok (10,), score)` in FACE10 order."""
        from pathlib import Path
        from .face import KEYPOINTS, MODEL as FACE_MODEL, MediaPipeFace
        from .graph import FACE10

        if self._face_det is False:
            return []
        if self._face_det is None:
            if not Path(FACE_MODEL).exists():
                self._face_det = False
                return []
            self._face_det = MediaPipeFace(FACE_MODEL)
        fr = self._face_det.detect(img, t)
        if fr.lm is None:
            return []
        idx = [KEYPOINTS[name] for name in FACE10.names]
        pts = np.asarray(fr.lm[idx, :2], float)
        return [(pts, np.ones(len(idx), bool), 1.0)]

    def latest(self):
        with self._lock:
            return self._last

    def latest_graphs(self):
        """Return `(seq, t, {skeleton_name: [(pts_norm, ok, score), ...]})` for non-hand pose graphs."""
        with self._lock:
            return self._last_graphs

    def latest_frame(self):
        return self._thumb

    def latest_bg_frame(self):
        return self._bg_frame

    def close(self):
        self._stop = True
        self._thread.join(timeout=2)
        self._cap.release()


def _map_text(st) -> str:
    return f"{st.n_pairs} pairs, floor {st.bias_floor:.3f}" + (", jump" if st.jump else "") + (", frozen" if st.frozen else "")


class DemoWorker:
    """A synthetic camera for headless runs: a circling hand at 30 Hz. The grey (IR) camera is offset, noisier, less confident and
    misses every third frame, like the strobe; the RGB camera sees every frame."""

    def __init__(self, cam: Cam, t0: float = 0.0):
        k = np.arange(1, 21)
        tmpl = np.column_stack([((k - 1) // 4 - 2) * 0.012 * (1 + 0.3 * ((k - 1) % 4)), -((k - 1) % 4 + 1) * 0.03])
        self.cam, self.fps, self.mean, self.aspect = cam, 30.0, 0.15 if cam.grey else 0.4, 4 / 3
        self._tmpl, self._lock, self._last, self._stop = np.vstack([[0.0, 0.0], tmpl]), threading.Lock(), (0, 0.0, []), False
        self._rng, self._t0 = np.random.default_rng(cam.index), time.perf_counter()
        self.t0 = self._t0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        n = 0
        while not self._stop:
            n += 1
            t = time.perf_counter() - self._t0
            c = np.array([0.5 + 0.15 * np.sin(0.8 * t), 0.65 + 0.1 * np.cos(0.8 * t)])
            img = c + self._tmpl
            if self.cam.grey:
                img = img + np.array([0.02, -0.01]) + self._rng.normal(0, 0.006, img.shape)
            miss = self.cam.grey and n % 3 == 0
            hf = [] if miss else [HandFrame(t, np.column_stack([self._tmpl, np.zeros(21)]), np.ones(21), 0.0, img, "Right", False, 0, 0.6 if self.cam.grey else 0.95, "Left")]
            with self._lock:
                self._last = (self._last[0] + 1, t, hf)
            time.sleep(1 / 30)

    def latest(self):
        with self._lock:
            return self._last

    def close(self):
        self._stop = True
        self._thread.join(timeout=2)


class MultiCamHandInput(HandInput):
    """Hand input from one or two cameras. `step()` (a ticker thread at `rate`, or called directly in tests) combines the newest
    result of each camera into one HandFrame and pushes it. `workers` are objects with `.cam` (Cam), `.fps`, `.latest()`, `.close()`."""

    def __init__(self, workers, mirror=True, aspect=4 / 3, fist: FistTracker | None = None, w: float = 0.5, rate: float = 30.0, start=True):
        super().__init__(mirror, aspect=aspect, fist=fist)
        order = sorted(workers, key=lambda x: (x.cam.grey, x.cam.index)) if sum(x.cam.grey for x in workers) == 1 else list(workers)
        self.workers, self.w = order, float(w)
        self.names = [x.cam.tag for x in order]
        self.cam_models = [Camera(sd=0.06, bias=0.01) if x.cam.grey else Camera(sd=0.04) for x in order]
        self.fuser = JointFuser(21, dict(zip(self.names, self.cam_models)), adapt_r=0.1)
        self.online = OnlineMapping() if len(order) == 2 and order[1].cam.grey and not order[0].cam.grey else None
        self.post = None
        self.share_ema, self.syncrun, self.sync_report = None, None, None
        self.aligner, self._ts = None, [None] * len(order)  # clap-sync alignment (syncalign.Aligner) once :sync has finished  # :sync recorder and its last result
        self.fusion = None  # FusionView for the live view
        self.error_note = None
        self.delays = None  # calibsync.Delays loaded with the calibration (shown in the HUD, applied as the stamps' to_ref)
        self.f3, self.f3_sizes, self.post3, self.fusion_mode, self.fusion_note = None, None, None, "2D (uncalibrated)", ""
        self.mf3, self.posts3 = None, {}  # WP7.26c: graph-agnostic multi-instance 3D association & per-instance Fuser3D tracks
        self.pane, self.calibration_path, self._pose_tick = None, None, 0  # CalibPane (made by `ensure_pane`); the file the 3D fuser was loaded from
        self.stats = [{"new": 0.0, "conf": 0.0} for _ in order]  # per camera: share of new frames with a detection, mean confidence (moving averages)
        self._apply_trust()
        self._seq = [0] * len(order)
        self.ok_now = [False] * len(order)
        self._lock, self._stop, self.rate = threading.RLock(), False, rate
        self._thread = None
        if start:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def _run(self):
        while not self._stop:
            try:
                self.step()
            except Exception as e:  # a failing fuser must not kill the loop: drop to the 2D fuser and say so once
                self._fail(e)
            time.sleep(1 / self.rate)

    def _fail(self, e) -> None:
        with self._lock:
            was3d = self.f3 is not None
            self.f3, self.post3, self.mf3, self.posts3 = None, None, None, {}
            self.fusion_mode = "2D (uncalibrated)"
            self.fusion_note = f"{type(e).__name__}: {e}"
            self.error_note = ("fusion error, falling back to 2D: " if was3d else "tracking error, kept running: ") + self.fusion_note

    def take_error(self):
        """The last worker error as text, once (the app shows it as a toast); None when there is nothing new."""
        with self._lock:
            e, self.error_note = self.error_note, None
            return e

    def step(self):
        with self._lock:
            got = [wk.latest() for wk in self.workers]
            new = [g[0] != s for g, s in zip(got, self._seq)]
            self._seq = [g[0] for g in got]
            t = max((g[1] for g in got), default=0.0)
            if not any(new):
                return
            fresh = [g[2] if n else [] for g, n in zip(got, new)]
            if self.syncrun is not None:
                for wk, g, n, h in zip(self.workers, got, new, fresh):
                    if n:
                        self.syncrun.feed_hands(wk.cam.tag, g[1], [x.img for x in h if x.lm is not None and x.img is not None])
            first = next((h for h in fresh if any(x.lm is not None for x in h)), [])
            self.fist_state = self.fist.update(t, [(h.raw_handedness, h.lm) for h in first if h.lm is not None])
            c = {"Left": 0.0, "Right": 0.0}
            from .fist import curl

            for h in first:
                side = person_hand(h.raw_handedness, self.fist.mirrored) if h.lm is not None else None
                if side:
                    c[side] = max(c[side], curl(h.lm))
            self.curls = (c["Left"], c["Right"])
            picks = [pointer_hand(h, self.fist_state, self.fist.mirrored) for h in fresh]
            self.ok_now = [p is not None for p in picks]
            for st, nw, p in zip(self.stats, new, picks):
                if nw:
                    st["new"] += 0.05 * ((p is not None) - st["new"])
                    if p is not None:
                        st["conf"] += 0.1 * (float(p.score) - st["conf"])
            xs = [np.full((21, 2), np.nan) if p is None else np.asarray(p.img, float)[:, :2] for p in picks]
            oks = [np.full(21, p is not None) for p in picks]
            conf = [np.full(21, 0.0 if p is None else float(p.score)) for p in picks]
            t_fuse = t
            if self.aligner is not None and len(xs) == 2:  # read both cameras at one instant on the reference timeline
                for i, (wk, g, nw, p) in enumerate(zip(self.workers, got, new, picks)):
                    if nw and p is not None:
                        self._ts[i] = self.aligner.push(wk.cam.tag, g[1], xs[i])
                live = [i for i, p in enumerate(picks) if p is not None and self._ts[i] is not None]
                if live:
                    t_fuse = min(self._ts[i] for i in live)
                    read = self.aligner.read(t_fuse)
                    for i in live:
                        v = read[self.workers[i].cam.tag]
                        if v is None:  # no sample of this camera around t_fuse (gap): treat as not seen this frame
                            xs[i], oks[i] = np.full((21, 2), np.nan), np.full(21, False)
                            self.ok_now[i] = False
                        else:
                            xs[i] = v[:, :2]
            if self.online is not None and all(self.ok_now):  # paired points in the cameras' own coordinates, one clock
                self.online.update(t_fuse, xs[1], xs[0], oks[1], oks[0], None)
                if self.online.converged:
                    self.fuser.cams[self.names[1]] = Camera.from_mapping(self.online.mapping, sd=0.06, bias=0.01)
            self._apply_trust()
            self.post = self.fuser.update(t_fuse, {n: (x, c, o) for n, x, c, o in zip(self.names, xs, conf, oks)})
            common = []  # each camera's points in the common frame: x = A^-1 (y - b)
            for n, x, o in zip(self.names, xs, oks):
                cm = self.fuser.cams[n]
                common.append((n, (x - cm.b) @ np.linalg.inv(cm.A).T, o))
            self.fusion = FusionView(self.post, common)
            mean, ok3 = self.post.mean, None
            if self.f3 is not None:  # calibrated: the 3D posterior drives the hand, shown in the first camera's plane
                sz = self.f3_sizes
                if self.mf3 is not None:
                    from .assoc3d import Obs2D

                    multi = any(sum(h.lm is not None and h.img is not None for h in hs) > 1 for hs in fresh)
                    if multi:
                        dets3 = {
                            n: [
                                Obs2D(
                                    np.asarray(h.img, float)[:, :2] * np.asarray(sz[n]),
                                    np.full(21, float(h.score)),
                                    np.ones(21, bool),
                                    person_hand(h.raw_handedness, self.fist.mirrored) or "",
                                )
                                for h in hs
                                if h.lm is not None and h.img is not None
                            ]
                            for n, hs in zip(self.names, fresh)
                        }
                    else:
                        dets3 = {
                            n: ([Obs2D(x * np.asarray(sz[n]), c, o, person_hand(p.raw_handedness, self.fist.mirrored) or "")] if p is not None and o.any() else [])
                            for n, x, c, o, p in zip(self.names, xs, conf, oks, picks)
                        }
                    self.posts3 = self.mf3.update(t_fuse, dets3)
                    closed = {"Left": self.fist_state.left, "Right": self.fist_state.right}
                    pick_slot = next((s for s in sorted(self.posts3) if not closed.get(self.mf3.tracks[s].label, False)), next(iter(sorted(self.posts3)), None))
                    if pick_slot is not None:
                        self.post3 = self.posts3[pick_slot]
                        mean = project_to_plane(self.post3.mean, self.f3.cams[self.names[0]].pose, sz[self.names[0]])
                        ok3 = self.post3.ok & np.isfinite(mean).all(1)  # a node behind the first camera cannot be drawn
                    else:
                        self.post3 = None
                        ok3 = np.zeros(21, bool)
                else:
                    self.post3 = self.f3.update(t_fuse, {n: (x * np.asarray(sz[n]), c, o) for n, x, c, o in zip(self.names, xs, conf, oks)})
                    mean = project_to_plane(self.post3.mean, self.f3.cams[self.names[0]].pose, sz[self.names[0]])
                    ok3 = self.post3.ok & np.isfinite(mean).all(1)  # a node behind the first camera cannot be drawn
            if self.pane is not None:
                self._sync_poses()
                from .calibpane import Obs

                self.pane.feed(t_fuse, {n: Obs(x, o, float(c.mean())) if p is not None else None for n, x, o, c, p in zip(self.names, xs, oks, conf, picks)})
            sh = self.post.share.sum(0) / max(self.post.share.sum(), 1e-9)
            self.share_ema = sh if self.share_ema is None else self.share_ema + 0.05 * (sh - self.share_ema)
            base = next((p for p in picks if p is not None), None)
            ok = self.post.ok if ok3 is None else ok3
            if base is None or not ok.any():
                self.push(HandFrame(t, None, None))
                return
            self.push(HandFrame(t, base.lm, base.vis * ok, base.latency_ms, mean, base.handedness, base.per_node_vis, base.track_id, base.score, base.raw_handedness))

    def use_calibration(self, path) -> str:
        """Switch to the 3D fuser with the poses of a saved calibration; on failure the 2D fuser stays and the reason is returned."""
        from .calib3d import load_fuser3d

        f3, sizes, text = load_fuser3d(path, [w.cam for w in self.workers])
        mf3 = None
        if f3 is not None:
            from .assoc3d import MultiFuser3D
            from .graph import HAND21

            mf3 = MultiFuser3D(HAND21.n, f3.cams, edges=HAND21.edges, capacity=2)
        with self._lock:
            self.f3, self.f3_sizes, self.post3, self.mf3, self.posts3 = f3, sizes, None, mf3, {}
            self.calibration_path = str(path) if f3 is not None else None
            self.fusion_mode, self.fusion_note = ("3D (calibrated)", text) if f3 is not None else ("2D (uncalibrated)", text)
        if f3 is not None:
            from .calibsync import load_delays

            d = load_delays(path)  # the <calibration>.sync written by the C screen's clap sync
            if d is not None:
                d.ref = d.ref if d.ref in self.names else self.names[0]
                self.use_delays(d)
        return text

    def use_delays(self, delays) -> None:
        """Pair the cameras on one clock from now on: stamps (fusion, 3D fuser, calibration pane) are mapped with `delays.to_ref`."""
        with self._lock:
            self.delays = delays if delays is not None and delays.active() else None
            self.aligner = None if self.delays is None else DelaysAligner(self.delays, [w.cam.tag for w in self.workers])
            self._ts = [None] * len(self.workers)

    def ensure_pane(self):
        """The calibration pane over this input's cameras (fed from `step`, so the cameras are never opened twice)."""
        from .calibpane import CalibPane
        from .calibview import CairnCalibrator

        with self._lock:
            if self.pane is None:
                devs = [w.cam for w in self.workers]
                cal = CairnCalibrator(devs, sizes=self.f3_sizes)
                if self.calibration_path:
                    try:
                        cal.load(self.calibration_path)  # the pane refines the loaded poses instead of starting from nothing
                    except (OSError, ValueError, KeyError) as e:
                        self.fusion_note = f"pane starts uncalibrated: {e}"
                self.pane = CalibPane(devs, cal)
                if self.delays is not None:
                    self.pane.sel.delays.__dict__.update(self.delays.__dict__)  # the pane's timing line shows the same delays
                self.pane.frames_fn = self._frames
                for k in range(len(devs)):
                    self.pane.sel.toggle(k)
            return self.pane

    def _frames(self):
        """Thumbnails for the pane's camera boxes: drawn on screen only, never stored or written."""
        for w in self.workers:
            w.want_thumb = True
        return {w.cam.tag: f for w in self.workers if (f := getattr(w, "latest_frame", lambda: None)()) is not None}

    def toggle_proof(self) -> str:
        with self._lock:
            if self.pane is None:
                return "open the calibration pane first"
            self.pane.sel.proof_on = not self.pane.sel.proof_on
            if self.pane.sel.proof_on:
                self.pane.toggle_feed(True)
            return "proof panel " + ("on" if self.pane.sel.proof_on else "off")

    def cycle_proof_view(self) -> str:
        with self._lock:
            return "no pane" if self.pane is None else "proof view: " + self.pane.proof.cycle_view()

    def toggle_feed(self) -> str:
        with self._lock:
            return "no pane" if self.pane is None else "camera thumbnails " + ("on" if self.pane.toggle_feed() else "off")

    def _sync_poses(self):
        """After the pane's calibrator has refined a pose, hand it to the 3D fuser (its state lives in the reference frame, so no restart)."""
        self._pose_tick += 1
        if self.f3 is None or self.pane is None or self._pose_tick % 15:
            return
        st = self.pane.sel.cal.state()
        for tag in self.names:
            s = st.get(tag)
            if s and s.get("pose") is not None and s.get("verdict") in ("agree", "reference", "disagree") and tag in self.f3.cams:
                self.f3.set_pose(tag, s["pose"])

    def drop_pane(self):
        with self._lock:
            self.pane = None

    def draw_pane(self, pg, surf, rect, font):
        with self._lock:
            if self.pane is not None:
                self.pane.draw(pg, surf, rect, font, self.post3)

    def _apply_trust(self):
        t = trust_from_blend(self.w) if len(self.names) == 2 else (1.0,)
        for n, v in zip(self.names, t):
            self.fuser.set_trust(n, v)
            if self.f3 is not None:
                self.f3.set_trust(n, v)

    def sample(self, sphere, trial, t):
        with self._lock:
            return self.f.copy()

    def recalibrate(self):
        with self._lock:
            super().recalibrate()
            self.fuser.reset()
            if self.f3 is not None:
                self.f3.reset()

    @property
    def cams_text(self) -> str:
        parts = [f"{wk.cam.tag} {wk.fps:.0f} fps{'' if ok else ' (no hand)'}" for wk, ok in zip(self.workers, self.ok_now)]
        if len(self.workers) == 2:
            share = "" if self.post is None else " share " + "/".join(f"{x:.0%}" for x in self.post.share.sum(0) / max(self.post.share.sum(), 1e-9))
            cal = "no fit" if self.online is None else "calibration: ok" if self.online.converged else "calibration: converging (approximate)"
            parts.append(f"trust {self.w:.2f}{share}  {cal}")
        timing = "" if self.delays is None else f" · timing {self.delays.text()}"  # before the cameras: the HUD cuts the tail
        return f"fusion: {self.fusion_mode}{timing} · cams " + " · ".join(parts)

    @property
    def status(self) -> str:
        return f"{super().status}   {self.cams_text}"

    def apply_sync(self, report: dict | None) -> None:
        """Use a finished :sync result (syncrun report) to align the cameras; None switches the alignment off."""
        from .syncalign import Aligner

        with self._lock:
            self.sync_report = report
            self.aligner = None if report is None else Aligner(report, [w.cam.tag for w in self.workers], report["mic_of"])
            self._ts = [None] * len(self.workers)

    def _sync_telemetry(self) -> dict:
        """sync: status text while recording; sync_report: last result; sync_claps/sync_ready for the sensing panel."""
        run, rep = self.syncrun, self.sync_report
        return {"sync": "" if run is None else run.status(), "sync_claps": {} if run is None else run.claps(), "sync_ready": bool(rep) or (run is not None and run.ready()),
                "sync_report": None if rep is None else {"offset_s": rep["offset_s"], "av_latency_s": rep["av_latency_s"]}}

    def telemetry(self) -> dict:
        """Numbers only: per camera fps, detection share, confidence, brightness; dominant camera and share; mapping state."""
        with self._lock:
            cams = [{"name": n, "fps": round(wk.fps, 1), "new": round(st["new"], 2), "conf": round(st["conf"], 2), "mean": round(float(getattr(wk, "mean", 0.0)), 2), "seen": bool(ok)}
                    for n, wk, st, ok in zip(self.names, self.workers, self.stats, self.ok_now)]
            share = {} if self.share_ema is None else {n: round(float(x), 2) for n, x in zip(self.names, self.share_ema)}
            dom = max(share, key=share.get) if share and max(share.values()) > 0 else None
            om = self.online
            p3 = self.post3
            f3 = {} if p3 is None else {"reproj_px": {k: round(float(v), 2) if np.isfinite(v) else None for k, v in p3.reproj_median().items()},
                                         "depth_sd": round(float(np.nanmean(p3.depth_sd)), 3) if np.isfinite(p3.depth_sd).any() else None}
            return {"fusion_mode": self.fusion_mode, **f3, "cams": cams, "share": share, "dominant": dom, "trust": self.w,
                    "mapping": "none" if om is None else "converged" if om.converged else "fitting", "map_status": "" if om is None else _map_text(om.status), **self._sync_telemetry(), "map_residual": None if om is None else round(float(om.status.bias_floor), 4), "jump": False if om is None else bool(om.status.jump),
                    "offset_ms": 0.0 if om is None else round(1000 * om.status.offset_s, 1)}

    def close(self):
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=2)
        for wk in self.workers:
            wk.close()


class SwitchInput:
    """The app's `inp`: forwards to the current inner input; `switch` replaces it live (source and/or cameras).
    `build(source, cams, w) -> (input, title)` makes an input; a failure leaves the old one running and is returned as text."""

    def __init__(self, build, devices, source="hand", cams=None, w=0.5):
        self.build, self.devices, self.source, self.w = build, list(devices), source, float(w)
        self.cams = tuple(cams) if cams else (tuple(self.devices[:1]) or (Cam(0),))
        self.inner, self.title = build(self.source, self.cams, self.w)
        self.generation = 0

    def __getattr__(self, name):
        if name in ("inner", "build"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def switch(self, source=None, cams=None) -> str:
        """Replace the input. The old one is closed first (a camera is exclusive); if the new one cannot be built, the old setting is
        rebuilt and the reason is returned."""
        source, cams = source or self.source, tuple(cams) if cams else self.cams
        if (source, cams) == (self.source, self.cams):
            return ""
        if hasattr(self.inner, "close"):
            self.inner.close()
        try:
            self.inner, self.title = self.build(source, cams, self.w)
            self.source, self.cams, err = source, cams, ""
        except (SystemExit, Exception) as e:  # camera busy or a model missing
            err = f"cannot switch: {e}"
            self.inner, self.title = self.build(self.source, self.cams, self.w)
        self.generation += 1
        return err

    @property
    def status(self) -> str:
        s = getattr(self.inner, "status", "")
        return s if hasattr(self.inner, "cams_text") else f"{s}   cam {label(self.cams)}"

    def set_blend(self, w: float) -> None:
        self.w = float(np.clip(w, 0.0, 1.0))
        if hasattr(self.inner, "w"):
            self.inner.w = self.w

    def telemetry(self) -> dict:
        t = self.inner.telemetry() if hasattr(self.inner, "telemetry") else {}
        return {"source": self.source, "cams_selected": [c.tag for c in self.cams], "devices": [c.tag for c in self.devices], "generation": self.generation, **t}

    @property
    def two_cameras(self) -> bool:
        return len(self.cams) == 2 and self.source == "hand"

    def close(self):
        if hasattr(self.inner, "close"):
            self.inner.close()
