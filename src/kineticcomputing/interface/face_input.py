"""Kinetic input from one face (WP7.14): FaceFrame -> chosen landmarks as nodes -> the flux.

The nodes are ~23 face landmarks (nose tip, chin, eye and mouth corners, lips, brows, a sparse subset of the face oval).
`FaceNormaliser` puts the origin at the nose tip of the first valid frame (the rest position; `reset()` re-anchors, C key)
and the unit at the rest inter-ocular distance, then scales by `unit_sw` (inter-ocular distance in shoulder widths, an
assumed proportion) so the flux sees the same units as for the pose and the hand. Head motion moves every node; an
expression moves nodes relative to each other. Camera pixels stay in memory and are never saved.
Exposes the surface of `HandInput`: `map`, `graph`, `frame`, `latency_ms`, `status`, `recalibrate`, plus `edges`,
`mouth_open`.
"""

import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .face import FaceFrame
from .pose_control import PoseToForce

# Mesh indices; node 0 is the nose tip (the mapper's "wrist"), nodes 2..5 are the eye corners (right outer, right inner, left inner, left outer).
FACE_NODES = (1, 152, 33, 133, 362, 263, 61, 291, 105, 334, 13, 14, 168, 2, 10, 109, 338, 234, 454, 93, 323, 172, 397)
N_FACE = len(FACE_NODES)
EYE_OUTER = (2, 5)
EDGES = [(2, 3), (4, 5), (3, 4), (8, 3), (9, 4), (12, 0), (0, 13), (6, 10), (10, 7), (7, 11), (11, 6),  # eyes, brows, nose, mouth
         (14, 15), (15, 17), (17, 19), (19, 21), (21, 1), (1, 22), (22, 20), (20, 18), (18, 16), (16, 14)]  # face oval
# Node positions of a frontal face in normalised image coordinates; used by the camera-free demo input.
TEMPLATE = np.array([(.5, .52), (.5, .72), (.44, .45), (.47, .45), (.53, .45), (.56, .45), (.46, .62), (.54, .62), (.45, .40), (.55, .40),
                     (.5, .61), (.5, .64), (.5, .46), (.5, .55), (.5, .30), (.44, .32), (.56, .32), (.40, .50), (.60, .50), (.41, .58),
                     (.59, .58), (.44, .68), (.56, .68)])


@dataclass
class FaceNodes:
    """The chosen landmarks of one FaceFrame in the layout the mapper expects (`img`, `vis`, `t`, `latency_ms`)."""

    t: float
    img: np.ndarray | None  # (N_FACE, 2) normalised image coordinates, y down
    vis: np.ndarray | None
    latency_ms: float = 0.0
    mouth_open: float = 0.0

    @classmethod
    def from_face(cls, f: FaceFrame) -> "FaceNodes":
        if not f.present:
            return cls(f.t, None, None, f.latency_ms)
        return cls(f.t, f.lm[list(FACE_NODES), :2].copy(), np.ones(N_FACE), f.latency_ms, f.mouth_open)


@dataclass
class FaceNormaliser:
    aspect: float = 4 / 3
    unit_sw: float = 0.3  # inter-ocular distance in shoulder widths (assumed); sets how fast head motion looks to the flux
    _rest: tuple[np.ndarray, float] | None = field(default=None, repr=False)

    def reset(self):
        self._rest = None

    def __call__(self, frame) -> np.ndarray | None:
        if frame.img is None:
            return None
        img = np.asarray(frame.img, float) * np.array([self.aspect, 1.0])
        size = float(np.linalg.norm(img[EYE_OUTER[0]] - img[EYE_OUTER[1]]))
        if size < 1e-4:
            return None
        if self._rest is None:
            self._rest = (img[0].copy(), size)
        origin, rest = self._rest
        xy = (img - origin) / rest * self.unit_sw * np.array([1.0, -1.0])
        return np.column_stack([xy, np.full(len(img), size / rest - 1.0)])  # z: head size relative to rest, a toward-the-camera proxy


class FaceInput:
    def __init__(self, mirror: bool = True, aspect: float = 4 / 3):
        self.normaliser = FaceNormaliser(aspect=aspect)
        self.map = PoseToForce(wrist=0, normalise_fn=self.normaliser, mirror=mirror)
        self.f, self.latency_ms, self.frame, self.wrist_px = np.zeros(3), 0.0, None, None
        self.graph = (None, None)
        self.edges, self.graph_name, self.mouth_open = EDGES, "face23", 0.0

    def push(self, ff: FaceFrame, img=None):
        fn = FaceNodes.from_face(ff)
        self.f = self.map.update(fn)
        self.latency_ms, self.frame, self.mouth_open = fn.latency_ms, img, fn.mouth_open
        self.graph = (None, None) if fn.img is None else (fn.img, fn.vis)

    def sample(self, sphere, trial, t):
        return self.f.copy()

    def recalibrate(self):
        self.normaliser.reset()
        self.map.reanchor()

    @property
    def status(self) -> str:
        return f"live face, {self.latency_ms:.0f} ms"


class FaceLiveInput(FaceInput):
    """Webcam thread keeps the newest face; sampling never blocks the viewer."""

    def __init__(self, mirror: bool = True, camera: int = 0):
        import cv2
        cv2.setNumThreads(1)  # OpenCV's pool spin-waits across cores for ~1 ms of work

        from .face import MediaPipeFace

        self._cap = cv2.VideoCapture(camera)
        if not self._cap.isOpened():
            raise SystemExit(f"cannot open camera {camera}")
        w, h = self._cap.get(cv2.CAP_PROP_FRAME_WIDTH), self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        super().__init__(mirror, aspect=w / h if w and h else 4 / 3)
        self._det, self._stop, self._lock = MediaPipeFace(), False, threading.Lock()
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop:
            ok, img = self._cap.read()
            if not ok:
                break
            ff = self._det.detect(img, time.perf_counter() - self._t0)
            with self._lock:
                self.push(ff, img)

    def sample(self, sphere, trial, t):
        with self._lock:
            return self.f.copy()

    def recalibrate(self):
        with self._lock:
            super().recalibrate()

    def close(self):
        self._stop = True
        self._thread.join(timeout=2)
        self._cap.release()


class FaceDemoInput(FaceInput):
    """No camera: a synthetic face that nods down at 1.0-1.3 s and back up at 3.0-3.3 s (headless demo and regression shots)."""

    def __init__(self, mirror: bool = True):
        super().__init__(mirror)
        self._base = np.zeros((478, 3))
        self._base[list(FACE_NODES), :2] = TEMPLATE
        self._last = -1.0

    def sample(self, sphere, trial, t):
        if t - self._last >= 1 / 30 - 1e-9:  # camera rate
            self._last = t
            dy = 0.04 * (np.clip((t - 1.0) / 0.3, 0, 1) - np.clip((t - 3.0) / 0.3, 0, 1))
            lm = self._base.copy()
            lm[:, 1] += dy
            self.push(FaceFrame(t, lm, None, {}, 0.0))
        return self.f.copy()

    @property
    def status(self) -> str:
        return "synthetic nodding face, no camera"
