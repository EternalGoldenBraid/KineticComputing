"""Kinetic input from one hand (WP7.8 / WP7.7): HandFrame -> HandNormaliser -> PoseToForce (wrist = 0).

`HandInput` takes frames pushed by the caller (tests, replays). `HandLiveInput` adds the webcam and MediaPipeHand in a
thread; camera pixels stay in memory and are never saved. Exposes the same surface as `LivePoseInput`
(`map`, `frame`, `wrist_px`, `latency_ms`, `status`, `recalibrate`) so the dev panel, banners and overlay work unchanged.
"""

import threading
import time

import numpy as np

from .fist import FistState, FistTracker, curl, person_hand
from .graph import HandNormaliser
from .hand import HandFrame
from .pose_control import PoseToForce

WRIST = 0


class HandInput:
    def __init__(self, mirror: bool = True, aspect: float = 4 / 3, fist: FistTracker | None = None):
        self.fist = fist or FistTracker(mirrored=False)  # the detector gets the unflipped camera image
        self.fist_state, self.curls = FistState(), (0.0, 0.0)  # (left, right) curl of the person's own hands
        self.normaliser = HandNormaliser(aspect=aspect)
        self.map = PoseToForce(wrist=WRIST, normalise_fn=self.normaliser, mirror=mirror)
        self.f, self.latency_ms, self.frame, self.wrist_px = np.zeros(3), 0.0, None, None
        self.graph = (None, None)  # (image xy, vis) for the graph view

    def push(self, hf: HandFrame, img=None):
        f = self.map.update(hf)
        self.f, self.latency_ms, self.frame = f, hf.latency_ms, img
        self.wrist_px = None if hf.img is None else tuple(hf.img[WRIST])
        self.graph = (None, None) if hf.img is None else (hf.img, hf.vis)

    def push_hands(self, hfs, t: float, img=None):
        """Every hand seen this frame (WP7.21): the fists drive clutch and brake; the pointer is the open hand (best score first)."""
        seen = [h for h in hfs if h.lm is not None]
        self.fist_state = self.fist.update(t, [(h.raw_handedness, h.lm) for h in seen])
        c = {"Left": 0.0, "Right": 0.0}
        for h in seen:
            side = person_hand(h.raw_handedness, self.fist.mirrored)
            if side:
                c[side] = max(c[side], curl(h.lm))
        self.curls = (c["Left"], c["Right"])
        closed = {"Left": self.fist_state.left, "Right": self.fist_state.right}
        open_ = [h for h in seen if not closed.get(person_hand(h.raw_handedness, self.fist.mirrored), False)]
        pool = open_ or seen
        self.push(max(pool, key=lambda h: h.score) if pool else HandFrame(t, None, None), img)

    def sample(self, sphere, trial, t):
        return self.f.copy()

    def recalibrate(self):
        self.normaliser.reset()
        self.map.reanchor()

    @property
    def status(self) -> str:
        return "calibrating: hold your hand still" if self.map.calibrating else f"live hand, {self.latency_ms:.0f} ms"


class HandLiveInput(HandInput):
    """Webcam thread keeps the newest force; sampling never blocks the viewer."""

    def __init__(self, mirror: bool = True, camera: int = 0, fist: FistTracker | None = None):
        import cv2
        cv2.setNumThreads(1)  # OpenCV's pool spin-waits across cores for ~1 ms of work

        from .hand import MediaPipeHand

        self._cap = cv2.VideoCapture(camera)
        if not self._cap.isOpened():
            raise SystemExit(f"cannot open camera {camera}")
        w, h = self._cap.get(cv2.CAP_PROP_FRAME_WIDTH), self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        super().__init__(mirror, aspect=w / h if w and h else 4 / 3, fist=fist)
        self._det, self._stop, self._lock = MediaPipeHand(num_hands=2), False, threading.Lock()
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop:
            ok, img = self._cap.read()
            if not ok:
                break
            t = time.perf_counter() - self._t0
            hfs = self._det.detect_all(img, t)
            with self._lock:
                self.push_hands(hfs, t, img)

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


class HandDemoInput(HandInput):
    """No camera: a synthetic open hand circling over the image (headless demos, source switching tests, regression shots)."""

    def __init__(self, mirror: bool = True, aspect: float = 4 / 3):
        super().__init__(mirror, aspect=aspect)
        k = np.arange(1, 21)
        self._tmpl = np.column_stack([((k - 1) // 4 - 2) * 0.012 * (1 + 0.3 * ((k - 1) % 4)), -((k - 1) % 4 + 1) * 0.03])
        self._tmpl = np.vstack([[0.0, 0.0], self._tmpl])
        self._last = -1.0

    def sample(self, sphere, trial, t):
        if t - self._last >= 1 / 30 - 1e-9:  # camera rate
            self._last = t
            c = np.array([0.5 + 0.15 * np.sin(0.8 * t), 0.65 + 0.1 * np.cos(0.8 * t)])
            img = c + self._tmpl
            self.push(HandFrame(t, np.column_stack([self._tmpl, np.zeros(21)]), np.ones(21), 0.0, img, "Right", False, 0, 0.9, "Left"))
        return self.f.copy()

    @property
    def status(self) -> str:
        return "synthetic circling hand, no camera"
