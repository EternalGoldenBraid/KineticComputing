"""Kinetic input from one hand (WP7.8 / WP7.7): HandFrame -> HandNormaliser -> PoseToForce (wrist = 0).

`HandInput` takes frames pushed by the caller (tests, replays). `HandLiveInput` adds the webcam and MediaPipeHand in a
thread; camera pixels stay in memory and are never saved. Exposes the same surface as `LivePoseInput`
(`map`, `frame`, `wrist_px`, `latency_ms`, `status`, `recalibrate`) so the dev panel, banners and overlay work unchanged.
"""

import threading
import time

import numpy as np

from .graph import HandNormaliser
from .hand import HandFrame
from .pose_control import PoseToForce

WRIST = 0


class HandInput:
    def __init__(self, mirror: bool = True, aspect: float = 4 / 3):
        self.normaliser = HandNormaliser(aspect=aspect)
        self.map = PoseToForce(wrist=WRIST, normalise_fn=self.normaliser, mirror=mirror)
        self.f, self.latency_ms, self.frame, self.wrist_px = np.zeros(3), 0.0, None, None
        self.graph = (None, None)  # (image xy, vis) for the graph view

    def push(self, hf: HandFrame, img=None):
        f = self.map.update(hf)
        self.f, self.latency_ms, self.frame = f, hf.latency_ms, img
        self.wrist_px = None if hf.img is None else tuple(hf.img[WRIST])
        self.graph = (None, None) if hf.img is None else (hf.img, hf.vis)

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

    def __init__(self, mirror: bool = True, camera: int = 0):
        import cv2
        cv2.setNumThreads(1)  # OpenCV's pool spin-waits across cores for ~1 ms of work

        from .hand import MediaPipeHand

        self._cap = cv2.VideoCapture(camera)
        if not self._cap.isOpened():
            raise SystemExit(f"cannot open camera {camera}")
        w, h = self._cap.get(cv2.CAP_PROP_FRAME_WIDTH), self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        super().__init__(mirror, aspect=w / h if w and h else 4 / 3)
        self._det, self._stop, self._lock = MediaPipeHand(), False, threading.Lock()
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop:
            ok, img = self._cap.read()
            if not ok:
                break
            hf = self._det.detect(img, time.perf_counter() - self._t0)
            with self._lock:
                self.push(hf, img)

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
