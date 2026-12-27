"""Multi-person and multi-hand inputs (WP7.15): detections -> SlotAssigner -> fill_slots -> normalise -> SlotState for Flux.

Per frame the estimator returns a variable list of `Det`s. `MultiTracker` gives each a stable slot (people by shoulder
midpoint, hands by wrist and handedness), writes them into X (S, N, 3) / m (S, N), normalises (people with
`Subgraph.normalise_slots`, hands with one `HandNormaliser` per slot) and publishes the result as `inp.slots`, which
Flux reads. A slot that starts a new identity drops its filter and calibration state. Camera pixels stay in memory
and are never saved. All people and hands inject into the one shared field: whose motion should control the sphere is open.
"""

import threading
from types import SimpleNamespace
import time
from dataclasses import dataclass

import numpy as np

from .graph import MP_POSE33, HandNormaliser, Subgraph
from .slotstate import SlotState
from .slots import SlotAssigner, fill_slots

SHOULDERS = MP_POSE33.idx("left_shoulder", "right_shoulder")
PEOPLE = Subgraph("people", MP_POSE33, tuple(range(MP_POSE33.n)), SHOULDERS, SHOULDERS)
N_HAND = 21


@dataclass
class Det:
    """One detected person (kind pose, 33 nodes) or hand (kind hand, 21 nodes)."""

    lm: np.ndarray  # (N, 3) estimator landmarks
    vis: np.ndarray  # (N,) in [0, 1]
    img: np.ndarray  # (N, 2) normalised image coordinates
    label: str = ""  # handedness for hands


class MultiTracker:
    def __init__(self, kind: str, capacity: int = 2, mirror: bool = True, aspect: float = 4 / 3):
        if kind not in ("pose", "hand"):
            raise ValueError(f"kind must be pose or hand, not {kind!r}")
        self.kind, self.aspect, self.n = kind, aspect, MP_POSE33.n if kind == "pose" else N_HAND
        self.state = SlotState(capacity, self.n, mirror)
        self.resize(capacity)

    @property
    def capacity(self) -> int:
        return self.state.capacity

    def resize(self, capacity: int) -> None:
        """Change S (new assigner, new per-slot normalisers): the next detections start fresh identities."""
        capacity = max(1, int(capacity))
        self.assigner = SlotAssigner(capacity, max_dist=0.3, timeout=0.5)
        self.state.capacity = capacity
        self.state.norms = [HandNormaliser(aspect=self.aspect) for _ in range(capacity)] if self.kind == "hand" else None
        self.state.X, self.state.m = np.zeros((capacity, self.n, 3)), np.zeros((capacity, self.n))
        self.state.img = np.zeros((capacity, self.n, 2))

    def recalibrate(self) -> None:
        for nm in self.state.norms or ():
            nm.reset()

    def _anchor(self, d: Det) -> np.ndarray:
        return d.img[list(SHOULDERS)].mean(axis=0) if self.kind == "pose" else d.img[0]

    def update(self, t: float, dets: list[Det]) -> SlotState:
        S, st = self.capacity, self.state
        upd = self.assigner.assign(t, [self._anchor(d) for d in dets], [d.label for d in dets])
        if self.kind == "pose":
            Xw, m = fill_slots(S, self.n, upd, [d.lm for d in dets], [d.vis for d in dets])
            X, m = PEOPLE.normalise_slots(Xw, m) if st.selection is None else st.selection.normalise(Xw, m)
        else:
            X, m = np.zeros((S, self.n, 3)), np.zeros((S, self.n))
            for s in upd.started:
                st.norms[s].reset()
            for d, s in zip(dets, upd.slot_of):
                if s is None:
                    continue
                n = st.norms[s](SimpleNamespace(img=d.img, vis=d.vis))
                if n is not None:
                    X[s], m[s] = n, d.vis
        img = np.zeros((S, self.n, 2))
        for d, s in zip(dets, upd.slot_of):
            if s is not None:
                img[s] = d.img
        st.set(t, X, m, img, upd.started)
        return st


class MultiInput:
    """Surface shared by the live and demo multi-slot inputs: what the dev panel, banners and graph view read."""

    def __init__(self, kind: str, capacity: int, mirror: bool, aspect: float = 4 / 3):
        self.tracker = MultiTracker(kind, capacity, mirror, aspect)
        self.slots = self.map = self.tracker.state  # the slot state doubles as the dev panel's `map` (pose, mirror, n_seen, ...)
        self.f, self.latency_ms, self.frame, self.wrist_px = np.zeros(3), 0.0, None, None
        self.kind = kind

    @property
    def graph(self):
        s = self.slots.first
        return (None, None) if s is None else (self.slots.img[s], self.slots.m[s])

    def set_capacity(self, n: int) -> None:
        self.tracker.resize(n)

    def sample(self, sphere, trial, t):
        return self.f.copy()

    def recalibrate(self):
        self.tracker.recalibrate()

    @property
    def status(self) -> str:
        who = "hands" if self.kind == "hand" else "people"
        return f"{who} {self.slots.count}, {self.latency_ms:.0f} ms"


def open_capture(camera: int):
    """The camera capture (cv2.VideoCapture); replaceable, so tests can feed synthetic frames."""
    import cv2

    cv2.setNumThreads(1)  # OpenCV's pool spin-waits across cores for ~1 ms of work
    return cv2.VideoCapture(camera)


def make_hand_detector(capacity: int):
    """The hand detector (MediaPipe); replaceable like `open_capture`."""
    from .hand import MediaPipeHand

    return MediaPipeHand(num_hands=capacity)


class MultiLiveInput(MultiInput):
    """Webcam thread feeding the tracker; sampling never blocks the viewer."""

    def __init__(self, kind: str, capacity: int = 2, mirror: bool = True, camera: int = 0):
        self._stop, self._lock = False, threading.Lock()
        if kind == "pose":
            from .capture import LiveCamera

            self._cam = LiveCamera(camera, num_poses=capacity)
            aspect = 4 / 3
        else:
            self._cap = open_capture(camera)
            if not self._cap.isOpened():
                raise SystemExit(f"cannot open camera {camera}")
            w, h = self._cap.get(3), self._cap.get(4)  # cv2.CAP_PROP_FRAME_WIDTH, HEIGHT
            aspect = w / h if w and h else 4 / 3
            self._det, self._t0 = make_hand_detector(capacity), time.perf_counter()
        super().__init__(kind, capacity, mirror, aspect)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop:
            if self.kind == "pose":
                out = self._cam.read_all()
                if out is None:
                    break
                img, t, lat, people = out
                dets = [Det(lm, vis, xy) for lm, vis, xy in people]
            else:
                ok, img = self._cap.read()
                if not ok:
                    break
                t = time.perf_counter() - self._t0
                hands = self._det.detect_all(img, t)
                lat = hands[0].latency_ms if hands else 0.0
                dets = [Det(h.lm, h.vis, h.img, h.handedness) for h in hands if h.img is not None]
            with self._lock:
                self.tracker.update(t, dets)
                self.latency_ms, self.frame = lat, img

    def close(self):
        self._stop = True
        self._thread.join(timeout=2)
        (self._cam if self.kind == "pose" else self._cap).release() if self.kind == "hand" else self._cam.close()


class MultiAvatarInput(MultiInput):
    """No camera: the avatar script plays as person 0; person 1 plays the same script delayed, entering at 1.5 s and leaving at 5 s."""

    ENTER, EXIT, DELAY, SHIFT = 1.5, 5.0, 1.5, 0.3

    def __init__(self, pygame, script_text: str, capacity: int = 2, mirror: bool = True, jitter: float = 0.0):
        from .devpanel import Script
        from .pose_control import AvatarInput, PoseToForce, pseudo_image

        super().__init__("pose", capacity, mirror)
        self._pseudo = pseudo_image
        self.people = [AvatarInput(pygame, PoseToForce(mirror=mirror), script=Script(script_text)) for _ in range(2)]
        self._last, self.jitter, self._rng = -1.0, jitter, np.random.default_rng(0)
        self.script = Script(script_text)  # the app fires its taps (calibrate@1, reset@3 ...)

    def sample(self, sphere, trial, t):
        if t - self._last >= 1 / 30 - 1e-9:
            self._last = t
            dets = []
            for k, a in enumerate(self.people):
                if k == 1 and not self.ENTER <= t < self.EXIT:
                    continue
                a.sample(None, None, t - (self.DELAY if k else 0.0))
                if self.jitter:
                    a.lm = a.lm + self._rng.normal(0.0, self.jitter, a.lm.shape)  # detector noise in metres
                img = self._pseudo(a.lm) + [(k - 0.5) * 2 * self.SHIFT, 0.0]
                dets.append(Det(a.lm.copy(), np.full(len(a.lm), 0.95), img))
            self.tracker.update(t, dets)
        return self.f.copy()

    @property
    def status(self) -> str:
        return f"avatar people {self.slots.count} (virtual bodies)"
