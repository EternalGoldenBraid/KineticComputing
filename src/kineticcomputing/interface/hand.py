"""MediaPipe HandLandmarker adapter producing hand21-order frames (WP7.6, issue #11).

`HandFrame` mirrors `PoseFrame`: `lm` is (21, 3) in the estimator's hand world frame (metres, origin near the
hand centre, MediaPipe hand order, wrist = 0), `vis` is (21,). MediaPipe gives no per-node hand confidence,
so `vis` is filled with the hand-level presence/handedness score (`per_node_vis = False`).
`img` is (21, 2) normalised image coordinates, kept for jitter measurement. No image data is stored.

Several hands: `detect_all(bgr, t)` returns a list of HandFrame, one per hand, ordered by `track_id`. `track_id`
(0 .. max_hands-1) is stable across frames: `HandIdentity` matches by handedness first, then by nearest wrist, so a
per-hand filter keyed on `track_id` does not swap hands. `detect(bgr, t)` keeps the single-hand contract and returns
the lowest-id hand present (or an empty frame).

Handedness: MediaPipe assumes a mirrored (selfie) image. A raw camera frame is not mirrored, so the label is flipped
by default (`mirrored=False`): `handedness` is then the person's own hand, `raw_handedness` is MediaPipe's label.
Pass `mirrored=True` when the frame was flipped horizontally before detection.
Model (once): data/models/hand_landmarker.task from
    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
"""

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL = "data/models/hand_landmarker.task"
N_HAND = 21
WRIST = 0


@dataclass
class HandFrame:
    t: float
    lm: np.ndarray | None  # (21, 3) hand world frame, metres
    vis: np.ndarray | None  # (21,) hand-level score repeated
    latency_ms: float = 0.0
    img: np.ndarray | None = None  # (21, 2) normalised image coordinates
    handedness: str = ""  # the person's own hand ("Left" / "Right"), "" when the model has no handedness
    per_node_vis: bool = False
    track_id: int = 0  # stable identity across frames, 0 .. max_hands-1
    score: float = 0.0  # hand-level score
    raw_handedness: str = ""  # MediaPipe's label before the mirror correction


def flip_handedness(label: str) -> str:
    return {"Left": "Right", "Right": "Left"}.get(label, label)


class HandIdentity:
    """Stable ids for up to `max_hands` hands: handedness first, nearest wrist as fallback.

    A track keeps the label it was created with, so a short MediaPipe mislabel does not rename a hand; the
    nearest-wrist pass then keeps it on its track. A track that is unseen for more than `max_gap` s is released.
    Wrists are normalised image coordinates; `max_dist` (image widths) limits the nearest-wrist fallback.
    """

    def __init__(self, max_hands: int = 2, max_dist: float = 0.3, max_gap: float = 0.5):
        self.max_hands, self.max_dist, self.max_gap = max_hands, max_dist, max_gap
        self._tracks: dict[int, dict] = {}

    def reset(self):
        self._tracks.clear()

    def assign(self, t: float, dets: list[tuple[str, np.ndarray]]) -> list[int | None]:
        """`dets` are (label, wrist xy) per detection; returns a track id per detection (None = over capacity)."""
        live = {i: tr for i, tr in self._tracks.items() if t - tr["t"] <= self.max_gap}
        ids: list[int | None] = [None] * len(dets)
        taken: set[int] = set()

        def nearest(tid, cands):
            return min(cands, key=lambda j: np.hypot(*(np.asarray(dets[j][1]) - live[tid]["wrist"])))

        for tid in sorted(live):  # pass 1: same label
            cands = [j for j, (lab, _) in enumerate(dets) if ids[j] is None and lab and lab == live[tid]["label"]]
            if cands:
                j = nearest(tid, cands)
                ids[j] = tid
                taken.add(tid)
        for j, (_, w) in enumerate(dets):  # pass 2: nearest wrist among the tracks still free
            free = [tid for tid in live if tid not in taken]
            if ids[j] is None and free:
                tid = min(free, key=lambda k: np.hypot(*(np.asarray(w) - live[k]["wrist"])))
                if np.hypot(*(np.asarray(w) - live[tid]["wrist"])) <= self.max_dist:
                    ids[j] = tid
                    taken.add(tid)
        for j, (lab, _) in enumerate(dets):  # pass 3: a new track on a free id
            if ids[j] is None:
                free = [k for k in range(self.max_hands) if k not in taken and k not in live]
                free = free or [k for k in range(self.max_hands) if k not in taken]
                if free:
                    ids[j] = free[0]
                    taken.add(free[0])
                    self._tracks.pop(free[0], None)
        for j, (lab, w) in enumerate(dets):
            if ids[j] is not None:
                old = self._tracks.get(ids[j])
                label = old["label"] if old and old["label"] else lab
                self._tracks[ids[j]] = {"label": label, "wrist": np.asarray(w, float), "t": t}
        return ids


class MediaPipeHand:
    """VIDEO-mode HandLandmarker (detector on loss, landmark tracking between frames), up to `num_hands` hands."""

    def __init__(self, num_hands: int = 1, model: str = MODEL, mirrored: bool = False):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not Path(model).exists():
            raise SystemExit(f"missing {model}; see the module docstring for the download URL")
        self._mp, self._mirrored = mp, mirrored
        self.identity = HandIdentity(num_hands)
        self._lmk = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model), running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands))

    def detect_all(self, bgr, t: float) -> list[HandFrame]:
        import cv2

        t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self._lmk.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb),
                                         int(t * 1000))
        return self.frames_from_result(t, res, (time.perf_counter() - t0) * 1000)

    def frames_from_result(self, t: float, res, latency_ms: float = 0.0) -> list[HandFrame]:
        n = len(res.hand_world_landmarks)
        raw = [res.handedness[k][0] for k in range(n)]
        imgs = [np.array([[p.x, p.y] for p in res.hand_landmarks[k]]) for k in range(n)]
        labels = [h.category_name if self._mirrored else flip_handedness(h.category_name) for h in raw]
        ids = self.identity.assign(t, [(labels[k], imgs[k][WRIST]) for k in range(n)])
        out = [HandFrame(t, np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[k]]),
                         np.full(N_HAND, raw[k].score), latency_ms, imgs[k], labels[k], False, ids[k],
                         float(raw[k].score), raw[k].category_name)
               for k in range(n) if ids[k] is not None]
        return sorted(out, key=lambda f: f.track_id)

    def detect(self, bgr, t: float) -> HandFrame:
        """Single-hand view: the lowest-id hand present, or an empty frame."""
        t0 = time.perf_counter()
        hands = self.detect_all(bgr, t)
        return hands[0] if hands else HandFrame(t, None, None, (time.perf_counter() - t0) * 1000)


def from_rtm(t: float, keypoints, scores, size: tuple[int, int], latency_ms: float = 0.0) -> HandFrame:
    """RTMPose-hand output (N, 21, 2 pixels) and (N, 21) scores to a hand21 HandFrame (the best-scoring hand).

    RTMPose-hand uses the COCO-WholeBody hand order, the same 21-point order as MediaPipe (wrist = 0).
    The model is 2D: `lm` carries x, y in normalised image units and z = 0, so it has no metric or depth output;
    scale-based depth must come from the caller. `vis` is the per-keypoint score (`per_node_vis = True`).
    """
    kp, sc = np.asarray(keypoints, float), np.asarray(scores, float)
    if kp.size == 0:
        return HandFrame(t, None, None, latency_ms)
    best = int(np.argmax(sc.mean(axis=1)))
    img = kp[best] / np.array([size[0], size[1]], float)
    return HandFrame(t, np.column_stack([img, np.zeros(N_HAND)]), sc[best], latency_ms, img, "", True)


def from_rtm_all(t: float, keypoints, scores, size: tuple[int, int], identity: HandIdentity,
                 latency_ms: float = 0.0, min_score: float = 0.4) -> list[HandFrame]:
    """Every RTMPose-hand detection whose mean score is at least `min_score`, with stable track ids.

    RTMPose-hand has no handedness, so identity is nearest wrist only. The score gate is a hypothesis-level default:
    the model returned a low-score hand on every frame in run 1.
    """
    kp, sc = np.asarray(keypoints, float), np.asarray(scores, float)
    keep = [k for k in range(len(kp)) if sc[k].mean() >= min_score]
    imgs = [kp[k] / np.array([size[0], size[1]], float) for k in keep]
    ids = identity.assign(t, [("", im[WRIST]) for im in imgs])
    out = [HandFrame(t, np.column_stack([im, np.zeros(N_HAND)]), sc[k], latency_ms, im, "", True, i,
                     float(sc[k].mean()))
           for k, im, i in zip(keep, imgs, ids) if i is not None]
    return sorted(out, key=lambda f: f.track_id)


class RtmHand:
    """rtmlib Hand (RTMDet-nano detector + RTMPose-m hand) on onnxruntime. Detection runs every frame."""

    def __init__(self, device: str = "cpu", mode: str = "lightweight", max_hands: int = 1):
        from rtmlib import Hand

        self._hand = Hand(mode=mode, backend="onnxruntime", device=device)
        self.identity = HandIdentity(max_hands)

    def detect_all(self, bgr, t: float) -> list[HandFrame]:
        t0 = time.perf_counter()
        kp, sc = self._hand(bgr)
        lat = (time.perf_counter() - t0) * 1000
        return from_rtm_all(t, kp, sc, (bgr.shape[1], bgr.shape[0]), self.identity, lat)

    def detect(self, bgr, t: float) -> HandFrame:
        """Single-hand view, as before: the best-scoring hand, or an empty frame."""
        t0 = time.perf_counter()
        kp, sc = self._hand(bgr)
        lat = (time.perf_counter() - t0) * 1000
        return from_rtm(t, kp, sc, (bgr.shape[1], bgr.shape[0]), lat)


MODELS = {"mediapipe-hand": lambda max_hands=1: MediaPipeHand(num_hands=max_hands),
          "rtmpose-hand": lambda max_hands=1: RtmHand(max_hands=max_hands)}
