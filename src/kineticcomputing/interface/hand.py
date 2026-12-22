"""MediaPipe HandLandmarker adapter producing hand21-order frames (WP7.6, issue #11).

`HandFrame` mirrors `PoseFrame`: `lm` is (21, 3) in the estimator's hand world frame (metres, origin near the
hand centre, MediaPipe hand order, wrist = 0), `vis` is (21,). MediaPipe gives no per-node hand confidence,
so `vis` is filled with the hand-level presence/handedness score (`per_node_vis = False`).
`img` is (21, 2) normalised image coordinates, kept for jitter measurement. No image data is stored.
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
    handedness: str = ""
    per_node_vis: bool = False


class MediaPipeHand:
    """VIDEO-mode HandLandmarker (detector on loss, landmark tracking between frames)."""

    def __init__(self, num_hands: int = 1, model: str = MODEL):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not Path(model).exists():
            raise SystemExit(f"missing {model}; see the module docstring for the download URL")
        self._mp = mp
        self._lmk = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model), running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands))

    def detect(self, bgr, t: float) -> HandFrame:
        import cv2

        t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self._lmk.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb),
                                         int(t * 1000))
        lat = (time.perf_counter() - t0) * 1000
        if not res.hand_world_landmarks:
            return HandFrame(t, None, None, lat)
        w, im, h = res.hand_world_landmarks[0], res.hand_landmarks[0], res.handedness[0][0]
        return HandFrame(t, np.array([[p.x, p.y, p.z] for p in w]), np.full(N_HAND, h.score), lat,
                         np.array([[p.x, p.y] for p in im]), h.category_name)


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


class RtmHand:
    """rtmlib Hand (RTMDet-nano detector + RTMPose-m hand) on onnxruntime. Detection runs every frame."""

    def __init__(self, device: str = "cpu", mode: str = "lightweight"):
        from rtmlib import Hand

        self._hand = Hand(mode=mode, backend="onnxruntime", device=device)

    def detect(self, bgr, t: float) -> HandFrame:
        t0 = time.perf_counter()
        kp, sc = self._hand(bgr)
        lat = (time.perf_counter() - t0) * 1000
        return from_rtm(t, kp, sc, (bgr.shape[1], bgr.shape[0]), lat)


MODELS = {"mediapipe-hand": MediaPipeHand, "rtmpose-hand": RtmHand}
