"""MediaPipe FaceLandmarker adapter (WP7.14, issue #19). Landmarks and timings only; no frame is stored.

`FaceFrame.lm` is (478, 3): x, y in normalised image coordinates (0..1, y down) and z in MediaPipe's relative
units (roughly the x scale, smaller = nearer the camera). `head` is the 4x4 face-to-camera transform that
MediaPipe reports (camera frame: x right, y up, z toward the viewer); `yaw_pitch_roll` are derived from it in
degrees. Sign convention (hypothesis, not yet checked against a live head): yaw is rotation about the camera y
axis, pitch about x, roll about z, each positive in the right-handed sense, from the rotation part with scale
removed. Frames are not mirrored; mirror before display, not before detection.

Named keypoints use the canonical 468-point mesh indices (`KEYPOINTS`), `blend` holds the 52 ARKit-style
blendshape scores by name, with `mouth_open` (jawOpen) and `brow_up` (mean of browInnerUp, browOuterUpLeft/Right).

Model (once): data/models/face_landmarker.task from
    https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
"""

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MODEL = "data/models/face_landmarker.task"
N_FACE = 478

KEYPOINTS = {
    "nose_tip": 1, "chin": 152,
    "right_eye_outer": 33, "right_eye_inner": 133, "left_eye_inner": 362, "left_eye_outer": 263,
    "mouth_right": 61, "mouth_left": 291, "right_brow": 105, "left_brow": 334,
}  # "right"/"left" are the subject's own sides on an unmirrored frame


@dataclass
class FaceFrame:
    t: float
    lm: np.ndarray | None  # (478, 3)
    head: np.ndarray | None = None  # (4, 4) face-to-camera transform
    blend: dict = field(default_factory=dict)  # blendshape name -> score 0..1
    latency_ms: float = 0.0

    @property
    def present(self) -> bool:
        return self.lm is not None

    def keypoint(self, name: str) -> np.ndarray | None:
        return None if self.lm is None else self.lm[KEYPOINTS[name]]

    @property
    def keypoints(self) -> dict[str, np.ndarray]:
        return {} if self.lm is None else {k: self.lm[i] for k, i in KEYPOINTS.items()}

    @property
    def yaw_pitch_roll(self) -> tuple[float, float, float] | None:
        return None if self.head is None else yaw_pitch_roll(self.head)

    @property
    def mouth_open(self) -> float:
        return self.blend.get("jawOpen", 0.0)

    @property
    def brow_up(self) -> float:
        return float(np.mean([self.blend.get(k, 0.0) for k in ("browInnerUp", "browOuterUpLeft", "browOuterUpRight")]))


def yaw_pitch_roll(m: np.ndarray) -> tuple[float, float, float]:
    """Degrees from a 4x4 (or 3x3) transform; column scale is removed first."""
    r = np.asarray(m, float)[:3, :3]
    r = r / np.linalg.norm(r, axis=0)
    yaw = np.arctan2(r[0, 2], r[2, 2])
    pitch = np.arctan2(-r[1, 2], np.hypot(r[0, 2], r[2, 2]))
    roll = np.arctan2(r[1, 0], r[1, 1])
    return tuple(float(np.degrees(a)) for a in (yaw, pitch, roll))


class MediaPipeFace:
    """VIDEO-mode FaceLandmarker for one face (tracks between frames)."""

    def __init__(self, model: str = MODEL):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not Path(model).exists():
            raise SystemExit(f"missing {model}; see the module docstring for the download URL")
        self._mp = mp
        self._lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model), running_mode=vision.RunningMode.VIDEO,
            num_faces=1, output_face_blendshapes=True, output_facial_transformation_matrixes=True))

    def detect(self, bgr, t: float) -> FaceFrame:
        import cv2

        t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self._lmk.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb),
                                         int(t * 1000))
        return face_from_result(t, res, (time.perf_counter() - t0) * 1000)


def face_from_result(t: float, res, latency_ms: float = 0.0) -> FaceFrame:
    if not res.face_landmarks:
        return FaceFrame(t, None, None, {}, latency_ms)
    lm = np.array([[p.x, p.y, p.z] for p in res.face_landmarks[0]])
    head = np.array(res.facial_transformation_matrixes[0]) if res.facial_transformation_matrixes else None
    blend = {b.category_name: float(b.score) for b in res.face_blendshapes[0]} if res.face_blendshapes else {}
    return FaceFrame(t, lm, head, blend, latency_ms)
