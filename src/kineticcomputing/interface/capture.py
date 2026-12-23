"""Webcam pose frontend: camera -> MediaPipe Pose Landmarker -> pose log, plus a live view.

Live (records landmarks only, never frames):
    uv run --group camera python -m kineticcomputing.interface.capture --seconds 15 --out data/poses/run1.jsonl
Replay the same log through the same view, no camera:
    uv run --group camera python -m kineticcomputing.interface.capture --replay data/poses/run1.jsonl
Model (once):  data/models/pose_landmarker_lite.task from
    https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
Keys: Esc or q quits. The camera image is shown on screen only.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .pose import N_LM, PoseFrame, normalise, read_log, replay, summary, write_log

MODEL = "data/models/pose_landmarker_lite.task"
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (0, 11), (0, 12)]
GREEN, BLUE, DIM, FG = (110, 200, 120), (247, 195, 79), (100, 106, 116), (230, 230, 230)  # BGR


def draw_normalised(canvas, p, colour=BLUE):
    """Draw the body-relative pose (shoulder origin, shoulder-width units, y up) into the right panel."""
    h, w = canvas.shape[:2]
    cx, cy, s = w // 2, int(h * 0.35), h * 0.3
    cv2.line(canvas, (0, cy), (w, cy), (40, 44, 50), 1)
    if p is None:
        cv2.putText(canvas, "no pose (missing)", (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 220), 2)
        return
    pt = lambda i: (int(cx + s * p[i, 0]), int(cy - s * p[i, 1]))
    for a, b in BONES:
        cv2.line(canvas, pt(a), pt(b), colour, 3)
    for i in range(N_LM):
        cv2.circle(canvas, pt(i), 3, FG, -1)


def hud(img, lines):
    for k, s in enumerate(lines):
        cv2.putText(img, s, (12, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, FG, 1, cv2.LINE_AA)


class LiveCamera:
    """Camera + MediaPipe. read() returns (bgr image, PoseFrame, image-space landmarks or None)."""

    def __init__(self, camera: int = 0, num_poses: int = 1):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not Path(MODEL).exists():
            raise SystemExit(f"missing {MODEL}; see the module docstring for the download URL")
        self._mp = mp
        self._lmk = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.VIDEO, num_poses=num_poses))
        self._cap = cv2.VideoCapture(camera)
        if not self._cap.isOpened():
            raise SystemExit(f"cannot open camera {camera}")
        self.t0 = time.perf_counter()

    def read(self):
        ok, img = self._cap.read()
        t_cap = time.perf_counter()
        if not ok:
            return None
        t = t_cap - self.t0
        mp = self._mp
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = self._lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000))
        lat = (time.perf_counter() - t_cap) * 1000
        if not res.pose_world_landmarks:
            return img, PoseFrame(t, None, None, lat), None
        w = res.pose_world_landmarks[0]
        fr = PoseFrame(t, np.array([[p.x, p.y, p.z] for p in w]), np.array([p.visibility for p in w]), lat)
        return img, fr, [(p.x, p.y) for p in res.pose_landmarks[0]]

    def read_all(self):
        """(bgr image, t, latency ms, people): each person is (world landmarks (33, 3), visibility (33,), image xy (33, 2)). None at end."""
        ok, img = self._cap.read()
        t_cap = time.perf_counter()
        if not ok:
            return None
        t, mp = t_cap - self.t0, self._mp
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = self._lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000))
        people = [(np.array([[p.x, p.y, p.z] for p in w]), np.array([p.visibility for p in w]), np.array([[p.x, p.y] for p in im]))
                  for w, im in zip(res.pose_world_landmarks, res.pose_landmarks)]
        return img, t, (time.perf_counter() - t_cap) * 1000, people

    def close(self):
        self._cap.release()
        self._lmk.close()


def run_live(a):
    cam = LiveCamera(a.camera)
    frames = []
    while True:
        out = cam.read()
        if out is None:
            break
        img, fr, img_lm = out
        frames.append(fr)
        for x, y in img_lm or []:
            cv2.circle(img, (int(x * img.shape[1]), int(y * img.shape[0])), 3, GREEN, -1)
        panel = np.full((img.shape[0], 360, 3), (20, 17, 17), np.uint8)
        draw_normalised(panel, normalise(fr))
        s = summary(frames[-60:])
        hud(img, [f"LIVE  {s.get('fps', 0):4.1f} fps  latency {fr.latency_ms:4.0f} ms",
                  "frames are shown only, never saved"])
        cv2.imshow("kinetic capture", np.hstack([img, panel]))
        if (cv2.waitKey(1) & 0xFF) in (27, ord("q")) or (a.seconds and fr.t >= a.seconds):
            break
    cam.close()
    cv2.destroyAllWindows()
    return frames


def run_replay(a):
    header, frames = read_log(a.replay)
    for fr in replay(frames, a.speed):
        panel = np.full((480, 360, 3), (20, 17, 17), np.uint8)
        draw_normalised(panel, normalise(fr))
        hud(panel, [f"REPLAY t {fr.t:5.2f} s"])
        cv2.imshow("kinetic replay", panel)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            break
    cv2.destroyAllWindows()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this many seconds (0 = until quit)")
    ap.add_argument("--out", default="")
    ap.add_argument("--replay", default="")
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    frames = run_replay(a) if a.replay else run_live(a)
    stats = summary(frames)
    print(json.dumps(stats, indent=1))
    if a.out and not a.replay:
        write_log(Path(a.out), frames, {"source": "webcam", "estimator": "mediapipe pose_landmarker_lite", "summary": stats})
        print("wrote", a.out)


if __name__ == "__main__":
    main()
