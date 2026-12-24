"""Pose-inference cost benchmark (WP7.6): MediaPipe pose / hand / face on the laptop CPU, no app.

Frames are grabbed from the live camera into RAM, never written to disk or shown, and every
configuration is timed on the SAME frames, so differences are the configuration, not the scene.
Output is timings and landmark statistics only.

    uv run --group camera python -m kineticcomputing.interface.perf_bench all --json docs/public/perf/perf.json

Sections: `camera` (read cost), `infer` (per-frame ms per model/option), `thread` (blocking loop vs
latest-frame-only worker), `dual` (two cameras at once).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import threading
import time
from pathlib import Path

import cv2
import numpy as np

MODELS = {"pose-lite": "data/models/pose_landmarker_lite.task", "pose-full": "data/models/pose_landmarker_full.task",
          "hand": "data/models/hand_landmarker.task", "face": "data/models/face_landmarker.task"}
WARM = 10


def grab(cam: int, n: int, w: int | None = None, h: int | None = None, mjpg: bool = False):
    cap = cv2.VideoCapture(cam, cv2.CAP_V4L2) if mjpg else cv2.VideoCapture(cam)
    if mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    if w:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {cam}")
    frames, stamps = [], []
    while len(frames) < n:
        ok, img = cap.read()
        if ok:
            frames.append(img)
            stamps.append(time.perf_counter())
    cap.release()
    return frames, stamps


class Model:
    """One MediaPipe landmarker with explicit options. call(bgr, t_ms) -> wrist-like xy (normalised) or None."""

    def __init__(self, kind, mode="VIDEO", delegate="CPU", threads=None, hands=1, blend=False, callback=None):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp, self.kind, self.mode = mp, kind, mode
        bo = {"model_asset_path": MODELS[kind]}
        if threads:
            bo["cpu_num_threads"] = threads
        bo["delegate"] = getattr(BaseOptions.Delegate, delegate)
        rm = getattr(vision.RunningMode, mode)
        kw = {"base_options": BaseOptions(**bo), "running_mode": rm}
        if mode == "LIVE_STREAM":
            kw["result_callback"] = callback
        if kind.startswith("pose"):
            self._lmk = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(**kw))
        elif kind == "hand":
            self._lmk = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(num_hands=hands, **kw))
        else:
            self._lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                num_faces=1, output_face_blendshapes=blend, output_facial_transformation_matrixes=blend, **kw))

    def _img(self, bgr):
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    @staticmethod
    def xy(res, kind):
        lm = res.pose_landmarks if kind.startswith("pose") else res.hand_landmarks if kind == "hand" else res.face_landmarks
        if not lm:
            return None
        p = lm[0][0]
        return np.array([p.x, p.y])

    def __call__(self, bgr, t_ms):
        img = self._img(bgr)
        if self.mode == "IMAGE":
            res = self._lmk.detect(img)
        elif self.mode == "VIDEO":
            res = self._lmk.detect_for_video(img, int(t_ms))
        else:
            self._lmk.detect_async(img, int(t_ms))
            return None
        return self.xy(res, self.kind)

    def close(self):
        self._lmk.close()


def stats_ms(ms):
    a = np.asarray(ms, float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max()), "n": int(len(a))}


def hp_std(t, x):
    """Std of the high-passed track (1/2-second moving average removed): the jitter proxy used on the benchmark page."""
    x = np.asarray(x, float)
    k = max(3, int(0.5 / np.median(np.diff(t))) | 1)
    sm = np.convolve(np.pad(x, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    return float(np.std(x - sm))


def time_model(make, frames, size=None):
    """Per-frame ms (cvtColor + Image + inference + result unpack) after WARM frames, plus detection rate and wrist jitter (px)."""
    m = make()
    ms, xy, t = [], [], []
    w = frames[0].shape[1]
    for i, f in enumerate(frames):
        if size:
            f = cv2.resize(f, size)
        t0 = time.perf_counter()
        p = m(f, i * 33.3)
        dt = (time.perf_counter() - t0) * 1000
        if i >= WARM:
            ms.append(dt)
            xy.append(p)
            t.append(i / 30)
    m.close()
    det = np.array([p is not None for p in xy])
    out = {"ms": stats_ms(ms), "detect_rate": float(det.mean())}
    if det.sum() > 20:
        a = np.array([p for p in xy if p is not None])
        out["jitter_px"] = float(np.hypot(hp_std(np.arange(len(a)) / 30, a[:, 0]), hp_std(np.arange(len(a)) / 30, a[:, 1])) * w)
    return out, xy


def infer(frames_vga, frames_hd):
    """Timing grid. Each entry: label -> {ms stats, detect_rate, jitter}. Wrist/landmark-0 tracks are kept for cross-config deviation."""
    res, tracks = {}, {}

    def run(label, make, frames=frames_vga, size=None):
        try:
            r, xy = time_model(make, frames, size)
        except Exception as e:  # noqa: BLE001 - an unavailable option is a result, not an error
            res[label] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
            print(f"{label:46s} ERROR {res[label]['error']}")
            return
        res[label] = r
        tracks[label] = xy
        print(f"{label:46s} {r['ms']['mean']:6.1f} ms  p95 {r['ms']['p95']:6.1f}  detect {r['detect_rate']:.2f}  jitter {r.get('jitter_px', float('nan')):.2f}")

    for kind in ("pose-lite", "pose-full", "hand", "face"):
        run(f"{kind} VIDEO 640x480", lambda k=kind: Model(k))
    run("hand IMAGE 640x480", lambda: Model("hand", "IMAGE"))
    run("pose-lite IMAGE 640x480", lambda: Model("pose-lite", "IMAGE"))
    run("face IMAGE 640x480", lambda: Model("face", "IMAGE"))
    run("hand VIDEO num_hands=2", lambda: Model("hand", hands=2))
    run("face VIDEO +blendshapes+matrix", lambda: Model("face", blend=True))
    for sz in ((480, 360), (320, 240)):
        for kind in ("pose-lite", "hand", "face"):
            run(f"{kind} VIDEO {sz[0]}x{sz[1]}", lambda k=kind: Model(k), size=sz)
    run("hand VIDEO 1280x720", lambda: Model("hand"), frames=frames_hd)
    run("pose-lite VIDEO 1280x720", lambda: Model("pose-lite"), frames=frames_hd)
    for n in (1, 2, 4, 8):
        for kind in ("pose-lite", "hand"):
            run(f"{kind} VIDEO cpu_num_threads={n}", lambda k=kind, n=n: Model(k, threads=n))
    for kind in ("hand", "pose-lite"):
        run(f"{kind} VIDEO delegate=GPU", lambda k=kind: Model(k, delegate="GPU"))
    return res, tracks


def deviation(tracks, ref, width=640):
    """RMS px distance of each configuration's landmark-0 track from `ref`'s, on frames both detected."""
    out = {}
    r = tracks.get(ref)
    for label, xy in tracks.items():
        kind = label.split()[0]
        if label == ref or kind != ref.split()[0] or r is None:
            continue
        d = [np.linalg.norm(a - b) for a, b in zip(xy, r) if a is not None and b is not None]
        if len(d) > 20:
            out[label] = float(np.sqrt(np.mean(np.square(d)))) * width
    return out


def pipeline(frames, stamps_hz=30.0, seconds=8.0, cam=0, mode="blocking", kinds=("hand",), cap_w=None):
    """Live: capture -> infer for `seconds`. blocking: one loop does read then every model. worker: a reader thread keeps
    only the latest frame, one worker thread per model infers on it; an app loop at 60 Hz (simulated, sleep-paced) must not be delayed.
    Returns end-to-end latency (capture stamp -> landmarks ready), processed fps per model, dropped capture frames, app-loop jitter."""
    cap = cv2.VideoCapture(cam)
    models = {k: Model(k) for k in kinds}
    lat = {k: [] for k in kinds}
    done = {k: 0 for k in kinds}
    read = [0]
    stop = threading.Event()
    app_dt = []
    t_end = time.perf_counter() + seconds
    if mode == "blocking":
        t0 = time.perf_counter()
        while time.perf_counter() < t_end:
            ok, img = cap.read()
            tc = time.perf_counter()
            if not ok:
                continue
            read[0] += 1
            for k, m in models.items():
                m(img, (tc - t0) * 1000)
                lat[k].append((time.perf_counter() - tc) * 1000)
                done[k] += 1
        app_period = None
    else:
        latest = {"f": None, "t": 0.0, "seq": 0}
        lock = threading.Lock()

        def reader():
            while not stop.is_set():
                ok, img = cap.read()
                if ok:
                    with lock:
                        latest.update(f=img, t=time.perf_counter(), seq=latest["seq"] + 1)
                    read[0] += 1

        def worker(k, m):
            seen, t0 = 0, time.perf_counter()
            while not stop.is_set():
                with lock:
                    f, tc, seq = latest["f"], latest["t"], latest["seq"]
                if f is None or seq == seen:
                    time.sleep(0.001)
                    continue
                seen = seq
                m(f, (tc - t0) * 1000)
                lat[k].append((time.perf_counter() - tc) * 1000)
                done[k] += 1

        ths = [threading.Thread(target=reader, daemon=True)] + [threading.Thread(target=worker, args=(k, m), daemon=True) for k, m in models.items()]
        for th in ths:
            th.start()
        nxt = time.perf_counter()
        while time.perf_counter() < t_end:  # the "app loop"
            nxt += 1 / 60
            time.sleep(max(0.0, nxt - time.perf_counter()))
            app_dt.append(time.perf_counter() - nxt)
        stop.set()
        for th in ths:
            th.join(timeout=2)
    cap.release()
    for m in models.values():
        m.close()
    out = {"mode": mode, "models": list(kinds), "seconds": seconds, "camera_frames": read[0],
           "processed_fps": {k: done[k] / seconds for k in kinds},
           "latency_ms": {k: stats_ms(lat[k][WARM:]) for k in kinds if len(lat[k]) > WARM + 5}}
    if app_dt:
        out["app_loop_late_ms"] = {"mean": float(np.mean(app_dt) * 1000), "p95": float(np.percentile(app_dt, 95) * 1000)}
    return out


def dual(seconds=8.0, rgb=0, ir=2):
    """Hand model on both cameras at once, one worker per camera (latest-frame-only). Per-camera processed fps and latency."""
    caps = {"rgb": cv2.VideoCapture(rgb), "ir": cv2.VideoCapture(ir)}
    if not all(c.isOpened() for c in caps.values()):
        return {"error": "could not open both cameras"}
    models = {c: Model("hand") for c in caps}
    lat = {c: [] for c in caps}
    n = {c: 0 for c in caps}
    stop = threading.Event()

    def loop(c):
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            ok, img = caps[c].read()
            tc = time.perf_counter()
            if not ok:
                continue
            if img.ndim == 2 or img.shape[2] == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            models[c](img, tc * 1000 % 1e9)
            lat[c].append((time.perf_counter() - tc) * 1000)
            n[c] += 1

    ths = [threading.Thread(target=loop, args=(c,)) for c in caps]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    for c in caps.values():
        c.release()
    for m in models.values():
        m.close()
    return {"fps": {c: n[c] / seconds for c in caps}, "latency_ms": {c: stats_ms(lat[c][WARM:]) for c in caps}}


def notify(msg):
    import subprocess

    print(msg, flush=True)
    subprocess.run(["notify-send", "-u", "critical", "perf_bench", msg], check=False, capture_output=True)
    sound = "/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga"
    if Path(sound).exists():
        subprocess.run(["paplay", sound], check=False, capture_output=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["camera", "infer", "thread", "dual", "all"])
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--frames", type=int, default=160)
    ap.add_argument("--json")
    ap.add_argument("--prompt", type=float, default=0.0, help="seconds of notice (desktop notification) before starting")
    a = ap.parse_args()
    if a.prompt:
        notify(f"Starting in {a.prompt:.0f} s and running ~2 min: keep one hand raised close to the camera, face in view, move slowly. Nothing is saved.")
        time.sleep(a.prompt)
    out = {"host": {"cpu": next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines() if ln.startswith("model name")), "?"),
                    "cores": os.cpu_count(), "python": platform.python_version(), "mediapipe": __import__("mediapipe").__version__,
                    "opencv": cv2.__version__}}
    out["load_start"] = os.getloadavg()
    if a.what in ("infer", "all"):
        vga, _ = grab(a.camera, a.frames)
        hd, _ = grab(a.camera, a.frames, 1280, 720, mjpg=True)
        out["frame_shapes"] = {"default": list(vga[0].shape), "hd": list(hd[0].shape)}
        out["infer"], tracks = infer(vga, hd)
        out["deviation_px"] = {k: deviation(tracks, f"{k} VIDEO 640x480") for k in ("pose-lite", "hand", "face")}
        del vga, hd
    if a.what in ("thread", "all"):
        out["thread"] = []
        for kinds in (("hand",), ("pose-lite", "hand", "face")):
            for mode in ("blocking", "worker"):
                r = pipeline(None, cam=a.camera, mode=mode, kinds=kinds)
                out["thread"].append(r)
                print(mode, kinds, {k: round(v, 1) for k, v in r["processed_fps"].items()}, {k: round(v["mean"], 1) for k, v in r["latency_ms"].items()}, r.get("app_loop_late_ms"))
    if a.what in ("dual", "all"):
        out["dual"] = dual()
        print("dual", out["dual"])
    out["load_end"] = os.getloadavg()
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
