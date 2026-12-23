"""Face jitter-at-rest recorder and analyser (WP7.14, issue #19). Saves landmarks and timings only, never a frame.

    uv run python -m kineticcomputing.interface.face_bench record --out data/face/run1.jsonl
    uv run python -m kineticcomputing.interface.face_bench analyse data/face/run1.jsonl

`record`: 10 s looking at the screen as still as possible (`still`), then 10 s turning the head left-right and
nodding slowly (`move`). Rows hold the nose tip, the head-pose angles, mouth-open and brow-up scores, latency.
`analyse` reports high-passed jitter std (1 s moving average removed, as in hand_bench), frame-to-frame RMS,
missing rate and fps, for none / One-Euro, on the nose (px of image width) and on yaw, pitch, roll (degrees).
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .face import MediaPipeFace
from .hand_bench import FILTERS, _filter, _highpass_std

ANGLES = ("yaw", "pitch", "roll")


def record(out: Path, still: float, move: float, camera: int):
    cap = cv2.VideoCapture(camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {camera}")
    face, rows, t0 = MediaPipeFace(), [], time.perf_counter()
    width = cap.get(3)
    for phase, dur, msg in (("still", still, "look at the screen, head STILL"),
                            ("move", move, "turn the head left-right and nod slowly")):
        for k in (3, 2, 1):
            print(f"{phase} in {k}: {msg}", flush=True)
            end = time.perf_counter() + 1
            while time.perf_counter() < end:
                cap.read()
        print(f"{phase}: GO", flush=True)
        end = time.perf_counter() + dur
        while time.perf_counter() < end:
            ok, img = cap.read()
            if not ok:
                continue
            ff = face.detect(img, time.perf_counter() - t0)
            row = {"phase": phase, "t": round(ff.t, 4), "latency_ms": round(ff.latency_ms, 2), "nose": None}
            if ff.present:
                ypr = ff.yaw_pitch_roll
                row.update(nose=ff.keypoint("nose_tip")[:2].tolist(), mouth_open=round(ff.mouth_open, 4),
                           brow_up=round(ff.brow_up, 4), **(dict(zip(ANGLES, ypr)) if ypr else {}))
            rows.append(row)
    cap.release()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with Path(out).open("w") as f:
        f.write(json.dumps({"format": "face-bench-v1", "width_px": width, "device": camera,
                            "still_s": still, "move_s": move}) + "\n")
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"wrote {len(rows)} frames to {out}")


def _series(rows, key, scale=1.0):
    x = np.full((len(rows), 2 if key == "nose" else 1), np.nan)
    for k, r in enumerate(rows):
        v = r.get(key)
        if v is not None:
            x[k] = np.asarray(v) * scale
    return x


def analyse(path: Path):
    with Path(path).open() as f:
        header = json.loads(f.readline())
        rows = [json.loads(line) for line in f]
    width, out = header["width_px"], {"header": header, "results": {}}
    pr = [r for r in rows if r["phase"] == "still"]
    t = np.array([r["t"] for r in pr])
    # angles are divided by 90 so One-Euro sees a ~unit range, as for the normalised nose
    for key, scale, unit in [("nose", width, "px"), *[(a, 90.0, "deg") for a in ANGLES]]:
        xy = _series(pr, key, 1.0 / scale if key != "nose" else 1.0)
        for fname, cfg in FILTERS.items():
            # filter in width-normalised units for the nose (as live), in degrees/90 for the angles
            f = _filter(xy, t, cfg) if cfg is not None else xy
            ok = ~np.isnan(f[:, 0])
            d = np.diff(f[ok], axis=0)
            std = (np.hypot(_highpass_std(t, f[:, 0]), _highpass_std(t, f[:, 1])) if key == "nose"
                   else _highpass_std(t, f[:, 0])) * scale
            out["results"][f"{key}|{fname}"] = {
                "unit": unit, "jitter_std": float(std),
                "jitter_rms": float(np.sqrt(np.mean(np.sum(d ** 2, axis=1)))) * scale
                if len(d) else float("nan"),
                "missing_rate": float(np.mean(~ok)), "n": int(ok.sum()),
                "fps": float((len(pr) - 1) / (t[-1] - t[0])) if len(pr) > 1 else float("nan"),
                "latency_ms_p50": float(np.percentile([r["latency_ms"] for r in pr], 50))}
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--still", type=float, default=10.0)
    r.add_argument("--move", type=float, default=10.0)
    r.add_argument("--device", type=int, default=0)
    a = sub.add_parser("analyse")
    a.add_argument("path", type=Path)
    args = ap.parse_args()
    if args.cmd == "record":
        record(args.out, args.still, args.move, args.device)
        return
    res = analyse(args.path)
    for k, v in res["results"].items():
        print(f"{k:24s} std {v['jitter_std']:.3f} {v['unit']}  rms {v['jitter_rms']:.3f}  "
              f"missing {v['missing_rate']:.1%}  n={v['n']}  {v['fps']:.1f} fps  p50 {v['latency_ms_p50']:.1f} ms")


if __name__ == "__main__":
    main()
