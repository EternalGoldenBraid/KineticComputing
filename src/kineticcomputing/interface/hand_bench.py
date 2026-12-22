"""WP7.6 baseline: wrist jitter and filter lag, MediaPipe Pose wrist vs hand models (MediaPipe, RTMPose-hand).

Cross-model comparison without saving video: every model in --models runs live on the same camera frame in
one session, so all see identical input and only landmarks and timings are logged (hand-bench-v1).
A new model means a new session; sessions are comparable by protocol, not frame by frame.

Record (landmarks and timings only; the camera image is never shown or stored):
    uv run --group camera python -m kineticcomputing.interface.hand_bench record --out data/hand/run1.jsonl \
        [--models mediapipe-hand,rtmpose-hand] [--device N]
Protocol: a countdown, then STILL seconds holding one hand still in front of the camera, then MOVE seconds
waving it quickly left-right. Analyse (no camera):
    uv run python -m kineticcomputing.interface.hand_bench analyse data/hand/run1.jsonl [--json out.json]
Metrics, per estimator and filter setting, positions in image pixels (width-scaled, so comparable):
    jitter_std_px      std of the still-phase wrist after removing a 1 s moving average (tremor/noise, not drift)
    jitter_rms_px      RMS of frame-to-frame change in the still phase
    lag_ms             delay of the filtered wrist behind the raw wrist in the move phase (cross-correlation);
                       the filter's own lag only, estimator latency is reported separately
    fps, latency_ms, missing_rate
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .filters import OneEuro

FILTERS = {"none": None, "OneEuro(1,3)": (1.0, 3.0), "OneEuro(0.5,10)": (0.5, 10.0)}
POSE_WRISTS = (15, 16)


class _Bgr:
    """VideoCapture wrapper: single-channel (IR/GREY) frames become 3-channel BGR, colour frames pass through."""

    def __init__(self, cap):
        self._cap = cap

    def read(self):
        ok, img = self._cap.read()
        if ok and (img.ndim == 2 or img.shape[2] == 1):
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return ok, img

    def __getattr__(self, name):
        return getattr(self._cap, name)


def record(out: Path, still: float, move: float, camera: int, models: list[str], max_hands: int = 1):
    from .capture import LiveCamera
    from .hand import MODELS, HandFrame

    cam, hands = LiveCamera(camera), {m: MODELS[m](max_hands) for m in models}
    cam._cap = _Bgr(cam._cap)
    width = cam._cap.get(3)
    fourcc = int(cam._cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("ascii", "replace")
    print(f"device {camera}: {int(width)}x{int(cam._cap.get(4))} {fourcc}, driver-reported {cam._cap.get(cv2.CAP_PROP_FPS):.1f} fps")
    rows = []
    for phase, dur, msg in (("still", still, "hold ONE hand STILL, close to the camera"),
                            ("move", move, "wave the hand quickly left-right")):
        for k in (3, 2, 1):
            print(f"{phase} in {k}: {msg}", flush=True)
            end = time.perf_counter() + 1
            while time.perf_counter() < end:
                cam.read()
        print(f"{phase}: GO", flush=True)
        end = time.perf_counter() + dur
        while time.perf_counter() < end:
            r = cam.read()
            if r is None:
                continue
            img, pf, pose_img = r
            row = {"phase": phase, "t": round(pf.t, 4), "pose": {
                "latency_ms": round(pf.latency_ms, 2),
                "wrists": None if pose_img is None else [pose_img[i] for i in POSE_WRISTS]}}
            for name, hand in hands.items():  # every model sees the same frame; no frame is stored
                found = hand.detect_all(img, pf.t)
                hf = found[0] if found else HandFrame(pf.t, None, None, 0.0)
                if found:
                    hf.latency_ms = found[0].latency_ms
                row[name] = {"latency_ms": round(hf.latency_ms, 2),
                             "wrist": None if hf.img is None else hf.img[0].tolist(),
                             "img21": None if hf.img is None else np.round(hf.img, 5).tolist(),
                             "score": None if hf.vis is None else float(hf.vis[0])}
                if max_hands > 1:  # every hand; the keys above stay the lowest-id hand for `analyse`
                    row[name]["hands"] = [{"track_id": h.track_id, "handedness": h.handedness,
                                           "score": h.score, "img21": np.round(h.img, 5).tolist()} for h in found]
            rows.append(row)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with Path(out).open("w") as f:
        f.write(json.dumps({"format": "hand-bench-v1", "width_px": width, "models": models, "device": camera, "fourcc": fourcc, "still_s": still, "move_s": move}) + "\n")
        f.writelines(json.dumps(r) + "\n" for r in rows)
    for phase in ("still", "move"):
        ts = [r["t"] for r in rows if r["phase"] == phase]
        if len(ts) > 1:
            print(f"{phase}: achieved {(len(ts) - 1) / (ts[-1] - ts[0]):.1f} fps")
    print(f"wrote {len(rows)} frames to {out}")


def _xy(rows, source, side):
    xy = np.full((len(rows), 2), np.nan)
    for k, r in enumerate(rows):
        v = r["pose"]["wrists"][side] if source == "pose" and r["pose"]["wrists"] else \
            None if source == "pose" else r[source]["wrist"]
        if v is not None:
            xy[k] = v
    return xy


def _pose_side(rows, ref):
    """The pose wrist (left/right index) that follows the reference hand model's wrist."""
    d = [np.inf, np.inf]
    for side in (0, 1):
        diffs = [np.hypot(*np.subtract(r["pose"]["wrists"][side], r[ref]["wrist"]))
                 for r in rows if r["pose"]["wrists"] and r[ref]["wrist"]]
        d[side] = np.mean(diffs) if diffs else np.inf
    return int(np.argmin(d))


def _filter(xy, t, cfg, max_gap: float = 0.5):
    """One-Euro over the series; the filter restarts only after a gap longer than `max_gap` s (single dropped
    frames, e.g. alternating IR frames, are bridged because the filter takes dt from the timestamps)."""
    if cfg is None:
        return xy.copy()
    f, out, last = OneEuro(*cfg), np.full_like(xy, np.nan), None
    for k in range(len(t)):
        if np.isnan(xy[k, 0]):
            continue
        if last is not None and t[k] - last > max_gap:
            f.reset()
        out[k] = f(xy[k], t[k])
        last = t[k]
    return out


def _highpass_std(t, x):
    ok = ~np.isnan(x)
    t, x = t[ok], x[ok]
    if len(t) < 10:
        return float("nan")
    smooth = np.array([x[(t > ti - 0.5) & (t < ti + 0.5)].mean() for ti in t])
    return float(np.std(x - smooth))


def _lag_ms(t, raw, filt):
    ok = ~np.isnan(raw) & ~np.isnan(filt)
    if ok.sum() < 20:
        return float("nan")
    grid = np.arange(t[ok][0], t[ok][-1], 0.005)
    a, b = np.interp(grid, t[ok], raw[ok]), np.interp(grid, t[ok], filt[ok])
    a, b = a - a.mean(), b - b.mean()
    lags = np.arange(0, 60)  # 0..300 ms
    err = [np.mean((a[: len(a) - s] - b[s:]) ** 2) for s in lags]
    return float(lags[int(np.argmin(err))] * 5)


def analyse(path: Path):
    with Path(path).open() as f:
        header = json.loads(f.readline())
        rows = [json.loads(line) for line in f]
    models = header.get("models", ["mediapipe-hand"])
    # the hand may differ between phases, so the matching pose wrist is chosen per phase
    width = header["width_px"]
    side = {ph: _pose_side([r for r in rows if r["phase"] == ph], models[0]) for ph in ("still", "move")}
    out = {"header": header, "pose_side": side, "results": {}}
    for source in ["pose", *models]:
        for fname, cfg in FILTERS.items():
            res = {}
            for phase in ("still", "move"):
                pr = [r for r in rows if r["phase"] == phase]
                t = np.array([r["t"] for r in pr])
                xy = _xy(pr, source, side[phase]) * width
                filt = _filter(xy / width, t, cfg) * width  # filter in width-normalised units, as live
                res[phase] = (t, xy, filt, pr)
            t, xy, filt, pr = res["still"]
            ok = ~np.isnan(xy[:, 0])
            d = np.diff(filt[ok], axis=0)
            tm, xm, fm, pm = res["move"]
            out["results"][f"{source}|{fname}"] = {
                "jitter_std_px": float(np.hypot(_highpass_std(t, filt[:, 0]), _highpass_std(t, filt[:, 1]))),
                "jitter_rms_px": float(np.sqrt(np.mean(np.sum(d ** 2, axis=1)))) if len(d) else float("nan"),
                "lag_ms": _lag_ms(tm, xm[:, 0], fm[:, 0]),
                "missing_rate": float(np.mean(np.isnan(xy[:, 0]))),
                "missing_rate_move": float(np.mean(np.isnan(xm[:, 0]))),
                "fps": float((len(pr) - 1) / (t[-1] - t[0])) if len(pr) > 1 else float("nan"),
                "fps_move": float((len(pm) - 1) / (tm[-1] - tm[0])) if len(pm) > 1 else float("nan"),
                "latency_ms_p50": float(np.percentile([r[source]["latency_ms"] for r in pr], 50)),
                "latency_ms_p95": float(np.percentile([r[source]["latency_ms"] for r in pr], 95)),
                "n_still": int(ok.sum()),
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--still", type=float, default=10.0)
    r.add_argument("--move", type=float, default=10.0)
    r.add_argument("--device", "--camera", dest="camera", type=int, default=0,
                   help="V4L2 index; 0 = RGB, 2 = IR on this laptop")
    r.add_argument("--hands", type=int, default=1, help="max hands per model; >1 adds a per-frame `hands` list")
    r.add_argument("--models", default="mediapipe-hand", help="comma list from: mediapipe-hand, rtmpose-hand")
    a = sub.add_parser("analyse")
    a.add_argument("path", type=Path)
    a.add_argument("--json", type=Path)
    args = ap.parse_args()
    if args.cmd == "record":
        record(args.out, args.still, args.move, args.camera, args.models.split(","), args.hands)
        return
    out = analyse(args.path)
    print(f"pose wrist side per phase {out['pose_side']}")
    for k, v in out["results"].items():
        print(f"{k:24s} " + "  ".join(f"{m}={x:.3g}" for m, x in v.items()))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
