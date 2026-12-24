"""WP7.6 follow-up: fuse the RGB and IR cameras at the keypoint level (offline; landmarks only, no frame is shown or stored).

Record both cameras at once (one thread and one MediaPipe hand model per camera, a shared perf_counter clock):
    uv run --group camera python -m kineticcomputing.interface.fuse_bench record --out data/hand/fuse1.jsonl [--rgb 0 --ir 2]
Protocol: CALIB five positions (centre, left, right, up, down) held ~2.5 s each, STILL hold, MOVE wave. Analyse (no camera):
    uv run python -m kineticcomputing.interface.fuse_bench analyse data/hand/fuse1.jsonl [--json out.json]

Analysis (positions in RGB image-width units, reported in RGB pixels):
  1. time offset: IR clock minus RGB clock that best aligns the move-phase wrist x (cross-correlation, 5 ms steps);
  2. mapping IR -> RGB image coordinates (similarity and homography) fitted on the CALIB holds; residual on the held-out
     STILL and MOVE pairs is the bias floor of any fusion;
  3. fusion on a common 30 Hz grid: x = w x_IR + (1 - w) x_RGB with (a) w = 0.5, (b) inverse-variance w from the first half
     of the still hold (evaluated on the second half), (c) w from detection confidence with a floor, and the single available
     camera on dropouts; compared with each camera alone and One-Euro on the better camera.
"""

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .filters import OneEuro

FORMAT = "fuse-bench-v1"
GRID_HZ = 30.0
MAX_GAP = 0.15  # s: a camera is "available" at a grid time only between two of its samples at most this far apart
W_FLOOR = 0.2  # confidence weights are clipped to [W_FLOOR, 1 - W_FLOOR]
ONE_EURO = (1.0, 3.0)
PROTOCOL = (("calib0", 2.5, "hold the hand still in the CENTRE of the view"), ("calib1", 2.5, "hold the hand still at the LEFT"),
            ("calib2", 2.5, "hold the hand still at the RIGHT"), ("calib3", 2.5, "hold the hand still HIGH"),
            ("calib4", 2.5, "hold the hand still LOW"), ("still", 10.0, "hold the hand STILL, close to the camera"),
            ("move", 10.0, "wave the hand quickly left-right"))


class _Bgr:
    def __init__(self, cap):
        self._cap = cap

    def read(self):
        ok, img = self._cap.read()
        if ok and (img.ndim == 2 or img.shape[2] == 1):
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return ok, img

    def __getattr__(self, name):
        return getattr(self._cap, name)


def record(out: Path, rgb: int, ir: int, scale: float = 1.0):
    from .hand import MODELS

    phase = {"name": "wait"}
    rows = {"rgb": [], "ir": []}
    stop = threading.Event()
    info = {}

    def worker(name, dev):
        cap = _Bgr(cv2.VideoCapture(dev))
        if not cap._cap.isOpened():
            info[name] = {"error": "cannot open"}
            return
        info[name] = {"device": dev, "width_px": cap.get(3), "height_px": cap.get(4)}
        model = MODELS["mediapipe-hand"](1)
        while not stop.is_set():
            ok, img = cap.read()
            t = time.perf_counter()
            if not ok:
                continue
            found = model.detect_all(img, t)
            h = found[0] if found else None
            rows[name].append({"phase": phase["name"], "t": round(t, 4), "wrist": None if h is None else h.img[0].tolist(),
                               "img21": None if h is None else np.round(h.img, 5).tolist(),
                               "score": None if h is None else float(h.score)})
        cap.release()

    threads = [threading.Thread(target=worker, args=a, daemon=True) for a in (("rgb", rgb), ("ir", ir))]
    for th in threads:
        th.start()
    time.sleep(2.0)
    if any("error" in v for v in info.values()) or len(info) < 2:
        stop.set()
        raise SystemExit(f"could not open both cameras: {info}")
    for name, dur, msg in PROTOCOL:
        for k in (2, 1):
            print(f"{name} in {k}: {msg}", flush=True)
            phase["name"] = "wait"
            time.sleep(1.0)
        print(f"{name}: GO", flush=True)
        phase["name"] = name
        time.sleep(dur)
    stop.set()
    for th in threads:
        th.join(timeout=3)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with Path(out).open("w") as f:
        f.write(json.dumps({"format": FORMAT, "cameras": info, "protocol": [p[:2] for p in PROTOCOL], "clock": "perf_counter"}) + "\n")
        for cam in ("rgb", "ir"):
            f.writelines(json.dumps({"cam": cam, **r}) + "\n" for r in rows[cam] if r["phase"] != "wait")
    for cam in ("rgb", "ir"):
        ts = [r["t"] for r in rows[cam] if r["phase"] in ("still", "move")]
        print(f"{cam}: {len(rows[cam])} frames, {(len(ts) - 1) / (ts[-1] - ts[0]):.1f} fps, "
              f"detected {np.mean([r['wrist'] is not None for r in rows[cam] if r['phase'] != 'wait']):.0%}")


# ---------------------------------------------------------------- analysis


def load(path: Path):
    with Path(path).open() as f:
        head = json.loads(f.readline())
        rows = [json.loads(line) for line in f]
    return head, rows


def series(rows, cam, phases):
    r = [x for x in rows if x["cam"] == cam and x["phase"] in phases]
    r.sort(key=lambda x: x["t"])
    t = np.array([x["t"] for x in r])
    xy = np.array([x["wrist"] if x["wrist"] is not None else [np.nan, np.nan] for x in r], float).reshape(-1, 2)
    sc = np.array([x["score"] if x["score"] is not None else 0.0 for x in r], float)
    return t, xy, sc


def interp(t, xy, sc, tg, max_gap=MAX_GAP):
    """Linear interpolation at tg between valid samples at most `max_gap` apart; NaN elsewhere. Confidence: nearest sample."""
    ok = ~np.isnan(xy[:, 0])
    tv, xv, sv = t[ok], xy[ok], sc[ok]
    out = np.full((len(tg), 2), np.nan)
    conf = np.zeros(len(tg))
    if len(tv) < 2:
        return out, conf
    i = np.clip(np.searchsorted(tv, tg), 1, len(tv) - 1)
    t0, t1 = tv[i - 1], tv[i]
    good = (tg >= tv[0]) & (tg <= tv[-1]) & (t1 - t0 <= max_gap)
    a = np.where(t1 > t0, (tg - t0) / np.maximum(t1 - t0, 1e-9), 0.0)[:, None]
    out[good] = ((1 - a) * xv[i - 1] + a * xv[i])[good]
    conf[good] = np.where(a[good, 0] < 0.5, sv[i - 1][good], sv[i][good])
    return out, conf


def estimate_offset(rows, span=0.3, step=0.005):
    """tau such that IR time - tau matches RGB time (tau > 0: the IR sample is stamped later than the same RGB event)."""
    t1, x1, _ = series(rows, "rgb", ("move",))
    t2, x2, _ = series(rows, "ir", ("move",))
    best = (np.inf, 0.0)
    taus = np.arange(-span, span + 1e-9, step)
    grid = np.arange(max(t1[0], t2[0]) + span, min(t1[-1], t2[-1]) - span, 1 / 100)
    a, _ = interp(t1, x1, np.ones(len(t1)), grid)
    errs = []
    for tau in taus:
        b, _ = interp(t2 - tau, x2, np.ones(len(t2)), grid)
        ok = ~np.isnan(a[:, 0]) & ~np.isnan(b[:, 0])
        if ok.sum() < 50:
            errs.append(np.inf)
            continue
        A = np.c_[b[ok, 0], np.ones(ok.sum())]  # affine fit absorbs the camera mapping
        coef, *_ = np.linalg.lstsq(A, a[ok, 0], rcond=None)
        errs.append(float(np.mean((A @ coef - a[ok, 0]) ** 2)))
    errs = np.array(errs)
    k = int(np.argmin(errs))
    return float(taus[k]), errs


def pairs(rows, tau, phases, width):
    """(IR xy, RGB xy) pairs at IR sample times (offset-corrected), RGB interpolated, positions in RGB pixels."""
    t2, x2, _ = series(rows, "ir", phases)
    t1, x1, s1 = series(rows, "rgb", phases)
    a, _ = interp(t1, x1, s1, t2 - tau)
    ok = ~np.isnan(a[:, 0]) & ~np.isnan(x2[:, 0])
    return x2[ok], a[ok]


def fit_maps(src, dst):
    """Similarity (4 dof) and homography fits of IR -> RGB coordinates."""
    sim, _ = cv2.estimateAffinePartial2D(src.astype(np.float32), dst.astype(np.float32), method=cv2.LMEDS)
    hom, _ = cv2.findHomography(src.astype(np.float32), dst.astype(np.float32), 0)
    return {"similarity": sim, "homography": hom}


def apply_map(kind, M, xy):
    if M is None:
        return xy
    if kind == "similarity":
        return xy @ M[:, :2].T + M[:, 2]
    p = np.c_[xy, np.ones(len(xy))] @ M.T
    return p[:, :2] / p[:, 2:3]


def highpass_std(t, x):
    ok = ~np.isnan(x)
    t, x = t[ok], x[ok]
    if len(t) < 10:
        return float("nan")
    sm = np.array([x[(t > ti - 0.5) & (t < ti + 0.5)].mean() for ti in t])
    return float(np.std(x - sm))


def jitter(t, xy):
    return float(np.hypot(highpass_std(t, xy[:, 0]), highpass_std(t, xy[:, 1])))


def lag_ms(t, ref, x):
    ok = ~np.isnan(ref[:, 0]) & ~np.isnan(x[:, 0])
    if ok.sum() < 20:
        return float("nan")
    g = np.arange(t[ok][0], t[ok][-1], 0.005)
    a, b = np.interp(g, t[ok], ref[ok, 0]), np.interp(g, t[ok], x[ok, 0])
    a, b = a - a.mean(), b - b.mean()
    lags = np.arange(-20, 60)
    err = [np.mean((a[max(-s, 0): len(a) - max(s, 0)] - b[max(s, 0): len(b) - max(-s, 0)]) ** 2) for s in lags]
    return float(lags[int(np.argmin(err))] * 5)


def one_euro(t, xy, cfg=ONE_EURO, max_gap=0.5):
    f, out, last = OneEuro(*cfg), np.full_like(xy, np.nan), None
    for k in range(len(t)):
        if np.isnan(xy[k, 0]):
            continue
        if last is not None and t[k] - last > max_gap:
            f.reset()
        out[k] = f(xy[k], t[k])
        last = t[k]
    return out


def fuse(a, b, ca, cb, mode, var=None):
    """x = w b + (1 - w) a with a = RGB, b = IR (both on the grid, NaN when unavailable); the single camera on dropouts."""
    va, vb = ~np.isnan(a[:, 0]), ~np.isnan(b[:, 0])
    if mode == "fixed":
        w = np.full(len(a), 0.5)
    elif mode == "invvar":
        w = np.full(len(a), (1 / var["ir"]) / (1 / var["ir"] + 1 / var["rgb"]))
    else:
        w = np.clip(cb / np.maximum(ca + cb, 1e-9), W_FLOOR, 1 - W_FLOOR)
    w = np.where(va & vb, w, np.where(vb, 1.0, 0.0))
    out = np.where((va | vb)[:, None], w[:, None] * np.nan_to_num(b) + (1 - w[:, None]) * np.nan_to_num(a), np.nan)
    return out


def analyse(path: Path):
    head, rows = load(path)
    width = head["cameras"]["rgb"]["width_px"]
    tau, errs = estimate_offset(rows)
    calib = tuple(f"calib{i}" for i in range(5))
    src, dst = pairs(rows, tau, calib, width)
    maps = fit_maps(src, dst)
    out = {"header": head, "offset_ms": tau * 1000, "n_calib_pairs": int(len(src)), "mapping": {}}
    for kind, M in maps.items():
        res = {"calib_rms_px": float(np.sqrt(np.mean(np.sum((apply_map(kind, M, src) - dst) ** 2, 1)))) * width}
        for ph in ("still", "move"):
            s2, d2 = pairs(rows, tau, (ph,), width)
            res[f"{ph}_rms_px"] = float(np.sqrt(np.mean(np.sum((apply_map(kind, M, s2) - d2) ** 2, 1)))) * width
            res[f"{ph}_n"] = int(len(s2))
        out["mapping"][kind] = res
    kind = min(out["mapping"], key=lambda k: out["mapping"][k]["still_rms_px"])
    out["map_used"] = kind
    M = maps[kind]

    def common(phases):
        tr, xr, sr = series(rows, "rgb", phases)
        ti, xi, si = series(rows, "ir", phases)
        ti = ti - tau
        xi = apply_map(kind, M, xi)
        tg = np.arange(max(tr[0], ti[0]), min(tr[-1], ti[-1]), 1 / GRID_HZ)
        a, ca = interp(tr, xr, sr, tg)
        b, cb = interp(ti, xi, si, tg)
        return tg, a, b, ca, cb, (tr, xr), (ti, xi)

    tg, a, b, ca, cb, rg, ir = common(("still",))
    half = tg < tg[0] + (tg[-1] - tg[0]) / 2
    var = {"rgb": highpass_std(tg[half], a[half, 0]) ** 2 + highpass_std(tg[half], a[half, 1]) ** 2,
           "ir": highpass_std(tg[half], b[half, 0]) ** 2 + highpass_std(tg[half], b[half, 1]) ** 2}
    out["still_var_px2"] = {k: v * width**2 for k, v in var.items()}
    out["w_invvar_ir"] = (1 / var["ir"]) / (1 / var["ir"] + 1 / var["rgb"])
    ev = ~half
    tm, am, bm, cam, cbm, rgm, irm = common(("move",))
    ref_m = np.where(np.isnan(am) | np.isnan(bm), np.nan, (am + bm) / 2)
    best = "rgb" if var["rgb"] <= var["ir"] else "ir"
    eu = {}
    for ph, (t_, a_, b_, rg_, ir_) in {"still": (tg, a, b, rg, ir), "move": (tm, am, bm, rgm, irm)}.items():
        src_ = rg_ if best == "rgb" else ir_
        f = one_euro(src_[0], src_[1], ONE_EURO)
        eu[ph] = interp(src_[0], f, np.ones(len(src_[0])), t_)[0]
    methods = {"RGB alone": lambda ph, a_, b_, ca_, cb_, i: a_, "IR alone": lambda ph, a_, b_, ca_, cb_, i: b_,
               "fused (a) w=0.5": lambda ph, a_, b_, ca_, cb_, i: fuse(a_, b_, ca_, cb_, "fixed"),
               "fused (b) inverse variance": lambda ph, a_, b_, ca_, cb_, i: fuse(a_, b_, ca_, cb_, "invvar", var),
               "fused (c) confidence": lambda ph, a_, b_, ca_, cb_, i: fuse(a_, b_, ca_, cb_, "conf"),
               f"One-Euro{ONE_EURO} on {best.upper()}": lambda ph, a_, b_, ca_, cb_, i: eu[ph]}
    out["best_single"] = best
    out["methods"] = {}
    for name, fn in methods.items():
        xs = fn("still", a, b, ca, cb, 0)
        xm = fn("move", am, bm, cam, cbm, 0)
        out["methods"][name] = {
            "jitter_px": jitter(tg[ev], xs[ev]) * width,
            "n_still": int(np.sum(~np.isnan(xs[ev, 0]))),
            "missing_still": float(np.mean(np.isnan(xs[ev, 0]))),
            "missing_move": float(np.mean(np.isnan(xm[:, 0]))),
            "lag_ms_vs_mean_of_raw": lag_ms(tm, ref_m, xm)}
    out["raw_fps"] = {c: float((len(series(rows, c, ("still", "move"))[0]) - 1) /
                               np.ptp(series(rows, c, ("still", "move"))[0])) for c in ("rgb", "ir")}
    out["offset_curve"] = {"tau_ms": [], "mse": []}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--rgb", type=int, default=0)
    r.add_argument("--ir", type=int, default=2)
    a = sub.add_parser("analyse")
    a.add_argument("path", type=Path)
    a.add_argument("--json", type=Path)
    args = ap.parse_args()
    if args.cmd == "record":
        record(args.out, args.rgb, args.ir)
        return
    out = analyse(args.path)
    print(f"IR clock - RGB clock: {out['offset_ms']:.0f} ms; map {out['map_used']}; inverse-variance w_IR {out['w_invvar_ir']:.2f}")
    for k, v in out["mapping"].items():
        print(f"{k:11s} " + "  ".join(f"{m}={x:.3g}" for m, x in v.items()))
    for k, v in out["methods"].items():
        print(f"{k:34s} " + "  ".join(f"{m}={x:.3g}" for m, x in v.items()))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
