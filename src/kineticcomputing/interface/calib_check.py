"""WP7.25: do the RGB and IR cameras agree on real hands? Per-node residual of the 2D IR -> RGB map (landmarks only, no frames).

Input: a `fuse_bench record` file (21 landmarks per frame and camera, phases calib0-4 / still / move).
    uv run python -m kineticcomputing.interface.calib_check data/hand/fuse1.jsonl [--json out.json]

The map is fitted on the five CALIB holds with all 21 nodes (pixels of each camera) and judged on the held-out STILL and MOVE
pairs: residual = |map(IR node) - RGB node| in RGB pixels, per node, next to the palm length (wrist to middle knuckle) and the
same-camera jitter in the still hold. A planar map cannot follow a hand that changes depth between the two views (parallax); the
holds at five positions and the move phase show whether that matters here. Both cameras run the same landmark model, so errors
the two share are invisible to this check.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .fuse_bench import apply_map, estimate_offset, fit_maps, interp, load

PALM = (0, 9)  # wrist, middle-finger MCP
AGREE_PALM_FRAC = 0.10  # hypothesis: the cameras agree when the median node residual is under this share of the palm length


def landmarks(head, rows, cam, phases):
    """(t, P, score): P is (n, 21, 2) in the camera's own pixels, NaN where nothing was detected."""
    r = sorted((x for x in rows if x["cam"] == cam and x["phase"] in phases), key=lambda x: x["t"])
    size = np.array([head["cameras"][cam]["width_px"], head["cameras"][cam].get("height_px") or head["cameras"][cam]["width_px"]], float)
    P = np.full((len(r), 21, 2), np.nan)
    for i, x in enumerate(r):
        if x.get("img21") is not None:
            P[i] = np.asarray(x["img21"], float) * size
    return np.array([x["t"] for x in r]), P, np.array([x["score"] or 0.0 for x in r], float)


def node_pairs(head, rows, tau, phases):
    """IR node positions and the RGB nodes interpolated to the same instants (IR time - tau), both (m, 21, 2) in pixels."""
    ti, Pi, _ = landmarks(head, rows, "ir", phases)
    tr, Pr, sr = landmarks(head, rows, "rgb", phases)
    A = np.full_like(Pi, np.nan)
    if len(tr) > 1:
        for k in range(21):
            A[:, k], _ = interp(tr, Pr[:, k], sr, ti - tau)
    ok = ~np.isnan(A).any(axis=(1, 2)) & ~np.isnan(Pi).any(axis=(1, 2))  # whole hands only, so each node has the same sample set
    return Pi[ok], A[ok]


def residuals(kind, M, src, dst):
    """(m, 21) distances in RGB pixels between the mapped IR nodes and the RGB nodes."""
    flat = apply_map(kind, M, src.reshape(-1, 2))
    return np.linalg.norm(flat.reshape(src.shape) - dst, axis=2)


def jitter_px(head, rows, cam, phase="still"):
    """Per-node 2D SD of a camera's own landmarks over a still hold, in that camera's pixels (hand movement included, so an upper bound)."""
    _, P, _ = landmarks(head, rows, cam, (phase,))
    P = P[~np.isnan(P).any(axis=(1, 2))]
    return np.sqrt(np.sum(np.var(P, axis=0), axis=1)) if len(P) > 2 else np.full(21, np.nan)


def check(path) -> dict:
    return check_rows(*load(path))


def check_rows(head, rows) -> dict:
    tau, _ = estimate_offset(rows)
    calib = tuple(f"calib{i}" for i in range(5))
    src, dst = node_pairs(head, rows, tau, calib)
    if len(src) < 20:
        raise SystemExit(f"only {len(src)} paired whole hands in the calibration holds: not enough to fit a map")
    maps = fit_maps(src.reshape(-1, 2), dst.reshape(-1, 2))
    out = {"header": head, "offset_ms": tau * 1000, "n_calib_pairs": int(len(src)), "maps": {}, "palm_px": None}
    palm = np.linalg.norm(dst[:, PALM[0]] - dst[:, PALM[1]], axis=1)
    out["palm_px"] = {"mean": float(palm.mean()), "sd": float(palm.std()), "n": int(len(palm))}
    for kind, M in maps.items():
        if M is None:
            continue
        r = {"calib_rms_px": float(np.sqrt(np.mean(residuals(kind, M, src, dst) ** 2)))}
        for ph in ("still", "move"):
            s2, d2 = node_pairs(head, rows, tau, (ph,))
            if len(s2) == 0:
                continue
            res = residuals(kind, M, s2, d2)
            err = apply_map(kind, M, s2.reshape(-1, 2)).reshape(s2.shape) - d2
            r[ph] = {"n": int(len(s2)), "median_px": float(np.median(res)), "mean_px": float(res.mean()), "sd_px": float(res.std()),
                     "p90_px": float(np.percentile(res, 90)), "per_node_px": np.round(res.mean(0), 2).tolist(),
                     "bias_px": np.round(err.mean(axis=(0, 1)), 2).tolist(), "median_palm_frac": float(np.median(res) / palm.mean())}
        out["maps"][kind] = r
    out["jitter_px"] = {c: {"mean": float(np.nanmean(j)), "per_node": np.round(j, 2).tolist()} for c in ("rgb", "ir") for j in [jitter_px(head, rows, c)]}
    best = min((k for k in out["maps"] if "still" in out["maps"][k]), key=lambda k: out["maps"][k]["still"]["median_px"], default=None)
    out["best_map"] = best
    if best:
        frac = max(v["median_palm_frac"] for v in (out["maps"][best].get("still"), out["maps"][best].get("move")) if v)
        out["verdict"] = {"agree": bool(frac <= AGREE_PALM_FRAC), "worst_median_palm_frac": frac, "threshold": AGREE_PALM_FRAC, "label": "hypothesis threshold"}
    return out


def report(o: dict) -> str:
    lines = [f"pairs for the fit {o['n_calib_pairs']}, time offset {o['offset_ms']:.0f} ms, palm {o['palm_px']['mean']:.0f} ± {o['palm_px']['sd']:.0f} px (n={o['palm_px']['n']})"]
    for kind, r in o["maps"].items():
        lines.append(f"{kind}: fit rms {r['calib_rms_px']:.1f} px")
        for ph in ("still", "move"):
            if ph in r:
                v = r[ph]
                lines.append(f"  {ph:<5} n={v['n']:<4} residual median {v['median_px']:.1f} px, mean {v['mean_px']:.1f} ± {v['sd_px']:.1f}, p90 {v['p90_px']:.1f}; "
                             f"{v['median_palm_frac']:.0%} of the palm; bias ({v['bias_px'][0]:+.1f}, {v['bias_px'][1]:+.1f}) px")
    lines.append(f"own jitter in the still hold (px): RGB {o['jitter_px']['rgb']['mean']:.1f}, IR {o['jitter_px']['ir']['mean']:.1f}")
    if o.get("verdict"):
        v = o["verdict"]
        lines.append(f"verdict with {o['best_map']}: {'AGREE' if v['agree'] else 'DISAGREE'} (worst median {v['worst_median_palm_frac']:.0%} of palm, threshold {v['threshold']:.0%}, hypothesis)")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    o = check(a.path)
    print(report(o))
    if a.json:
        Path(a.json).write_text(json.dumps(o))


if __name__ == "__main__":
    main()
