"""WP7.19 synthetic evaluation of the hexagonal cell substrate (synthetic traces only, no camera data).

    uv run python -m kineticcomputing.interface.cell_eval --out docs/public/cells --seeds 5

(1) Acquisition: a synthetic user steers the sphere to a cue cell, with the wells off and at several depths.
(2) Stop-cell prediction: p(cell at +1 s) from the sphere path forecast by coast / WindTPC (learning, frozen), against
    persistence and uniform. The predictor sees only the wind (F, P); the lattice force is a known substrate part.
    p(cell) is a Gaussian at the predicted endpoint, integrated per Voronoi cell by grid quadrature (a brute-force stand-in
    for `hexcell.cell_probabilities`); its isotropic sigma is fitted on the chronological training 60 % only.
(3) Spelling: groups of 5 adjacent cells in a row; a group is wrong if any cell is wrong.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .cell_sim import Lattice, run_session, summarise
from .wind_eval import H, TRAIN_FRAC, PlanarWind, make_predictor, run_causal, have_tpc

DEPTHS = (0.0, 0.05, 0.1, 0.2)
PRED_DEPTHS = (0.0, 0.1)
PREDICTORS = ("coast", "tpc", "tpc-frozen")
EVAL_VERSION = "cell-eval-0.1"
GRID = np.linspace(-1.4, 1.4, 141)


def cell_probabilities(lat: Lattice, mean: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """(N, ncell) Gaussian mass per Voronoi cell, isotropic sigma (N,), by quadrature on a fixed grid."""
    gx, gy = np.meshgrid(GRID, GRID)
    pts = np.stack([gx.ravel(), gy.ravel()], -1)
    owner = np.argmin(((pts[:, None] - lat.centres[None]) ** 2).sum(-1), axis=1)
    d2 = ((mean[:, None, :] - pts[None]) ** 2).sum(-1)
    w = np.exp(-d2 / (2 * sigma[:, None] ** 2))
    p = np.stack([w[:, owner == k].sum(1) for k in range(len(lat.centres))], 1)
    return (p + 1e-12) / (p + 1e-12).sum(1, keepdims=True)


def owner_of(lat: Lattice, xy: np.ndarray) -> np.ndarray:
    return np.argmin(((xy[:, None] - lat.centres[None]) ** 2).sum(-1), axis=1)


def prediction_metrics(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    top = p.argmax(1)
    conf = p.max(1)
    hit = top == y
    ll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-6, 1))
    edges = np.linspace(0, 1, bins + 1)
    rel, ece = [], 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            rel.append({"conf": float(conf[m].mean()), "acc": float(hit[m].mean()), "n": int(m.sum())})
            ece += m.mean() * abs(conf[m].mean() - hit[m].mean())
    return {"top1": float(hit.mean()), "logloss": float(ll.mean()), "ece": float(ece), "n": int(len(y)), "reliability": rel}


def predict_run(obs: dict, labels: dict, lat: Lattice) -> dict:
    nT = len(obs["t"])
    cut = int(TRAIN_FRAC * nT)
    fl = labels["flux"]
    extra = lat.force if lat.depth > 0 else None
    cue_t = np.array([e["t"] for e in labels["events"] if e["kind"] == "cue_on"])
    out, probs = {}, {}
    r = obs["r"][:, :2]
    for name in PREDICTORS:
        if name.startswith("tpc") and not have_tpc():
            continue
        pr = make_predictor(name, fl)
        log = run_causal(obs, pr, fl, t_from=0, freeze_at=cut if name.endswith("frozen") else None, extra=extra)
        fr = np.array(log.frame)
        end = np.stack(log.path)[:, -1, :2]
        probs[name] = (fr, end)
    fr = probs["coast"][0]
    y = owner_of(lat, r[fr + H])
    t = obs["t"][fr]
    train = fr < cut
    change = np.array([((cue_t > ti) & (cue_t <= ti + H / 30)).any() for ti in t])
    moving = np.linalg.norm(obs["v"][fr, :2], axis=1) > 0.1
    windows = {"all": ~train, "change": ~train & change, "moving": ~train & moving, "steady": ~train & ~change}
    ends = {k: v[1] for k, v in probs.items()}
    ends["persistence"] = r[fr]
    for name, end in ends.items():
        res = np.linalg.norm(end[train] - r[fr + H][train], axis=1)
        sig = np.full(len(fr), max(float(np.sqrt((res**2).mean() / 2)), 0.03))
        p = cell_probabilities(lat, end, sig)
        out[name] = {"sigma": float(sig[0]), **{w: prediction_metrics(p[m], y[m]) for w, m in windows.items() if m.sum() > 20}}
    out["uniform"] = {w: prediction_metrics(np.full((int(m.sum()), len(lat.centres)), 1 / len(lat.centres)), y[m])
                      for w, m in windows.items() if m.sum() > 20}
    return out


def one(args):
    kind, depth, seed, n_cues, do_pred = args
    lat = Lattice(depth=depth)
    obs, lab = run_session(kind, lat, seed, n_cues)
    res = {"kind": kind, "depth": depth, "seed": seed, "obs_sha256": lab["obs_sha256"], "acq": summarise(lab["results"])}
    ok = [r["ok"] for r in lab["results"]]
    if kind == "spell":
        g = [ok[i:i + 5] for i in range(0, len(ok) - 4, 5)]
        res["sequence_error"] = float(np.mean([not all(x) for x in g]))
        res["cell_error"] = float(1 - np.mean(ok))
    if do_pred:
        res["pred"] = predict_run(obs, lab, lat)
    return res


def ms(x):
    x = np.asarray(x, float)
    return {"mean": float(np.nanmean(x)), "sd": float(np.nanstd(x, ddof=1)) if len(x) > 1 else 0.0, "n": int(len(x))}


def aggregate(runs: list[dict]) -> dict:
    agg = {}
    for kind in ("reach", "spell"):
        for d in DEPTHS:
            rs = [r for r in runs if r["kind"] == kind and r["depth"] == d]
            if not rs:
                continue
            a = {k: ms([r["acq"][k] for r in rs]) for k in ("success", "wrong_cell", "timeout", "time_ok", "neighbour_entries", "cells_entered")}
            if kind == "spell":
                a["sequence_error"] = ms([r["sequence_error"] for r in rs])
                a["cell_error"] = ms([r["cell_error"] for r in rs])
            agg[f"{kind}/{d}"] = {"acq": a}
            ps = [r["pred"] for r in rs if "pred" in r]
            if ps:
                pa = {}
                for name in ps[0]:
                    pa[name] = {}
                    for w in ps[0][name]:
                        if w == "sigma":
                            continue
                        got = [p[name][w] for p in ps if w in p[name]]
                        pa[name][w] = {k: ms([g[k] for g in got]) for k in ("top1", "logloss", "ece")}
                        pa[name][w]["reliability"] = [b for g in got for b in g["reliability"]]
                agg[f"{kind}/{d}"]["pred"] = pa
    return agg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("docs/public/cells"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--cues", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor

    jobs = [(k, d, s, a.cues, k == "spell" and d in PRED_DEPTHS) for k in ("reach", "spell") for d in DEPTHS for s in range(a.seeds)]
    with ProcessPoolExecutor(a.workers) as ex:
        runs = list(ex.map(one, jobs))
    res = {"version": EVAL_VERSION, "seeds": a.seeds, "cues": a.cues, "horizon_frames": H, "train_frac": TRAIN_FRAC,
           "aggregate": aggregate(runs), "runs": [{k: v for k, v in r.items() if k != "pred"} for r in runs]}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "eval.json").write_text(json.dumps(res, indent=1))
    for k, v in res["aggregate"].items():
        print(k, {m: round(x["mean"], 3) for m, x in v["acq"].items()})
        for n, w in v.get("pred", {}).items():
            print("   ", n, {k2: (round(x["top1"]["mean"], 3), round(x["logloss"]["mean"], 2)) for k2, x in w.items()})


if __name__ == "__main__":
    main()
