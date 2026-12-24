"""WP7.20 synthetic evaluation: cell acquisition with the local gust at reach ell (synthetic pointer user, no camera data).

    uv run python -m kineticcomputing.interface.cell_gust_eval --out docs/public/cells --seeds 5

Sweeps ell (including infinity = global gust) x well depth {0, 0.1} x drive {direct push, wave carrier}; 30 reach cues per
session. Writes gust.json and gust.html (mean +- SD over seeds). The WP7.19 flux user (eval.json, reach) is the reference.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .cell_sim import Lattice, summarise
from .cell_user import run_gust_session

ELLS = (0.08, 0.15, 0.3, 0.5, 1.0, float("inf"))
DEPTHS = (0.0, 0.1)
DRIVES = ("direct", "carrier")
KEYS = ("success", "timeout", "time_ok", "neighbour_entries")


def one(a):
    drive, ell, depth, seed, cues = a
    _, lab = run_gust_session("reach", Lattice(depth=depth), seed, cues, ell, drive=drive)
    return {"drive": drive, "ell": None if not np.isfinite(ell) else ell, "depth": depth, "seed": seed, **summarise(lab["results"])}


def ms(x):
    x = np.asarray(x, float)
    return {"mean": float(np.nanmean(x)) if np.isfinite(x).any() else None, "sd": float(np.nanstd(x, ddof=1)) if np.isfinite(x).sum() > 1 else 0.0,
            "n": int(np.isfinite(x).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("docs/public/cells"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--cues", type=int, default=30)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    jobs = [(dr, e, d, s, a.cues) for dr in DRIVES for e in ELLS for d in DEPTHS for s in range(a.seeds)]
    with ProcessPoolExecutor(a.workers) as ex:
        runs = list(ex.map(one, jobs))
    agg = {}
    for r in runs:
        agg.setdefault(f"{r['drive']}/{r['ell']}/{r['depth']}", []).append(r)
    agg = {k: {m: ms([r[m] for r in v]) for m in KEYS} for k, v in agg.items()}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "gust.json").write_text(json.dumps({"version": "cell-gust-eval-0.1", "seeds": a.seeds, "cues": a.cues, "aggregate": agg, "runs": runs}, indent=1))
    for k, v in agg.items():
        print(k, {m: (round(x["mean"], 2) if x["mean"] is not None else None) for m, x in v.items()})


if __name__ == "__main__":
    main()
