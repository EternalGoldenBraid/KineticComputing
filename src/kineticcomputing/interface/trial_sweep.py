"""Sweep the substrate (rho, gamma_s) for the synthetic user and plot metric vs theta (WP7.4 sim, issue #8). Synthetic only.

    uv run python -m kineticcomputing.interface.trial_sweep --trials 16 --out docs/public/trials

Writes sweep.json and figures (PNG) under --out:
  sweep-metrics.png   heatmaps over (rho, gamma_s): success, time to cue (timeouts count as the time run), overshoot,
                      throughput, logged loss, predicted loss (coast)
  sweep-loss.png      per-theta loss against time to cue, with the rank correlation
  sweep-offpolicy.png the predicted loss (coast and held) of the states recorded at the default theta, re-evaluated under
                      every grid theta, against the on-policy time to cue
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .controlmode import Flux
from .trial_eval import loss, replay_flux, summarise
from .trial_sim import THETA_KEYS, run_session, theta_of

RHO = [0.1, 0.25, 0.5, 1.0, 2.0]
GAMMA_S = [0.25, 0.5, 1.0, 2.0, 4.0]
KINDS = ("logged", "coast", "held")


def _split(frames):
    tr = {}
    for f in frames:
        tr.setdefault(f["trial"], []).append(f)
    return tr


def evaluate(args):
    rho, gs, n, seed = args
    theta = {**theta_of(Flux()), "inertia": rho, "damping": gs}
    trials = _split(run_session(n, theta, seed))
    out = {"rho": rho, "gamma_s": gs, **summarise(trials)}
    for kind in KINDS:
        v = [loss(f, kind) for f in trials.values()]
        out[f"loss_{kind}"] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    return out


def offpolicy(n, seed):
    """States of one session at the default theta; the predicted loss re-evaluated under each grid theta (same states)."""
    trials = _split(run_session(n, theta_of(Flux()), seed))
    reps = {i: replay_flux(f) for i, f in trials.items()}
    res = []
    for rho in RHO:
        for gs in GAMMA_S:
            row = {"rho": rho, "gamma_s": gs}
            for kind in ("coast", "held"):
                v = [loss(f, kind, theta={"inertia": rho, "damping": gs}, replay=reps[i]) for i, f in trials.items()]
                row[f"loss_{kind}"] = float(np.nanmean(v))
            res.append(row)
    return res


def rank_corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def _grid(rows, key):
    z = np.full((len(GAMMA_S), len(RHO)), np.nan)
    for r in rows:
        z[GAMMA_S.index(r["gamma_s"]), RHO.index(r["rho"])] = r[key]
    return z


def plot(rows, off, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..palette import BG, FG, GRID

    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": FG,
                         "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG, "axes.edgecolor": GRID})
    panels = [("success", "success rate", "viridis"), ("time_to_cue_capped", "time to cue (s)", "viridis_r"),
              ("overshoot", "overshoot (cube half-sides)", "viridis_r"), ("throughput", "throughput (bits/s)", "viridis"),
              ("loss_logged", "L logged trajectory", "viridis_r"), ("loss_coast", "L predicted (coast)", "viridis_r")]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, (key, title, cm) in zip(axs.ravel(), panels):
        z = _grid(rows, key)
        im = ax.imshow(z, origin="lower", cmap=cm, aspect="auto")
        ax.set_xticks(range(len(RHO)), RHO)
        ax.set_yticks(range(len(GAMMA_S)), GAMMA_S)
        ax.set_xlabel("rho (inertia)")
        ax.set_ylabel("gamma_s (damping)")
        ax.set_title(title, color=FG)
        for (i, j), v in np.ndenumerate(z):
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2g}", ha="center", va="center", color="#ffffff", fontsize=8)
        fig.colorbar(im, ax=ax)
    fig.suptitle("Synthetic user: metrics over substrate theta (n trials per cell, same cues in every cell)", color=FG)
    fig.tight_layout()
    fig.savefig(out / "sweep-metrics.png", dpi=110)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.3))
    y = [r["time_to_cue_capped"] for r in rows]
    for ax, kind, col in zip(axs, KINDS, ("#4fc3f7", "#ffb74d", "#81c784")):
        x = [r[f"loss_{kind}"] for r in rows]
        ax.scatter(x, y, color=col)
        ax.set_xlabel(f"L ({kind})")
        ax.set_ylabel("time to cue (s)")
        ax.set_title(f"Spearman {rank_corr(x, y):+.2f}", color=FG)
        if kind != "logged":
            ax.set_xscale("log")
    fig.suptitle("On-policy: does a lower loss go with a faster acquisition? (one point per theta)", color=FG)
    fig.tight_layout()
    fig.savefig(out / "sweep-loss.png", dpi=110)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, key, title in zip(axs, ("loss_coast", "loss_held"), ("L coast, default-theta states", "L held, default-theta states")):
        z = _grid(off, key)
        im = ax.imshow(z, origin="lower", cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(len(RHO)), RHO)
        ax.set_yticks(range(len(GAMMA_S)), GAMMA_S)
        ax.set_xlabel("rho")
        ax.set_ylabel("gamma_s")
        ax.set_title(title, color=FG)
        fig.colorbar(im, ax=ax)
        j, i = np.unravel_index(np.nanargmin(z), z.shape)[::-1]
        ax.plot(j, i, "x", color="#ef5350", ms=12, mew=2)
    z = _grid(rows, "time_to_cue_capped")
    im = axs[2].imshow(z, origin="lower", cmap="viridis_r", aspect="auto")
    axs[2].set_xticks(range(len(RHO)), RHO)
    axs[2].set_yticks(range(len(GAMMA_S)), GAMMA_S)
    axs[2].set_title("time to cue (on-policy), best marked", color=FG)
    axs[2].set_xlabel("rho")
    axs[2].set_ylabel("gamma_s")
    fig.colorbar(im, ax=axs[2])
    j, i = np.unravel_index(np.nanargmin(z), z.shape)[::-1]
    axs[2].plot(j, i, "x", color="#ef5350", ms=12, mew=2)
    fig.tight_layout()
    fig.savefig(out / "sweep-offpolicy.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("docs/public/trials"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(evaluate, [(r, g, a.trials, a.seed) for r in RHO for g in GAMMA_S]))
    off = offpolicy(a.trials, a.seed)
    (a.out / "sweep.json").write_text(json.dumps({"trials": a.trials, "seed": a.seed, "rows": rows, "offpolicy": off}, indent=1))
    plot(rows, off, a.out)
    y = [r["time_to_cue_capped"] for r in rows]
    for kind in KINDS:
        print(kind, "Spearman(loss, time to cue)", round(rank_corr([r[f"loss_{kind}"] for r in rows], y), 2))
    best = min(rows, key=lambda r: r["time_to_cue_capped"])
    print("best acquisition theta", best["rho"], best["gamma_s"], round(best["time_to_cue_capped"], 2))
    for kind in ("coast", "held"):
        m = min(off, key=lambda r: r[f"loss_{kind}"])
        print("off-policy argmin", kind, m["rho"], m["gamma_s"])


if __name__ == "__main__":
    main()
