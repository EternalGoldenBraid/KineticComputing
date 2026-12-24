"""Per-trial metrics and the prediction-error loss for sphere-control trial logs (WP7.4, issue #8).

Reads the shared trial schema (see `trial_sim`): JSONL, one line per frame. Synthetic or recorded logs alike; no camera
frames exist in them.

    uv run python -m kineticcomputing.interface.trial_eval data/trials/sim.jsonl

Metrics per trial (cue active from the `cue_on` event; `tol`, `hold` as in `physics.Trial`):
  acquired / acq_time  first entry into the tol radius that is held for `hold` s, time from cue_on
  overshoot            largest excursion past the cue along the initial approach direction, in cube half-sides
  settling             time from cue_on after which the sphere stays within tol until the log ends (NaN if it does not)
  path                 sphere path length from cue_on
  throughput           Fitts-style bits/s: log2(D / W + 1) / acq_time, D = initial distance, W = 2 tol (acquired only)
  loss                 `loss(frames, kind)`, the one function that defines L(theta) for the evaluation
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .controlmode import Flux
from .predict import Theta, predicted_loss

FRAME_DT = 1.0 / 30.0


def load_trials(path: Path) -> dict[int, list[dict]]:
    trials = defaultdict(list)
    with Path(path).open() as f:
        for line in f:
            r = json.loads(line)
            trials[r["trial"]].append(r)
    return dict(trials)


def _arr(frames, key):
    return np.array([f[key] for f in frames], float)


def _cue_index(frames) -> int:
    return next((i for i, f in enumerate(frames) if f["event"] == "cue_on"), 0)


def trial_metrics(frames, tol: float = 0.15, hold: float = 0.3) -> dict:
    i0 = _cue_index(frames)
    fr = frames[i0:]
    t, r, c = _arr(fr, "t"), _arr(fr, "r"), np.asarray(fr[0]["cue"], float)
    t0, d = t[0], np.linalg.norm(r - c, axis=1)
    inside_since, acq = None, np.nan
    for k in range(len(t)):
        if d[k] <= tol:
            inside_since = t[k] if inside_since is None else inside_since
            if t[k] - inside_since >= hold:
                acq = inside_since - t0
                break
        else:
            inside_since = None
    d0 = float(d[0])
    u0 = (c - r[0]) / max(d0, 1e-9)
    out = np.nonzero(d > tol)[0]
    settle = np.nan if len(out) and out[-1] == len(d) - 1 else (t[out[-1] + 1] - t0 if len(out) else 0.0)
    ok = bool(np.isfinite(acq))
    return {
        "acquired": ok, "acq_time": float(acq), "overshoot": float(max(0.0, np.max((r - c) @ u0))),
        "settling": float(settle), "path": float(np.sum(np.linalg.norm(np.diff(r, axis=0), axis=1))),
        "throughput": float(np.log2(d0 / (2 * tol) + 1.0) / acq) if ok and acq > 0 else float("nan"),
        "distance": d0, "duration": float(t[-1] - t0),
    }


def replay_flux(frames, sim_dt: float = 1 / 120):
    """Re-run Flux on the logged nodes under the logged theta; per frame (F, P, u) at the sphere, before that frame's steps.

    F is the force the sphere feels, P = dF/dt there and u the injected drive there: the state `predict.py` starts from.
    Exact for the synthetic logs (same loop as `trial_sim`); for a recorded log it assumes the logged frame rate.
    """
    fx = Flux()
    for k, v in frames[0]["theta"].items():
        setattr(fx, k, float(v))
    out = []
    for i, f in enumerate(frames):
        r = np.asarray(f["r"], float)
        fx.observe(np.asarray(f["X"], float)[None], np.asarray(f["m"], float)[None], f["t"])
        out.append((fx.force(r).copy(), fx.sample(r, fx.mom).copy(), fx.sample(r, fx.drive).copy()))
        n = max(1, round((frames[i + 1]["t"] - f["t"]) / sim_dt)) if i + 1 < len(frames) else 1
        for _ in range(n):
            fx.step(sim_dt)
    return out


def approach_windows(frames, stride: int = 10, settle_skip: float = 0.3) -> list[int]:
    """Frame indices that count: cue active, tracking valid, sphere moving towards the cue (not rest or loss)."""
    i0, c = _cue_index(frames), np.asarray(frames[0]["cue"], float)
    idx = []
    for i in range(i0, len(frames) - 1, stride):
        f = frames[i]
        r, v = np.asarray(f["r"], float), np.asarray(f["v"], float)
        if f["t"] - frames[i0]["t"] >= settle_skip and sum(f["m"]) > 0 and v @ (c - r) > 0:
            idx.append(i)
    return idx


def loss(frames, kind: str = "logged", theta: dict | None = None, s: float = 0.3, mu: float = 1.0, h: int = 30,
         t_ref: float = 6.0, replay=None) -> float:
    """L(theta) of one trial, in one place so the definition can be swapped (the parameter is `kind`).

    kind "logged": the simple form of the work package, on the logged trajectory. For every frame from cue_on over
        `t_ref` s (a trial that ended early is padded with its last state): |r_{t+h} - c|^2 / 2 s^2 + mu |v_{t+h}|^2 / 2,
        r_{t+h} read from the log `h` frames ahead; the mean over those frames.
    kind "coast" / "held": `predict.predicted_loss` (Gaussian rollout, KL to the default arrive-at-rest target) from the
        reduced state at the approach windows, theta = `theta` or the logged one; "coast" drops the drive, "held" keeps
        the drive at the sphere. Mean over the windows; NaN when the trial has none.
    """
    i0 = _cue_index(frames)
    c = np.asarray(frames[0]["cue"], float)
    if kind == "logged":
        r, v = _arr(frames, "r"), _arr(frames, "v")
        n = int(round(t_ref / FRAME_DT))
        idx = np.minimum(np.arange(i0, i0 + n) + h, len(frames) - 1)
        return float(np.mean(np.sum((r[idx] - c) ** 2, 1) / (2 * s**2) + mu * np.sum(v[idx] ** 2, 1) / 2))
    if kind not in ("coast", "held"):
        raise ValueError(f"unknown loss kind {kind!r}")
    th = {**frames[0]["theta"], **(theta or {})}
    p = Theta(rho=th["inertia"], gamma_s=th["damping"], k_s=th["restoring_pull"], kappa=th["push_gain"])
    rp = replay if replay is not None else replay_flux(frames)
    Q, vals = 1e-4 * np.eye(12), []  # a little process noise keeps the predicted covariance non-singular
    for i in approach_windows(frames):
        F, P, u = rp[i]
        m0 = np.concatenate([frames[i]["r"], frames[i]["v"], F, P])
        vals.append(predicted_loss(m0, np.zeros((12, 12)), u, p, c, h, FRAME_DT, kind, Q=Q))
    return float(np.mean(vals)) if vals else float("nan")


def summarise(trials: dict, **kw) -> dict:
    """Mean over trials of each metric (successful trials only for the times) and the success rate."""
    ms = [trial_metrics(f, **kw) for f in trials.values()]
    ok = [m for m in ms if m["acquired"]]

    def mean(key, rows):
        v = [m[key] for m in rows if np.isfinite(m[key])]
        return float(np.mean(v)) if v else float("nan")

    cap = [m["acq_time"] if m["acquired"] else m["duration"] for m in ms]  # a timeout counts as the time it ran
    return {"n": len(ms), "success": len(ok) / len(ms), "acq_time": mean("acq_time", ok),
            "time_to_cue_capped": float(np.mean(cap)),
            "overshoot": mean("overshoot", ms), "settling": mean("settling", ms), "path": mean("path", ms),
            "throughput": mean("throughput", ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    a = ap.parse_args()
    trials = load_trials(a.path)
    print(json.dumps(summarise(trials), indent=1))
    print("mean logged loss", np.mean([loss(f) for f in trials.values()]))


if __name__ == "__main__":
    main()
