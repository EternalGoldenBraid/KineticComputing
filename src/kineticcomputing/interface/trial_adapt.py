"""Closed-loop test of online adaptation against the synthetic user (WP7.4, issue #8). Synthetic data only.

    uv run --group diff python -m kineticcomputing.interface.trial_adapt --out docs/public/trials

The unchanged `adapt.Adapter` (Moss) sits in the loop of `trial_sim.run_trial` through its `hook`, one `update` per 30 Hz
frame, exactly as the app calls it. One session = `n` trials with theta carried over, the sphere and substrate restarted
at every trial. Conditions per seed (same cues and user noise in every condition):
  off      fixed baseline theta
  pc/bptt  adaptation on (Adapter(mode)), theta carried across trials
  frozen   the final theta of the pc run applied from trial 1 and never changed (a decoder-only control: does the learned
           theta help the same user from the start, without learning during the session?)
Writes adapt.json and adapt-*.png. Needs torch (dependency group `diff`).
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from .controlmode import Flux
from .trial_eval import summarise
from .trial_sim import UserParams, random_cue, run_session, run_trial, theta_of

T975_4 = 2.776  # Student t, 4 degrees of freedom (5 seeds)
ADAPTED = ("kappa", "rho", "gamma_s", "k_s")
USERS = {
    "default": UserParams(),
    "slow": UserParams(kp=1.5, v_max=0.6, max_acc=2.5),
    "fast": UserParams(kp=5.0, v_max=2.0, max_acc=12.0, kd=0.3),
    "noisy": UserParams(perceive_noise=0.08, motor_noise=1.5, node_noise=0.01),
    "delayed": UserParams(delay=0.3, cue_delay=0.8),
}
STRESS = {
    "tracking loss 1 s": ({"dropout": (1.0, 1.0)}, UserParams()),
    "cue jump at 1 s": ({"cue_jump": (1.0, (-0.6, 0.5, 0.4))}, UserParams()),
    "user stops at 1 s": ({"stop": 1.0}, UserParams()),
    "very large noise": ({}, UserParams(perceive_noise=0.25, motor_noise=4.0, node_noise=0.03)),
}


def _split(frames):
    tr = {}
    for f in frames:
        tr.setdefault(f["trial"], []).append(f)
    return tr


def adapt_session(n: int, seed: int, mode: str, user: UserParams, scenario: dict | None = None, commands=None) -> dict:
    """`n` trials with the adapter in the loop. `commands` maps a trial index to an adapter command run before it."""
    import torch

    torch.set_num_threads(1)
    from .adapt import Adapter

    ad, theta, frames, events, fx_last = Adapter(mode), theta_of(Flux()), [], [], [None]
    drift_log = []

    def hook(fx, sphere, cs, valid):
        fx_last[0] = fx
        note = ad.update(fx, sphere, cs, valid)
        if note:
            events.append({"trial": cs.index, "note": note})

    for i in range(n):
        for what in (commands or {}).get(i, []):
            if what == "reset":  # needs a Flux with the baseline applied; apply to a throwaway object
                fx = Flux(**{k: theta[k] for k in theta})
                ad.command("reset", fx, type("S", (), {"mass": 1.0, "gamma": 1.5})())
                theta.update({k: float(getattr(fx, k)) for k in ADAPTED})
            else:
                fx = Flux(**{k: theta[k] for k in theta})
                ad.command(what, fx, type("S", (), {"mass": 1.0, "gamma": 1.5})())
        cue = random_cue(np.random.default_rng([seed, i, 1]))
        fr = run_trial(i, cue, theta, user, seed=seed * 100003 + i, hook=hook if mode != "off" else None, scenario=scenario)
        frames += fr
        theta.update({k: v for k, v in fr[-1]["theta"].items() if k in ADAPTED})
        base = ad.theta0
        drift_log.append({k: (100 * (theta[k] / getattr(base, k) - 1) if base else 0.0) for k in ADAPTED})
    return {"frames": frames, "theta": dict(theta), "events": events, "state": ad.state, "drift": drift_log,
            "theta0": None if ad.theta0 is None else {k: getattr(ad.theta0, k) for k in ADAPTED}}


def _summ(frames, tail: int | None = None):
    tr = _split(frames)
    if tail:
        tr = {k: v for k, v in tr.items() if k >= max(tr) + 1 - tail}
    s = summarise(tr)
    return {k: s[k] for k in ("success", "time_to_cue_capped", "overshoot")}


def one_user(args):
    """Condition set for one (user, seed): off, pc, bptt (optional), frozen at the pc final theta."""
    name, seed, n, modes = args
    user = USERS[name]
    base = theta_of(Flux())
    out = {"user": name, "seed": seed}
    out["off"] = _summ(run_session(n, base, seed, user))
    out["off_tail"] = _summ(run_session(n, base, seed, user), tail=10)
    for mode in modes:
        s = adapt_session(n, seed, mode, user)
        out[mode] = _summ(s["frames"])
        out[mode + "_tail"] = _summ(s["frames"], tail=10)
        out[mode + "_final_drift_pct"] = s["drift"][-1]
        out[mode + "_state"] = s["state"]
        out[mode + "_events"] = s["events"][:3]
        out[mode + "_max_abs_drift_pct"] = max(abs(v) for d in s["drift"] for v in d.values())
        if mode == "pc":
            fz = run_session(n, {**base, **s["theta"]}, seed, user)
            out["frozen"] = _summ(fz)
    return out


def stress(args):
    name, seed, n = args
    scenario, user = STRESS[name]
    s = adapt_session(n, seed, "pc", user, scenario)
    th = s["theta"]
    tr = _split(s["frames"])
    oc = [f[-1]["event"] for f in tr.values()]
    ok = all(np.isfinite(v) for v in th.values())
    bounds = max(abs(v) for d in s["drift"] for v in d.values())
    return {"scenario": name, "seed": seed, "finite": bool(ok), "state": s["state"], "events": s["events"][:3],
            "max_abs_drift_pct": bounds, "acquired": oc.count("acquired") / len(oc),
            "theta_finite_positive": bool(ok and all(v > 0 for v in th.values()))}


def command_test(seed: int = 0, n: int = 14):
    """Freeze at trial 6 (theta must not move afterwards), reset at trial 10 (theta must return to the baseline)."""
    s = adapt_session(n, seed, "pc", UserParams(), commands={6: ["freeze"], 10: ["reset"]})
    d = s["drift"]
    frozen_moved = max(abs(d[k][key] - d[5][key]) for k in (6, 7, 8, 9) for key in ADAPTED)
    return {"drift_before_freeze_pct": d[5], "max_drift_change_while_frozen_pct": float(frozen_moved),
            "drift_after_reset_pct": d[10], "state": s["state"], "events": s["events"][:3]}


def ci(vals):
    v = np.asarray(vals, float)
    h = T975_4 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    return float(v.mean()), float(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("docs/public/trials"))
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    seeds = range(a.seeds)
    with ProcessPoolExecutor() as ex:
        main_runs = list(ex.map(one_user, [("default", s, a.trials, ("pc", "bptt")) for s in seeds]))
        users = list(ex.map(one_user, [(u, s, a.trials, ("pc",)) for u in USERS if u != "default" for s in seeds]))
        st = list(ex.map(stress, [(k, s, 20) for k in STRESS for s in seeds]))
    res = {"trials": a.trials, "seeds": a.seeds, "main": main_runs, "users": users, "stress": st,
           "commands": command_test()}
    (a.out / "adapt.json").write_text(json.dumps(res, indent=1))
    summary(res)


def summary(res):
    runs = res["main"] + res["users"]
    print("condition vs off, paired over seeds: mean difference +- 95%% CI (t, n=%d)" % res["seeds"])
    for user in USERS:
        rs = [r for r in runs if r["user"] == user]
        for cond in ("pc", "bptt", "frozen"):
            if cond not in rs[0]:
                continue
            row = []
            for key in ("time_to_cue_capped", "overshoot", "success"):
                m, h = ci([r[cond][key] - r["off"][key] for r in rs])
                row.append(f"{key} {m:+.3f}+-{h:.3f}")
            print(f"{user:8s} {cond:6s} " + "  ".join(row))
    for r in res["main"]:
        print("seed", r["seed"], "pc drift", {k: round(v) for k, v in r["pc_final_drift_pct"].items()}, r["pc_state"])
    for sc in STRESS:
        rs = [r for r in res["stress"] if r["scenario"] == sc]
        print(sc, "finite", all(r["finite"] for r in rs), "states", sorted({r["state"] for r in rs}),
              "max drift", round(max(r["max_abs_drift_pct"] for r in rs)), "acq", round(np.mean([r["acquired"] for r in rs]), 2))
    print("commands", json.dumps(res["commands"])[:400])


if __name__ == "__main__":
    main()
