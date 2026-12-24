import numpy as np

from kineticcomputing.interface.controlmode import Flux
from kineticcomputing.interface.trial_eval import loss, replay_flux, trial_metrics
from kineticcomputing.interface.trial_sim import run_session, run_trial, theta_of


def _frames(path, cue, dt=1 / 30):
    """A hand-made log: sphere positions `path` (T, 3), cue_on at the first frame."""
    th = theta_of(Flux())
    out = []
    for i, r in enumerate(path):
        v = (path[i] - path[i - 1]) / dt if i else np.zeros(3)
        out.append({"trial": 0, "t": i * dt, "cue": list(cue), "r": list(r), "v": list(v), "X": [[0, 0, 0]], "m": [1.0],
                    "theta": th, "event": "cue_on" if i == 0 else None, "meta": {}})
    return out


def test_metrics_overshoot_settling_throughput():
    cue = np.array([1.0, 0, 0])
    x = np.concatenate([np.linspace(0, 1.2, 30), np.linspace(1.2, 1.0, 30), np.full(30, 1.0)])
    m = trial_metrics(_frames(np.column_stack([x, 0 * x, 0 * x]), cue))
    assert m["acquired"] and abs(m["overshoot"] - 0.2) < 1e-9
    assert 1.2 < m["acq_time"] < 1.4 and abs(m["settling"] - m["acq_time"]) < 0.1
    assert m["throughput"] > 0
    miss = trial_metrics(_frames(np.zeros((60, 3)), cue))
    assert not miss["acquired"] and np.isnan(miss["throughput"]) and np.isnan(miss["settling"])


def test_logged_loss_prefers_settling_to_overshooting():
    cue = np.array([1.0, 0, 0])
    good = np.concatenate([np.linspace(0, 1.0, 40), np.full(60, 1.0)])
    bad = np.concatenate([np.linspace(0, 1.6, 40), np.linspace(1.6, 0.4, 60)])
    f = lambda x: _frames(np.column_stack([x, 0 * x, 0 * x]), cue)
    assert loss(f(good)) < loss(f(bad))


def test_sim_schema_determinism_and_replay():
    th = theta_of(Flux())
    a, b = run_session(2, th, seed=3), run_session(2, th, seed=3)
    assert a == b
    f0 = a[0]
    assert set(f0) == {"trial", "t", "cue", "r", "v", "X", "m", "theta", "event", "meta"} and f0["event"] == "start"
    assert set(f0["theta"]) == {"inertia", "damping", "restoring_pull", "wave_speed", "push_gain"}
    tr0 = [f for f in a if f["trial"] == 0]
    assert tr0[-1]["event"] in ("acquired", "timeout") and any(f["event"] == "cue_on" for f in tr0)
    # the reduced state replayed from the log matches the force that moved the sphere: one-frame velocity update
    rp = replay_flux(tr0)
    F = rp[40][0]
    dv = (np.array(tr0[41]["v"]) - np.array(tr0[40]["v"])) / (1 / 30)
    assert np.linalg.norm(dv - (F - 1.5 * np.array(tr0[40]["v"]))) < 0.5 * max(1.0, np.linalg.norm(dv))


def test_substrate_theta_changes_outcome_for_same_user():
    cue = np.array([0.6, 0.3, -0.2])
    fast = run_trial(0, cue, {**theta_of(Flux()), "damping": 1.0}, seed=1)
    weak = run_trial(0, cue, {**theta_of(Flux()), "push_gain": 1.0}, seed=1)
    assert fast[-1]["event"] == "acquired" and weak[-1]["t"] > fast[-1]["t"]


def test_hook_and_scenarios():
    from kineticcomputing.interface.trial_sim import run_trial

    calls = []
    run_trial(0, (0.8, 0.0, 0.0), {}, seed=0, hook=lambda fx, sp, loop, valid: calls.append(valid))
    assert calls and any(calls)
    calls.clear()
    run_trial(0, (0.8, 0.0, 0.0), {}, seed=0, scenario={"dropout": (0.5, 1.0)},
              hook=lambda fx, sp, loop, valid: calls.append(valid))
    assert not all(calls) and any(calls)
