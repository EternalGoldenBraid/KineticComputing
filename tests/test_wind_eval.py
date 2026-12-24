import numpy as np

from kineticcomputing.interface.trace_gen import generate, load_obs, save
from kineticcomputing.interface.wind_eval import DriveAR, make_predictor, run_causal

T = 8.0


def test_traces_deterministic_and_label_free(tmp_path):
    a, la = generate("two", 3, T)
    b, lb = generate("two", 3, T)
    assert la["obs_sha256"] == lb["obs_sha256"] and la["generator_version"]
    assert la["events"]
    save(a, la, tmp_path / "x")
    assert set(load_obs(tmp_path / "x")) == {"t", "F", "P", "r", "v"}  # no cue, pose identity or labels
    c, _ = generate("two", 4, T)
    assert not np.array_equal(a["F"], c["F"])


def test_forecast_uses_no_future_observation():
    obs, lab = generate("mixed", 1, T)
    fl, i = lab["flux"], 100
    cut = {k: v[: i + 1 + 30].copy() for k, v in obs.items()}
    other = {k: v.copy() for k, v in cut.items()}
    rng = np.random.default_rng(0)
    for k in ("F", "P", "r", "v"):
        other[k][i + 1 :] = rng.normal(size=other[k][i + 1 :].shape)  # rewrite the future
    logs = []
    for o in (cut, other):
        log = run_causal(o, DriveAR(**fl), fl, t_from=i)
        logs.append(log)
    assert np.array_equal(logs[0].path[0], logs[1].path[0])
    assert np.array_equal(logs[0].wind[0], logs[1].wind[0])


def test_freeze_and_reset():
    obs, lab = generate("mixed", 2, T)
    fl = lab["flux"]
    p = make_predictor("stub", fl)
    run_causal(obs, p, fl, t_from=10**6)
    a = p.a
    assert a != p.a0 and p.updates > 0
    p.freeze()
    run_causal(obs, p, fl, t_from=10**6)
    assert p.a == a
    p.reset()
    assert p.a == p.a0 and p.updates == 0
