"""Cue trial loop and its JSONL log (WP7.4): state machine, shared schema, no image data, end to end without a camera."""

import json

import numpy as np
import pytest

from kineticcomputing.interface import trials as TR
from kineticcomputing.interface.trials import TrialLoop


def run(loop, r_of_t, t_end, tracked=lambda t: True, dt=1 / 30):
    events, t = [], 0.0
    while t < t_end:
        ev = loop.step(t, r_of_t(t, loop), tracked(t))
        if ev:
            events.append((round(t, 2), ev))
        t += dt
    return events


def test_acquired_after_hold_then_rest():
    loop = TrialLoop(n=1, rest=0.5, hold=0.3, timeout=5)
    loop.start(0.0)
    ev = run(loop, lambda t, lp: lp.cue, 4.0)  # the sphere sits on the cue
    names = [e for _, e in ev]
    assert names == ["rest", "start", "cue_on", "acquired", "rest"]
    assert loop.results[0]["outcome"] == "acquired" and loop.done
    assert 0.3 <= loop.results[0]["time"] < 0.5


def test_timeout_and_lost():
    loop = TrialLoop(n=2, rest=0.2, timeout=1.0, grace=0.3)
    loop.start(0.0)
    run(loop, lambda t, lp: np.zeros(3) + 5, 4.0, tracked=lambda t: not (0.5 < t < 0.95))
    assert [r["outcome"] for r in loop.results] == ["lost", "timeout"]


def test_skip_and_restart():
    loop = TrialLoop(n=0, rest=0.2, timeout=9)
    loop.start(0.0)
    run(loop, lambda t, lp: np.full(3, 5.0), 1.0)
    assert loop.cue_visible
    loop.skip(1.0)
    assert loop.results[-1]["outcome"] == "skipped" and not loop.cue_visible
    loop.stop()
    assert not loop.used


def test_log_schema_roundtrip_and_no_image_data(tmp_path):
    loop = TrialLoop(n=2, rest=0.2, hold=0.1, timeout=1)
    loop.start(0.0)
    path = tmp_path / "t.jsonl"
    log = TR.TrialLog(path)
    X, m = np.zeros((33, 3)), np.ones(33)
    theta = dict(rho=0.5, gamma_s=1.0, k_s=0.6, c=0.4, kappa=8.0, sigma=0.3)
    t = 0.0
    while loop.enabled and t < 20:
        ev = loop.step(t, loop.cue, True)
        log.write(TR.frame_record(loop, t, loop.cue, np.zeros(3), X, m, theta, ev, {"dynamics": "second", "select": "all", "slots": 1}))
        t += 1 / 30
    log.close()
    recs = list(TR.frames(path))
    assert recs and all(tuple(r) == TR.KEYS for r in recs)
    assert all(np.asarray(r["X"]).shape == (33, 3) and len(r["m"]) == 33 and len(r["cue"]) == 3 for r in recs)
    # numbers and node arrays only: nothing image-sized
    assert max(len(json.dumps(r)) for r in recs) < 3000
    got = list(TR.load(path))
    assert [g["trial"] for g in got] == [0, 1, 2] and [g["outcome"] for g in got[1:]] == ["acquired", "acquired"]


def test_cue_trial_run_without_camera(tmp_path, monkeypatch):
    from kineticcomputing.interface.app import main

    monkeypatch.chdir(tmp_path)
    main(["--headless", "--preset", "avatar", "--trials", "1", "--seconds", "12", "--shots", "--out", str(tmp_path / "o"), "--trial-name", "ut"])
    (f,) = (tmp_path / "data/trials").glob("*-ut.jsonl")
    recs = list(TR.frames(f))
    assert {r["event"] for r in recs} >= {"start", "cue_on"} and recs[0]["meta"]["dynamics"] == "second"
    assert len(recs[10]["X"]) == 33


def test_local_gust_run_logs_reach_and_pointer(tmp_path, monkeypatch):
    from kineticcomputing.interface.app import main

    monkeypatch.chdir(tmp_path)
    main(["--headless", "--preset", "avatar", "--trials", "1", "--seconds", "8", "--reach", "0.4", "--shots", "--out", str(tmp_path / "o"), "--trial-name", "g"])
    (f,) = (tmp_path / "data/trials").glob("*-g.jsonl")
    recs = list(TR.frames(f))
    assert all(r["reach"] == 0.4 for r in recs) and all(len(r["pointer"]["p"]) == 2 and len(r["pointer"]["u"]) == 2 for r in recs[5:])


def test_panel_rows_drive_the_loop():
    from kineticcomputing.interface.controls import build_params

    loop, seen = TrialLoop(), {}
    P = {p.name: p for p in build_params(None, {"overlay": False, "graph": False}, lambda: None, lambda k, v: seen.update({k: v}), None, loop)}
    P["trials"].adjust(1)
    P["cue_radius"].parse("0.3")
    P["hold_time"].parse("1")
    assert seen == {"trials": True} and loop.radius == 0.3 and loop.hold == 1.0


def test_theta_store_versions_and_roundtrip(tmp_path):
    from kineticcomputing.interface import launcher, thetastore
    from kineticcomputing.interface.controlmode import Flux

    fx = Flux()
    fx.rho = 1.5
    p1 = thetastore.save("mine", launcher.collect(None, fx), tmp_path)
    fx.rho = 0.2
    p2 = thetastore.save("mine", launcher.collect(None, fx), tmp_path)
    assert (p1.name, p2.name) == ("mine.v1.json", "mine.v2.json") and thetastore.names(tmp_path) == ["mine"]
    other = Flux()
    launcher.apply_saved(thetastore.load("mine@1", tmp_path), None, other)
    assert other.rho == 1.5
    launcher.apply_saved(thetastore.load("mine", tmp_path), None, other)
    assert other.rho == 0.2


def _wind_run(use_predictor: bool, steps: int = 400, kind: str = "tpc"):
    from types import SimpleNamespace

    from kineticcomputing.interface import rollview, windpred
    from kineticcomputing.interface.controlmode import Flux
    from kineticcomputing.interface.physics import Sphere

    fx, sp = Flux(), Sphere()
    pr = windpred.make_predictor(kind, fx)
    traj, fore = [], []
    for k in range(steps):
        t = k * sp.dt
        X = np.zeros((1, 6, 3))
        X[..., 0] = 0.3 * np.sin(2 * np.pi * t / 1.5)
        fx.tick(SimpleNamespace(n_seen=k, X=X, m=np.ones((1, 6)), t=t, mirror=False, full=1.0, take_started=lambda: ()), sp.dt)
        sp.step(fx.force(sp.r))
        if use_predictor and k % 4 == 0:
            pr.observe_flux(sp.t, fx, sp)
            fore.append(pr.paths(fx, sp))
        traj.append(sp.r.copy())
    return np.array(traj), fore, pr


@pytest.mark.parametrize("kind", ["tpc", "stub"])
def test_predictor_cannot_change_the_passive_trajectory(kind):
    a, _, _ = _wind_run(False, kind=kind)
    b, fore, _ = _wind_run(True, kind=kind)
    assert fore and np.array_equal(a, b)


def test_tpc_paths_have_a_one_second_horizon_and_freeze_stops_learning():
    _, fore, pr = _wind_run(True, 200)
    (cm, _), (pm, _) = fore[-1]
    assert cm.shape == pm.shape and abs(len(pm) * 1 / 30 - 1.0) < 0.1
    n = pr.m.updates
    pr.set_mode("frozen")
    assert pr.mode == "frozen" and pr.status()["version"].startswith("wind_tpc") and n > 0
    pr.reset()
    assert pr.m.n_obs == 0 and pr.paths(None, None) == (None, None)


def test_predictor_reads_no_cue_and_no_future_and_obeys_freeze_and_reset():
    import inspect

    from kineticcomputing.interface import windpred
    from kineticcomputing.interface.predict import Theta

    from kineticcomputing.interface.wind_tpc import WindTPC

    for fn in (windpred.SourcePredictor.observe, windpred.SourcePredictor.forecast, WindTPC.observe, WindTPC.forecast, windpred.TPCPredictor.observe_flux):
        assert not {"cue", "cue_cell", "pose", "X", "m"} & set(inspect.signature(fn).parameters)
    th = Theta()
    rng = np.random.default_rng(0)
    Fs, Ps = rng.normal(size=(40, 3)), rng.normal(size=(40, 3))

    def fed(n, mode="learn"):
        p = windpred.SourcePredictor(mode=mode)
        for k in range(n):
            p.observe(k / 30, Fs[k], Ps[k], th)
        return p

    full = fed(40)
    assert not np.array_equal(fed(20).forecast(5, 0.05), full.forecast(5, 0.05))  # later observations change only later forecasts
    frozen = fed(10, "frozen")
    assert frozen.a == frozen.a0 and full.a != full.a0
    full.reset()
    assert full.a == full.a0 and full.u is None and not full.forecast(3, 0.05).any()


def test_prediction_log_line(tmp_path):
    import json

    from kineticcomputing.interface import windpred

    lg = windpred.PredictionLog(tmp_path / "w.jsonl")
    lg.write(1.0, [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], np.zeros((3, 3)), np.zeros((3, 3)), 0.05, {"update": "learn"})
    lg.close()
    rec = json.loads((tmp_path / "w.jsonl").read_text())
    assert {"t", "s", "r", "v", "pred", "model"} <= set(rec) and "cue" not in rec and rec["pred"]["h"] == 3


def test_replay_plays_a_log_back(tmp_path, monkeypatch):
    from kineticcomputing.interface.app import main

    monkeypatch.chdir(tmp_path)
    loop = TrialLoop(n=1, rest=0.2, hold=0.1, timeout=1)
    loop.start(0.0)
    log = TR.TrialLog(tmp_path / "r.jsonl")
    theta = dict(rho=0.5, gamma_s=1.0, k_s=0.6, c=0.4, kappa=8.0, sigma=0.3)
    t = 0.0
    while loop.enabled and t < 10:
        ev = loop.step(t, loop.cue, True)
        log.write(TR.frame_record(loop, t, loop.cue, np.zeros(3), np.zeros((5, 3)), np.ones(5), theta, ev, {"dynamics": "second", "select": "all", "slots": 1}))
        t += 1 / 30
    log.close()
    out = tmp_path / "o"
    main(["--headless", "--replay-trials", str(tmp_path / "r.jsonl"), "--seconds", "30", "--shots", "0.5", "--out", str(out)])
    res = json.loads((out / "trials.json").read_text())["cue_trials"]
    assert [r["outcome"] for r in res] == ["acquired"]
