"""Cue trial loop and its JSONL log (WP7.4): state machine, shared schema, no image data, end to end without a camera."""

import json

import numpy as np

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


def test_rollout_view_held_vs_coast_and_loss():
    from kineticcomputing.interface import rollview
    from kineticcomputing.interface.controlmode import Flux
    from kineticcomputing.interface.physics import Sphere

    fx, sp = Flux(substrate="uniform"), Sphere()
    fx.p, fx.v_mean = np.array([1.0, 0, 0]), np.array([0.3, 0, 0])
    sp.v = np.array([0.5, 0, 0])
    held, cov, loss = rollview.predict_path(fx, sp, "held", cue=np.array([0.5, 0, 0]))
    coast, _, _ = rollview.predict_path(fx, sp, "coast")
    assert held.shape == (30, 12) and cov.shape == (30, 12, 12) and loss is not None
    assert held[-1, 0] > coast[-1, 0] > 0  # holding the drive goes further than letting go
    assert np.all(np.linalg.eigvalsh(cov[-1, :3, :3]) >= -1e-12)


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


def _adapt_setup():
    from types import SimpleNamespace

    from kineticcomputing.interface.controlmode import Flux
    from kineticcomputing.interface.physics import Sphere

    fx, sp = Flux(), Sphere()
    fx.substrate = "uniform"
    fx.v_mean = np.array([0.5, 0.0, 0.0])
    sp.r, sp.v = np.array([-0.3, 0.0, 0.0]), np.array([0.4, 0.0, 0.0])
    loop = SimpleNamespace(used=True, state="cue_on", cue=np.array([0.6, 0.0, 0.0]), index=1)
    return fx, sp, loop


def test_adapt_moves_theta_inside_trust_region_and_reset_restores():
    import pytest

    pytest.importorskip("torch")
    from kineticcomputing.interface.adapt import NAMES, TRUST, Adapter

    fx, sp, loop = _adapt_setup()
    base = {n: getattr(fx, n) for n in ("rho", "gamma_s", "k_s", "kappa")}
    ad = Adapter("pc")
    for _ in range(40):
        ad.update(fx, sp, loop, True)
    now = {n: getattr(fx, n) for n in base}
    assert now != base and ad.steps > 0
    for n in NAMES:
        assert abs(now[n] / base[n] - 1) <= TRUST + 1e-9
    ad.command("reset", fx, sp)
    assert {n: getattr(fx, n) for n in base} == base


def test_adapt_skips_rest_lost_and_moving_away():
    import pytest

    pytest.importorskip("torch")
    from kineticcomputing.interface.adapt import Adapter

    fx, sp, loop = _adapt_setup()
    ad = Adapter("pc")
    before = fx.rho, fx.gamma_s, fx.k_s, fx.kappa
    loop.state = "rest"
    for _ in range(20):
        ad.update(fx, sp, loop, True)
    loop.state = "cue_on"
    for _ in range(20):
        ad.update(fx, sp, loop, False)  # tracking lost
    sp.v = -sp.v
    for _ in range(20):
        ad.update(fx, sp, loop, True)  # moving away
    assert ad.steps == 0 and (fx.rho, fx.gamma_s, fx.k_s, fx.kappa) == before


def _shadow_run(adapted: bool):
    from types import SimpleNamespace

    from kineticcomputing.interface.adapt import Adapter
    from kineticcomputing.interface.controlmode import Flux
    from kineticcomputing.interface.physics import Sphere, UniformField
    from kineticcomputing.interface.shadow import Shadow, field_effect

    fx, sp, sh, ad = Flux(), Sphere(), Shadow(), Adapter("off")
    fx.substrate = "uniform"
    ad.command("baseline", fx, sp)
    sh.enable(fx, sp)
    if adapted:
        fx.rho, fx.kappa = fx.rho * 1.4, fx.kappa * 1.3
    field = UniformField()
    for k in range(240):
        t = k / 60
        X = np.zeros((1, 6, 3))
        X[..., 0] = 0.3 * np.sin(2 * np.pi * t)
        st = SimpleNamespace(n_seen=k, X=X, m=np.ones((1, 6)), t=t, mirror=False, full=1.0)
        for _ in range(2):
            fx.tick(SimpleNamespace(**vars(st), take_started=lambda: ()), sp.dt)
            sh.tick(fx, st, (), sp.dt, field, ad.theta0)
            sp.step(fx.force(sp.r))
    return fx, sp, sh, field_effect(fx, sh.fx)


def test_ghost_matches_real_without_adaptation_and_diverges_with_it():
    _, sp, sh, eff = _shadow_run(False)
    assert eff == 0.0 and np.allclose(sp.r, sh.sphere.r)
    _, sp, sh, eff = _shadow_run(True)
    assert eff > 0.01 and np.linalg.norm(sp.r - sh.sphere.r) > 1e-3


def test_shadow_run_metrics_and_anisotropy_placeholder():
    from kineticcomputing.interface.shadow import Run, anisotropy

    run = Run(0.0, [0, 0, 0], [1, 0, 0], 0.1, 0.2)
    for k, x in enumerate([0.0, 0.5, 0.95, 1.0, 1.0, 1.05, 1.3]):
        run.update(k * 0.1, [x, 0, 0])
    res = run.result()
    assert res["time"] is not None and abs(res["overshoot"] - 0.3) < 1e-9
    fx, _, _, _ = _shadow_run(False)
    assert anisotropy(fx, np.zeros(3)) == 1.0  # the uniform substrate has no spatial gradient
