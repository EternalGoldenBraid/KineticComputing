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
