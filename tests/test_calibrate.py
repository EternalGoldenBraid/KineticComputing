import math

import numpy as np
import pytest

from kineticcomputing.interface import calibrate as cal
from kineticcomputing.interface.controlmode import Flux
from kineticcomputing.interface.slotstate import SlotState

DT = 1 / 30


def _still(sx=0.004, T=150, S=1, N=12, seed=0, m=None, rest=None):
    """Still nodes with white position noise sx: velocity noise per axis is sqrt(2) sx / dt."""
    rng = np.random.default_rng(seed)
    rest = rng.uniform(-1, 1, (S, N, 3)) if rest is None else rest
    return [(k * DT, rest + rng.normal(0, sx, rest.shape), np.ones((S, N)) if m is None else m) for k in range(T)]


def test_recovers_known_velocity_noise_and_quiets_the_field():
    sx = 0.004
    frames = _still(sx)
    sig = cal.node_sigma(frames)
    assert np.nanmedian(sig) == pytest.approx(math.sqrt(2) * sx / DT, rel=0.1)
    f = cal.fit(frames, Flux())
    assert f.energy_before > 0 and f.energy_after < 0.7 * f.energy_before
    assert 0.005 <= f.rest_deadband <= 0.5 * Flux().v_full and cal.FC_RANGE[0] <= f.rest_filter_hz <= cal.FC_RANGE[1]


def test_refinement_never_makes_the_replayed_field_louder_than_the_closed_form():
    frames = _still(0.004)
    closed, refined = cal.fit(frames, Flux(), refine_=False), cal.fit(frames, Flux())
    assert refined.energy_after <= closed.energy_after + 1e-15 and refined.energy_after < refined.energy_before


def test_noisier_data_gives_larger_closed_form_deadband():
    lo, hi = cal.fit(_still(0.002), Flux(), refine_=False), cal.fit(_still(0.008), Flux(), refine_=False)
    assert hi.rest_filter_hz <= lo.rest_filter_hz and hi.rest_deadband >= lo.rest_deadband


def test_unselected_nodes_and_extra_slots_do_not_change_the_fit():
    rest = np.random.default_rng(1).uniform(-1, 1, (2, 12, 3))
    m = np.ones((2, 12))
    m[0, 6:] = 0.0  # selection masks half of slot 0
    m[1] = 0.0  # slot 1 is empty
    frames = _still(0.004, S=2, m=m, rest=rest)
    for _, X, _m in frames:  # junk where the mask says nothing is tracked: it must be ignored
        X[0, 6:] += 50 * np.random.default_rng(3).normal(size=(6, 3))
        X[1] += 9.0
    sig = cal.node_sigma(frames).reshape(2, 12)
    assert np.isnan(sig[0, 6:]).all() and np.isnan(sig[1]).all() and np.isfinite(sig[0, :6]).all()
    assert np.nanmedian(sig) == pytest.approx(math.sqrt(2) * 0.004 / DT, rel=0.15)


def test_fit_refuses_too_little_tracking():
    with pytest.raises(ValueError):
        cal.fit(_still(T=5), Flux())
    with pytest.raises(ValueError):
        cal.fit(_still(m=np.zeros((1, 12))), Flux())


def test_calibration_runs_countdown_records_in_memory_and_applies():
    st, fx, c = SlotState(1, 12), Flux(), cal.Calibration(countdown=1.0, seconds=3.0)
    rng, rest, t, done = np.random.default_rng(2), np.random.default_rng(1).uniform(-1, 1, (1, 12, 3)), 0.0, None
    c.start(0.0)
    phases = set()
    while t < 5.0 and done is None:
        st.set(t, rest + rng.normal(0, 0.004, rest.shape), np.ones((1, 12)))
        done = c.feed(t, st, fx)
        phases.add(c.phase)
        if t < 1.0:
            assert not c.frames  # nothing recorded during the countdown
        t += DT
    assert {"countdown", "record", "done"} <= phases and c.frames == [] and done is c.result
    assert fx.rest_deadband == done.rest_deadband and fx.node_filter.min_cutoff == done.rest_filter_hz


def test_calibration_reports_failure_when_nobody_is_tracked():
    st, fx, c = SlotState(1, 12), Flux(), cal.Calibration(countdown=0.0, seconds=1.0)
    c.start(0.0)
    for k in range(60):
        st.set(k * DT, np.zeros((1, 12, 3)), np.zeros((1, 12)))
        c.feed(k * DT, st, fx)
    assert c.phase == "failed" and c.error


def test_saved_calibration_roundtrips_and_bad_values_are_ignored():
    from kineticcomputing.interface import launcher

    f = Flux()
    f.rest_deadband, f.node_filter.min_cutoff, f.node_filter.beta = 0.07, 1.3, 0.05
    saved = launcher.collect(None, f)
    g = Flux()
    launcher.apply_saved(saved, None, g)
    assert (g.rest_deadband, g.vel_filter.min_cutoff, g.node_filter.beta) == (0.07, 1.3, 0.05)
    h = Flux()
    launcher.apply_saved({"rest_deadband": 99, "rest_filter_hz": "x", "filter_opening": -1}, None, h)
    assert h.rest_deadband == 0.03 and h.vel_filter.min_cutoff == 2.0
