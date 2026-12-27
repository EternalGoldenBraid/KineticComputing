"""Unit tests for kineticcomputing.sonify.kinematics."""

from __future__ import annotations

import numpy as np
import pytest

from kineticcomputing.interface.graph import MP_POSE33
from kineticcomputing.sonify.kinematics import (
    ALL_NODE_INDICES,
    MAJOR_JOINT_INDICES,
    UPPER_JOINT_INDICES,
    VOICE_PRESETS,
    KinematicTracker,
    PitchConfig,
    map_kinematics_to_voices,
    quantize_frequency,
)


def test_voice_presets_derived_from_mp_pose33() -> None:
    assert len(MAJOR_JOINT_INDICES) == 13
    assert len(UPPER_JOINT_INDICES) == 7
    assert ALL_NODE_INDICES == tuple(range(MP_POSE33.n))
    assert VOICE_PRESETS == {
        "major13": MAJOR_JOINT_INDICES,
        "upper7": UPPER_JOINT_INDICES,
        "all33": ALL_NODE_INDICES,
    }
    assert set(UPPER_JOINT_INDICES) < set(MAJOR_JOINT_INDICES) < set(ALL_NODE_INDICES)


def test_constant_pose_gives_zero_derivatives_and_silence() -> None:
    tracker = KinematicTracker(n_nodes=4)
    pose = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, -2.0, 0.5],
            [-0.3, 0.7, 1.2],
            [0.2, 0.2, 0.2],
        ],
        dtype=np.float64,
    )
    ok = np.ones(4, dtype=bool)
    cfg = PitchConfig()

    for step in range(25):
        state = tracker.update(step * (1.0 / 30.0), pose, ok)
        assert np.all(state.speed == 0.0)
        assert np.all(state.accel == 0.0)
        assert np.all(state.jerk == 0.0)
        _, gains = map_kinematics_to_voices(state, cfg)
        assert np.all(gains == 0.0)


def test_smoothly_accelerating_trajectory_produces_higher_pitch_and_gain() -> None:
    tracker = KinematicTracker(n_nodes=2, min_cutoff=2.0, beta=1.5, d_cutoff=4.0)
    ok = np.array([True, True])
    cfg = PitchConfig(f_min=110.0, f_max=880.0, accel_ref=4.0, still_threshold=0.05)

    dt = 1.0 / 60.0
    state = None
    # Node 0 accelerates gently (cubic jerk=1.0), node 1 accelerates strongly (cubic jerk=6.0).
    for step in range(60):
        t = step * dt
        X = np.array(
            [
                [(1.0 / 6.0) * 1.0 * (t**3), 0.0, 0.0],
                [(1.0 / 6.0) * 6.0 * (t**3), 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        state = tracker.update(t, X, ok)

    assert state is not None
    assert state.accel[0] > 0.0 and state.accel[1] > state.accel[0]
    assert state.jerk[0] > 0.0 and state.jerk[1] > state.jerk[0]

    freqs, gains = map_kinematics_to_voices(state, cfg)
    assert gains[1] > gains[0] > 0.0
    assert cfg.f_min < freqs[0] < freqs[1] <= cfg.f_max


def test_occlusion_and_reappearance_produces_no_derivative_spike() -> None:
    tracker = KinematicTracker(n_nodes=2)
    dt = 1.0 / 30.0

    # Establish smooth motion on both nodes.
    for step in range(10):
        t = step * dt
        X = np.array([[0.1 * t, 0.0, 0.0], [0.0, 0.1 * t, 0.0]])
        tracker.update(t, X, np.array([True, True]))

    # Occlude node 0 (even with NaN coordinates).
    t_occ = 10 * dt
    X_occ = np.array([[np.nan, np.nan, np.nan], [0.0, 0.1 * t_occ, 0.0]])
    s_occ = tracker.update(t_occ, X_occ, np.array([False, True]))
    assert s_occ.speed[0] == 0.0
    assert s_occ.accel[0] == 0.0
    assert s_occ.jerk[0] == 0.0
    assert np.all(np.isfinite(s_occ.x))

    # Reappear node 0 at a far-away position -> must re-seed cleanly with zero derivatives.
    t_re = 11 * dt
    X_re = np.array([[50.0, -30.0, 20.0], [0.0, 0.1 * t_re, 0.0]])
    s_re = tracker.update(t_re, X_re, np.array([True, True]))
    np.testing.assert_allclose(s_re.x[0], [50.0, -30.0, 20.0])
    assert s_re.speed[0] == 0.0
    assert s_re.accel[0] == 0.0
    assert s_re.jerk[0] == 0.0

    # Still at new position on next frame -> remains zero (no delayed spike).
    t_next = 12 * dt
    X_next = np.array([[50.0, -30.0, 20.0], [0.0, 0.1 * t_next, 0.0]])
    s_next = tracker.update(t_next, X_next, np.array([True, True]))
    assert s_next.speed[0] == 0.0
    assert s_next.accel[0] == 0.0
    assert s_next.jerk[0] == 0.0


def test_nonpositive_or_large_dt_treats_as_fresh_seed() -> None:
    tracker = KinematicTracker(n_nodes=1, max_dt=0.25)
    ok = np.array([True])
    tracker.update(1.0, np.array([[0.0, 0.0, 0.0]]), ok)
    tracker.update(1.05, np.array([[1.0, 0.0, 0.0]]), ok)

    # Non-positive dt
    s_same = tracker.update(1.05, np.array([[10.0, 0.0, 0.0]]), ok)
    assert s_same.speed[0] == 0.0 and s_same.accel[0] == 0.0 and s_same.jerk[0] == 0.0

    # Large gap > max_dt
    s_gap = tracker.update(2.0, np.array([[100.0, 0.0, 0.0]]), ok)
    assert s_gap.speed[0] == 0.0 and s_gap.accel[0] == 0.0 and s_gap.jerk[0] == 0.0


def test_quantize_frequency_edo_harmonic_and_continuous() -> None:
    raw = np.linspace(110.0, 880.0, 40)

    # quant_strength = 0.0 -> continuous (unchanged), regardless of mode.
    for mode in ("continuous", "edo", "harmonic"):
        cfg = PitchConfig(f_min=110.0, mode=mode, edo_steps=12, quant_strength=0.0)
        np.testing.assert_allclose(quantize_frequency(raw, cfg), raw)

    # 12-EDO full snap: every quantized pitch is f_min * 2^(n/12).
    cfg12 = PitchConfig(f_min=110.0, mode="edo", edo_steps=12, quant_strength=1.0)
    q12 = quantize_frequency(raw, cfg12)
    steps12 = 12.0 * np.log2(q12 / 110.0)
    np.testing.assert_allclose(steps12, np.round(steps12), atol=1e-12)
    # Adjacent distinct pitches differ by exact powers of 2^(1/12).
    unique12 = np.unique(np.round(q12, 9))
    ratios = unique12[1:] / unique12[:-1]
    semitones = np.log2(ratios) * 12.0
    np.testing.assert_allclose(semitones, np.round(semitones), atol=1e-9)

    # Alternative EDO (K=7 and K=19).
    for k in (7, 19):
        cfg_k = PitchConfig(f_min=110.0, mode="edo", edo_steps=k, quant_strength=1.0)
        qk = quantize_frequency(raw, cfg_k)
        steps_k = k * np.log2(qk / 110.0)
        np.testing.assert_allclose(steps_k, np.round(steps_k), atol=1e-12)

    # Soft blend in log-frequency space (strength=0.5 -> geometric mean of raw and snapped).
    cfg_half = PitchConfig(f_min=110.0, mode="edo", edo_steps=12, quant_strength=0.5)
    q_half = quantize_frequency(raw, cfg_half)
    np.testing.assert_allclose(q_half, np.sqrt(raw * q12), rtol=1e-12)

    # Harmonic mode full snap: integer multiples k * f_min with k >= 1.
    cfg_harm = PitchConfig(f_min=110.0, mode="harmonic", quant_strength=1.0)
    qh = quantize_frequency(np.array([50.0, 110.0, 215.0, 340.0, 560.0]), cfg_harm)
    np.testing.assert_allclose(qh, np.array([110.0, 110.0, 220.0, 330.0, 550.0]), rtol=1e-12)

    # Unknown mode raises ValueError.
    with pytest.raises(ValueError, match="Unknown pitch mode"):
        quantize_frequency(raw, PitchConfig(mode="bogus", quant_strength=1.0))


def test_active_nodes_masking_zeroes_inactive_voices() -> None:
    tracker = KinematicTracker(n_nodes=5)
    ok = np.ones(5, dtype=bool)
    dt = 1.0 / 60.0
    state = None
    for step in range(30):
        t = step * dt
        X = np.tile(np.array([[2.0 * (t**2), 0.0, 0.0]]), (5, 1))
        state = tracker.update(t, X, ok)

    assert state is not None
    cfg = PitchConfig(still_threshold=0.05)
    _, gains_all = map_kinematics_to_voices(state, cfg, active_nodes=None)
    assert np.all(gains_all > 0.0)

    active = (1, 3)
    _, gains_masked = map_kinematics_to_voices(state, cfg, active_nodes=active)
    assert gains_masked[1] > 0.0 and gains_masked[3] > 0.0
    assert gains_masked[0] == 0.0 and gains_masked[2] == 0.0 and gains_masked[4] == 0.0
    np.testing.assert_allclose(gains_masked[[1, 3]], gains_all[[1, 3]])


def test_stateful_prediction_between_captures_and_brief_dropout() -> None:
    """Observations at 10 Hz queried at 60 Hz should coast smoothly between captures and decay if captures stop."""
    tracker = KinematicTracker(n_nodes=2, coast_max_s=0.35, coast_decay_hz=4.0)
    ok_all = np.array([True, True])

    # Feed 10 Hz observations of smooth motion along +x
    for k in range(10):
        t = k * 0.1
        X = np.array([[0.5 * t * t, 0.0, 0.0], [0.0, 0.0, 0.0]])
        s_obs = tracker.update(t, X, ok_all)

    # Between captures (at 60 Hz sub-steps): position advances smoothly and stays ok=True
    xs = [s_obs.x[0, 0]]
    accels = [s_obs.accel[0]]
    for sub in range(1, 6):
        s_pred = tracker.predict(0.9 + sub / 60.0)
        assert s_pred.ok[0]
        xs.append(s_pred.x[0, 0])
        accels.append(s_pred.accel[0])
    assert all(xs[i + 1] > xs[i] for i in range(len(xs) - 1))
    assert all(accels[i + 1] < accels[i] for i in range(len(accels) - 1))

    # Past coast_max_s with no captures: node drops out cleanly to ok=False, zero derivatives
    s_stale = tracker.predict(0.9 + 0.5)
    assert not s_stale.ok[0]
    assert s_stale.accel[0] == 0.0


def test_sub_audible_spectral_range_allows_below_20hz() -> None:
    tracker = KinematicTracker(n_nodes=1)
    ok = np.array([True])
    for step in range(25):
        t = step / 60.0
        state = tracker.update(t, np.array([[0.15 * t * t, 0.0, 0.0]]), ok)
    cfg = PitchConfig(f_min=5.0, f_max=2000.0, accel_ref=4.0, still_threshold=0.05, height_anchor=0.0)
    freqs, gains = map_kinematics_to_voices(state, cfg)
    assert gains[0] > 0.0
    assert 5.0 <= freqs[0] < 20.0


def test_height_anchor_stratifies_nodes_vertically() -> None:
    """Higher 3D nodes (hands) should have strictly higher frequency windows than lower nodes (hips/ankles)."""
    from kineticcomputing.sonify.kinematics import node_frequency_bounds

    X = np.array(
        [
            [0.0, -0.9, 0.0],  # ankle (low)
            [0.0,  0.0, 0.0],  # hip (mid)
            [0.0, +0.9, 0.0],  # raised wrist (high)
        ],
        dtype=np.float64,
    )
    cfg_anchored = PitchConfig(f_min=110.0, f_max=880.0, height_anchor=0.85, node_span_oct=0.75)
    f_lo, f_hi = node_frequency_bounds(X, cfg_anchored)
    assert f_lo[0] < f_lo[1] < f_lo[2]
    assert f_hi[0] < f_hi[1] < f_hi[2]
    assert f_lo[0] >= 110.0 - 1e-6 and f_hi[2] <= 880.0 + 1e-6

    # height_anchor = 0 restores shared [f_min, f_max] for all nodes
    cfg_shared = PitchConfig(f_min=110.0, f_max=880.0, height_anchor=0.0)
    f_lo0, f_hi0 = node_frequency_bounds(X, cfg_shared)
    assert np.allclose(f_lo0, 110.0) and np.allclose(f_hi0, 880.0)


def test_height_anchor_is_orientation_equivariant_on_hand_flip() -> None:
    """Inverting a hand 180 deg flips which nodes sit lowest/highest in frequency center."""
    from kineticcomputing.sonify.kinematics import node_frequency_bounds

    cfg = PitchConfig(f_min=110.0, f_max=880.0, height_anchor=0.85, node_span_oct=0.75)
    # Upright hand: wrist low (-0.5), fingertip high (+0.5)
    X_up = np.array([[0.0, -0.5, 0.0], [0.0, +0.5, 0.0]], dtype=np.float64)
    # Inverted hand (180 deg rotation): wrist high (+0.5), fingertip low (-0.5)
    X_inv = -X_up
    lo_up, hi_up = node_frequency_bounds(X_up, cfg)
    lo_inv, hi_inv = node_frequency_bounds(X_inv, cfg)
    assert lo_up[0] < lo_up[1]
    assert lo_inv[1] < lo_inv[0]
    np.testing.assert_allclose(lo_inv, lo_up[::-1])
    np.testing.assert_allclose(hi_inv, hi_up[::-1])


def test_slot_matcher_preserves_person_identity_across_detection_reordering() -> None:
    """Swapping raw detector list order between frames must not swap person slots."""
    from kineticcomputing.sonify.kinematics import SlotMatcher

    matcher = SlotMatcher(max_people=2, n_per_person=3)
    p_left = (np.array([[-0.5, 0.0, 0.0], [-0.5, 0.2, 0.0], [-0.5, -0.2, 0.0]]), np.ones(3, bool))
    p_right = (np.array([[+0.5, 0.0, 0.0], [+0.5, 0.2, 0.0], [+0.5, -0.2, 0.0]]), np.ones(3, bool))

    X1, ok1 = matcher.pack([p_left, p_right])
    # Next frame: detector returns [p_right_moved, p_left_moved] in reversed order
    p_left2 = (p_left[0] + np.array([0.05, 0.0, 0.0]), np.ones(3, bool))
    p_right2 = (p_right[0] + np.array([-0.05, 0.0, 0.0]), np.ones(3, bool))
    X2, ok2 = matcher.pack([p_right2, p_left2])

    assert np.all(ok1) and np.all(ok2)
    # Slot 0 stays left person (< 0), Slot 1 stays right person (> 0)
    assert X1[0, 0] < 0 and X2[0, 0] < 0
    assert X1[3, 0] > 0 and X2[3, 0] > 0


def test_quantize_frequencies_modes() -> None:
    from kineticcomputing.sonify.kinematics import quantize_frequencies

    raw = np.array([115.0, 212.0, 340.0, 560.0], dtype=np.float64)
    np.testing.assert_allclose(quantize_frequencies(raw, "continuous", root_hz=110.0), raw)

    harm = quantize_frequencies(raw, "harmonic", root_hz=110.0)
    np.testing.assert_allclose(harm, [110.0, 220.0, 330.0, 550.0])

    penta = quantize_frequencies(raw, "pentatonic", root_hz=110.0)
    semi = np.round(12.0 * np.log2(penta / 110.0)) % 12
    assert set(semi.tolist()).issubset({0.0, 2.0, 4.0, 7.0, 9.0})


def test_gravity_direction_biases_ascent_higher_and_descent_lower() -> None:
    """Identical-magnitude acceleration opposing gravity (+y) should yield higher freq & gain than descent (-y)."""
    from kineticcomputing.sonify.kinematics import KinematicState

    a_mag = 3.0
    a = np.array(
        [
            [0.0, +a_mag, 0.0],  # ascending / opposing gravity (-g_hat)
            [a_mag, 0.0, 0.0],   # horizontal (orthogonal to gravity)
            [0.0, -a_mag, 0.0],  # descending / along gravity (+g_hat)
        ],
        dtype=np.float64,
    )
    zeros = np.zeros_like(a)
    state = KinematicState(
        t=1.0,
        x=zeros,
        v=zeros,
        a=a,
        j=zeros,
        speed=np.zeros(3),
        accel=np.linalg.norm(a, axis=-1),
        jerk=np.zeros(3),
        ok=np.ones(3, dtype=bool),
    )

    cfg_g = PitchConfig(f_min=110.0, f_max=880.0, gravity_bias=0.6)
    freqs_g, gains_g = map_kinematics_to_voices(state, cfg_g)
    assert freqs_g[0] > freqs_g[1] > freqs_g[2]
    assert gains_g[0] > gains_g[1] > gains_g[2] > 0.0

    # Zero gravity_bias restores exact isotropic Phase 1 behavior
    cfg_iso = PitchConfig(f_min=110.0, f_max=880.0, gravity_bias=0.0)
    freqs_iso, gains_iso = map_kinematics_to_voices(state, cfg_iso)
    np.testing.assert_allclose(freqs_iso, freqs_iso[1])
    np.testing.assert_allclose(gains_iso, gains_iso[1])
    # Horizontal motion is invariant between gravity_bias=0.6 and gravity_bias=0.0
    np.testing.assert_allclose(freqs_g[1], freqs_iso[1])
    np.testing.assert_allclose(gains_g[1], gains_iso[1])


