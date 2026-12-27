"""Unit tests for gravity-aware graph diffusion (kineticcomputing.sonify.diffusion)."""

from __future__ import annotations

import numpy as np

from kineticcomputing.interface.graph import MP_POSE33
from kineticcomputing.sonify.diffusion import GraphDiffuser, kinematic_injection, map_energy_to_voices
from kineticcomputing.sonify.kinematics import KinematicState, PitchConfig


def test_laplacian_conserves_energy_when_decay_zero() -> None:
    """With decay=0 and u=0, directed gravity diffusion conserves total energy exactly."""
    # Simple 3-node vertical chain: top (y=1) -> mid (y=0) -> bot (y=-1)
    edges = ((0, 1), (1, 2))
    X = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    ok = np.ones(3, dtype=bool)
    diff = GraphDiffuser(3, edges, diffusivity=2.0, gravity_beta=1.8, decay=0.0)
    diff.energy = np.array([1.0, 0.0, 0.0])

    for _ in range(30):
        e = diff.step(1.0 / 30.0, X, ok, np.zeros(3))
        assert np.all(e >= 0.0)
        np.testing.assert_allclose(e.sum(), 1.0, atol=1e-9)

    # With positive gravity_beta, energy flows preferentially downward to the lowest node
    assert diff.energy[2] > diff.energy[1] > diff.energy[0]


def test_pause_freezes_energy_and_resume_continues_flow() -> None:
    edges = ((0, 1), (1, 2))
    X = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    ok = np.ones(3, dtype=bool)
    diff = GraphDiffuser(3, edges, diffusivity=1.5, gravity_beta=1.5, decay=0.4)
    diff.energy = np.array([1.0, 0.0, 0.0])

    e1 = diff.step(0.05, X, ok, np.zeros(3))
    assert e1[1] > 0.0

    diff.paused = True
    e_paused = diff.step(0.5, X, ok, np.array([5.0, 0.0, 0.0]))
    np.testing.assert_allclose(e_paused, e1)

    diff.paused = False
    e_resumed = diff.step(0.1, X, ok, np.zeros(3))
    assert not np.allclose(e_resumed, e1)
    assert e_resumed[2] > e1[2]


def test_stillness_after_arm_lift_flows_energy_down_skeleton_and_voices_lower_nodes() -> None:
    """Lifting hands injects energy at wrists; holding still lets diffusion cascade down to shoulders/hips."""
    from kineticcomputing.sonify.app import SyntheticPoseSource

    diff = GraphDiffuser(MP_POSE33.n, MP_POSE33.edges, diffusivity=0.35, gravity_beta=1.5, decay=0.45)
    X, ok = SyntheticPoseSource().sample(3.5)  # arms held still overhead

    # Inject upward lift at wrists only
    u = np.zeros(MP_POSE33.n)
    u[15] = u[16] = 2.0
    for _ in range(10):
        diff.step(1.0 / 30.0, X, ok, u)
    e_after_lift = diff.energy.copy()
    assert e_after_lift[15] > e_after_lift[11] > e_after_lift[23]

    # Now hold completely still (u = 0): wrists drain & lower nodes receive energy and voice
    cfg = PitchConfig()
    for _ in range(20):
        e = diff.step(1.0 / 30.0, X, ok, np.zeros(MP_POSE33.n))

    freqs_lift, _ = map_energy_to_voices(e_after_lift, ok, cfg)
    freqs_still, gains_still = map_energy_to_voices(e, ok, cfg)
    assert freqs_still[15] < freqs_lift[15]  # wrist pitch glides down as energy drains
    assert gains_still[11] > 0.0 and gains_still[23] > 0.0  # shoulders & hips voice in stillness


def test_kinematic_injection_favors_opposing_gravity() -> None:
    a = np.array([[0.0, 3.0, 0.0], [0.0, -3.0, 0.0], [0.0, 0.0, 0.0]])
    z = np.zeros_like(a)
    state = KinematicState(
        t=1.0, x=z, v=z, a=a, j=z,
        speed=np.zeros(3), accel=np.linalg.norm(a, axis=-1), jerk=np.zeros(3),
        ok=np.ones(3, dtype=bool),
    )
    u = kinematic_injection(state, PitchConfig(gravity_bias=0.6))
    assert u[0] > u[1] > 0.0
    assert u[2] == 0.0
