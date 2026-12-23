"""WP7.13 stage 3: the second-order substrate (inertia, damping, restoring force, wave speed)."""

import numpy as np
import pytest

from kineticcomputing.interface.controlmode import Flux
from kineticcomputing.interface.slotstate import SlotState


def pulses(f, T=1.0, on=0.3, dur=20.0, dt=1 / 30, stop=None):
    out = []
    for i in range(int(dur / dt)):
        t = i * dt
        f.v_mean = np.array([1.0 if (t % T) < on and (stop is None or t < stop) else 0.0, 0.0, 0.0])
        f.step(dt)
        out.append(f.p[0])
    return np.array(out)


def peaks(o, per=30):
    return np.array([o[i:i + per].max() for i in range(0, len(o), per)])


def test_rho_zero_is_exactly_the_first_order_law():
    a, b = Flux(dynamics="first"), Flux(dynamics="second", rho=0.0)
    for f in (a, b):
        f.drive[:] = np.random.default_rng(1).normal(size=f.drive.shape) * 0.1
    for _ in range(50):
        for f in (a, b):
            f.v_mean = np.array([0.2, 0.1, 0.0])
            f.step(1 / 30)
    assert np.allclose(a.grid, b.grid) and np.allclose(a.p, b.p)


def test_repeated_swipes_accumulate_and_saturate_while_first_order_stays_flat():
    two = peaks(pulses(Flux(substrate="uniform", dynamics="second", rho=1.0, k_s=0.2)))
    one = peaks(pulses(Flux(substrate="uniform", dynamics="first")))
    assert two[10] > 4 * two[0] and abs(two[-1] - two[-4]) < 0.1 * two[-1]  # grows, then saturates
    assert two[-1] < 8.0 * 0.3 / 0.2 * 1.05  # kappa * duty / k_s
    assert one[10] < 1.5 * one[1]  # flat


def test_momentum_outlives_the_drive_and_decays_at_gamma_over_rho():
    f = Flux(substrate="uniform", dynamics="second", rho=1.0, gamma_s=2.0, k_s=0.0)
    pulses(f, dur=3.0)
    p0 = np.linalg.norm(f.pmom)
    assert p0 > 0.1
    x0 = f.p[0]
    for _ in range(30):
        f.v_mean = np.zeros(3)
        f.step(1 / 30)
    assert np.linalg.norm(f.pmom) == pytest.approx(p0 * np.exp(-2.0), rel=0.1)
    assert f.p[0] > x0  # still drifting forward with no drive


@pytest.mark.parametrize("fps", [30, 60])
@pytest.mark.parametrize("c", [0.4, 3.0])
def test_energy_stays_bounded(fps, c):
    f = Flux(dynamics="second", c=c)
    f.drive[:] = np.random.default_rng(0).normal(size=f.drive.shape)
    for i in range(fps * 30):
        if i == fps * 5:
            f.drive[:] = 0.0
        f.step(1 / fps)
        assert np.isfinite(f.grid).all()
    kin, pot = f.energy_parts()
    assert np.abs(f.grid).max() < 30 and kin + pot < 5.0  # drive off for 25 s: it has relaxed


def test_works_with_slots_and_a_moving_node_pushes_the_field_and_the_sphere_feels_it():
    st, f = SlotState(2, 4), Flux(dynamics="second")
    t = 0.0
    for i in range(30):
        t += 1 / 30
        X = np.zeros((2, 4, 3))
        X[0, :, 0] = 0.02 * i
        X[1, :, :] = 0.3
        m = np.ones((2, 4))
        f.observe(X, m, t)
        f.step(1 / 30)
    assert np.linalg.norm(f.force(np.array([0.0, 0.0, 0.0]))) > 0 and f.mom.any()
    kin, pot = f.energy_parts()
    assert kin > 0 and pot > 0


def test_substeps_grow_with_stiffness():
    assert Flux(c=0.4).substeps(1 / 30) == 1 and Flux(c=5.0).substeps(1 / 30) > 1
