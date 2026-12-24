import numpy as np
import pytest

from kineticcomputing.interface.controlmode import Flux
from kineticcomputing.interface.gust import NodeVelocity, gust, gust_force, set_flux_drive, shape
from kineticcomputing.interface.hexcell import HexLattice
from kineticcomputing.interface.physics import Sphere
from kineticcomputing.interface.wind_tpc import slice_state

POS = np.array([[0.4, 0.1], [-0.2, 0.5], [0.0, -0.3], [0.7, 0.7]])
VEL = np.array([[0.5, 0.0], [0.4, 0.2], [0.6, -0.1], [0.45, 0.05]])


def test_shape_matches_flux():
    f = Flux()
    for v in ([0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.1, 0.1, 0.0], [1.0, -2.0, 0.0]):
        assert np.allclose(shape(np.array(v)), f.shape(np.array(v)))


def test_infinite_reach_is_the_mean_wind_drive():
    f = Flux()
    expect = f.shape(np.append(VEL.mean(0), 0.0))[:2]
    for r in ([0.0, 0.0], [0.9, -0.9]):
        assert np.allclose(gust(r, POS, VEL, 1e9), expect)
        assert np.allclose(gust(r, POS, VEL, np.inf), expect)


def test_infinite_reach_through_flux_equals_uniform_substrate():
    u = Flux(substrate="uniform")
    u.v_mean = np.append(VEL.mean(0), 0.0)
    s = Flux()
    set_flux_drive(s, POS, VEL, 1e9)
    for _ in range(120):
        u.step(1 / 60)
        s.step(1 / 60)
    assert np.abs(u.p[:2]).max() > 0.3
    assert np.allclose(s.grid[..., :2], u.p[:2], atol=1e-9)
    assert np.allclose(s.sample(np.array([0.3, -0.4, 0.2])), u.force(0), atol=1e-9)


def test_local_reach_acts_near_the_node_only():
    pos, vel = np.array([[0.5, 0.0]]), np.array([[0.6, 0.0]])
    near = gust([0.5, 0.0], pos, vel, 0.2)
    far = gust([-0.5, 0.0], pos, vel, 0.2)
    assert near[0] > 0.9 and np.linalg.norm(far) == 0.0
    assert np.allclose(gust_force([0.5, 0.0, 0.3], pos, vel, 0.2, gain=2.0), [2 * near[0], 0.0, 0.0])


def test_pointer_weights_and_ok():
    w = np.array([1.0, 0, 0, 0])
    assert np.allclose(gust(POS[0], POS, VEL, 0.1, weights=w), shape(VEL[0]), atol=1e-6)
    ok = np.array([False, True, True, True])
    assert np.allclose(gust(POS[0], POS, VEL, np.inf, ok=ok), shape(VEL[1:].mean(0)))
    f = Flux()
    set_flux_drive(f, POS, VEL, 0.3, ok=np.zeros(4, bool))
    assert not f.drive.any()


def test_flux_field_is_local_and_planar():
    f = Flux()
    set_flux_drive(f, POS[:1], VEL[:1], 0.15)
    assert np.all(f.drive[..., 2] == 0) and np.allclose(f.drive[:, :, 0], f.drive[:, :, -1])
    for _ in range(60):
        f.step(1 / 60)
    s = slice_state(f)
    assert s.shape == (2, 12, 12, 2)
    assert np.linalg.norm(f.sample(np.array([0.4, 0.1, 0.0]))) > 5 * np.linalg.norm(f.sample(np.array([-0.8, -0.8, 0.0])))


def test_gust_with_depth_zero_wells_changes_nothing():
    L = HexLattice(depth=0.0)
    a, b = Sphere(), Sphere()
    for _ in range(100):
        g = gust_force(a.r, POS, VEL, 0.4, gain=3.0)
        a.step(g)
        b.step(g + L.force(b.r))
    assert np.array_equal(a.r, b.r)


def test_node_velocity():
    nv = NodeVelocity()
    assert not nv(POS, np.ones(4, bool), 0.0).any()
    v = nv(POS + [0.1, 0.0], np.array([True, True, True, False]), 0.1)
    assert np.allclose(v[:3], [1.0, 0.0]) and np.allclose(v[3], 0)
