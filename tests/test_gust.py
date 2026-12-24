import numpy as np
import pytest

from kineticcomputing.interface.controlmode import Flux
from kineticcomputing.interface.gust import PointerTracker, gust, gust_force, pointer, set_flux_drive, shape
from kineticcomputing.interface.hexcell import HexLattice
from kineticcomputing.interface.physics import Sphere
from kineticcomputing.interface.wind_tpc import slice_state

POS = np.array([[0.4, 0.1], [-0.2, 0.5], [0.0, -0.3], [0.7, 0.7]])


def test_shape_matches_flux():
    f = Flux()
    for v in ([0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.1, 0.1, 0.0], [1.0, -2.0, 0.0]):
        assert np.allclose(shape(np.array(v)), f.shape(np.array(v)))


def test_pointer_is_the_weighted_mean():
    assert np.allclose(pointer(POS), POS.mean(0))
    assert np.allclose(pointer(POS, weights=[1, 0, 0, 0]), POS[0])
    assert np.allclose(pointer(POS, weights=[1, 1, 1, 1], ok=[0, 1, 1, 0]), POS[1:3].mean(0))
    assert pointer(POS, ok=np.zeros(4)) is None


def test_gust_is_a_gaussian_bump_along_u():
    p, u = np.array([0.5, 0.0]), np.array([0.6, -0.2])
    assert np.allclose(gust(p, p, u, 0.2), u)
    d = 0.2
    assert np.allclose(gust(p + [0, d], p, u, 0.2, gain=2.0), 2 * np.exp(-0.5) * u)
    assert np.linalg.norm(gust([-0.9, 0.0], p, u, 0.1)) < 1e-12
    assert np.allclose(gust_force([0.5, 0.0, 0.3], p, u, 0.2), [*u, 0.0])
    assert np.allclose(gust([[0, 0], [1, 1]], p, u, np.inf), u)
    with pytest.raises(NotImplementedError):
        gust(p, p, u, 0.2, mode="sink")


def test_infinite_reach_through_flux_is_the_uniform_wind():
    u = np.array([0.5, 0.1])
    ref = Flux()  # private reference: the same drive written directly as one uniform vector on every cell
    ref.drive[..., :2] = shape(u)
    f = Flux()
    set_flux_drive(f, np.array([0.3, 0.3]), u, 1e9)
    for _ in range(120):
        ref.step(1 / 60)
        f.step(1 / 60)
    assert np.abs(ref.grid[..., :2]).max() > 0.3
    assert np.allclose(f.grid[..., :2], ref.grid[..., :2], atol=1e-9)
    assert np.allclose(f.sample(np.array([0.3, -0.4, 0.2])), ref.sample(np.array([0.3, -0.4, 0.2])), atol=1e-9)


def test_flux_field_is_local_and_planar():
    f = Flux()
    p = np.array([0.4, 0.1])
    set_flux_drive(f, p, np.array([0.6, 0.0]), 0.15)
    assert np.all(f.drive[..., 2] == 0) and np.allclose(f.drive[:, :, 0], f.drive[:, :, -1])
    for _ in range(60):
        f.step(1 / 60)
    assert slice_state(f).shape == (2, 12, 12, 2)
    assert np.linalg.norm(f.sample(np.array([*p, 0.0]))) > 5 * np.linalg.norm(f.sample(np.array([-0.8, -0.8, 0.0])))
    set_flux_drive(f, None, np.zeros(2), 0.15)
    assert not f.drive.any()


def test_gust_with_depth_zero_wells_changes_nothing():
    L = HexLattice(depth=0.0)
    a, b = Sphere(), Sphere()
    for _ in range(100):
        g = gust_force(a.r, np.array([0.1, 0.0]), np.array([0.5, 0.2]), 0.4, gain=3.0)
        a.step(g)
        b.step(g + L.force(b.r))
    assert np.array_equal(a.r, b.r)


def test_pointer_tracker():
    tr = PointerTracker()
    p, u = tr(POS, [1, 0, 0, 0], np.ones(4), 0.0)
    assert not u.any()
    p, u = tr(POS + [0.1, 0.0], [1, 0, 0, 0], np.ones(4), 0.1)
    assert np.allclose(u, [1.0, 0.0])
    p, u = tr(POS, [1, 0, 0, 0], np.zeros(4), 0.2)
    assert p is None and not u.any()
