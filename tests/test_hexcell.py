import numpy as np
import pytest

from kineticcomputing.interface import predict
from kineticcomputing.interface.hexcell import HexLattice, cell_probabilities, stop_cell_probabilities
from kineticcomputing.interface.physics import Sphere


SQ = np.sqrt(3) / 2


def test_geometry():
    L = HexLattice()
    assert L.n_cells == 37
    i = L.index(0, 0)
    assert np.allclose(L.centre(i), 0)
    d = np.linalg.norm(L.centres[L.neighbours(i)], axis=1)
    assert len(d) == 6 and np.allclose(d, L.a)
    assert len(L.neighbours(L.index(3, 0))) == 3
    assert np.all(L.cell_of(L.centres) == np.arange(37))
    assert L.label(5) == "5" and HexLattice(R=1, labels=tuple("abcdefg")).label(0) == "a"


def test_cell_assignment_mirror_symmetric():
    L = HexLattice()
    pts = np.random.default_rng(0).uniform(-1, 1, (400, 2))
    assert np.allclose(L.centres[L.cell_of(pts * [1, -1])], L.centres[L.cell_of(pts)] * [1, -1])


def test_cell_assignment_rotation():
    L = HexLattice()
    pts = np.random.default_rng(1).uniform(-0.8, 0.8, (300, 2))
    c, s = 0.5, SQ
    rot = np.array([[c, -s], [s, c]])
    assert np.allclose(L.centres[L.cell_of(pts @ rot.T)], L.centres[L.cell_of(pts)] @ rot.T, atol=1e-9)


def test_depth_zero_reproduces_planar_dynamics():
    th = predict.Theta()
    x = np.array([0.2, -0.1, 0, 0.3, 0.1, 0, 0.5, 0.2, 0, 0.1, 0, 0])
    off = HexLattice(depth=0.0)
    assert np.array_equal(predict.step(x, np.zeros(3), th, 1 / 30, off), predict.step(x, np.zeros(3), th, 1 / 30))
    m1, P1 = predict.rollout(x, 1e-3 * np.eye(12), 0, th, 20, 1 / 30, "coast", lattice=off)
    m2, P2 = predict.rollout(x, 1e-3 * np.eye(12), 0, th, 20, 1 / 30, "coast")
    assert np.array_equal(m1, m2) and np.array_equal(P1, P2)
    assert not np.any(off.force(np.array([0.1, 0.2, 0.0])))


def test_force_is_minus_gradient_of_potential():
    L = HexLattice(depth=3.0)
    r = np.array([0.13, -0.21])
    eps = 1e-6
    g = [(L.potential(r + eps * e) - L.potential(r - eps * e)) / (2 * eps) for e in np.eye(2)]
    assert np.allclose(L.force(r), -np.array(g), atol=1e-6)
    assert L.force(np.array([0.1, 0.2, 0.7]))[2] == 0.0


def test_still_sphere_settles_at_the_nearest_centre():
    L = HexLattice(depth=4.0)
    for i in (0, 7, 20):
        c = L.centre(i)
        sp = Sphere()
        sp.reset(np.array([c[0] + 0.03, c[1] - 0.02, 0.0]))
        for _ in range(1500):
            sp.step(L.force(sp.r))
        assert np.linalg.norm(sp.r[:2] - c) < 2e-3
    assert np.abs(L.force(L.centre(L.index(0, 0)))).max() < 1e-12


def test_barrier_height_matches_formula():
    # well separated (w << a): U(centre) = -depth, U(midpoint) = -2 depth exp(-a^2 / 8 w^2)
    a, w, depth = 0.3, 0.05, 2.0
    L = HexLattice(a=a, w=w, depth=depth)
    expect = depth * (1 - 2 * np.exp(-a**2 / (8 * w**2)))
    assert L.barrier(L.index(0, 0)) == pytest.approx(expect, rel=1e-4)
    assert L.barrier(L.index(0, 0)) > 0


def brute(L, mean, cov, n=1500):
    ex = 6 * np.sqrt(np.diag(cov).max())
    x = np.linspace(-ex, ex, n)
    gx, gy = np.meshgrid(x + mean[0], x + mean[1], indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    d = pts - mean
    w = np.exp(-0.5 * np.einsum("ni,ij,nj->n", d, np.linalg.inv(cov), d))
    return np.bincount(L.cell_of(pts), weights=w / w.sum(), minlength=L.n_cells)


@pytest.mark.parametrize("mean,cov", [
    ((0.05, 0.02), [[0.01, 0.003], [0.003, 0.02]]),
    ((0.3, 0.0), [[0.002, 0], [0, 0.002]]),
    ((-0.4, 0.3), [[0.05, -0.02], [-0.02, 0.03]]),
])
def test_cell_probabilities_match_grid_integration(mean, cov):
    L = HexLattice()
    p = cell_probabilities(L, mean, cov)
    assert p.sum() == pytest.approx(1.0)
    assert np.abs(p - brute(L, np.array(mean), np.array(cov))).max() < 1e-2


def test_cell_probabilities_limits():
    L = HexLattice()
    p = cell_probabilities(L, L.centre(9), 1e-8 * np.eye(2))
    assert p.argmax() == 9 and p[9] > 0.99
    far = cell_probabilities(L, (5.0, 5.0), 1e-4 * np.eye(2))
    assert far.sum() == pytest.approx(1.0)


def test_stop_cell_from_coast_rollout_is_deterministic_and_normalised():
    th = predict.Theta()
    L = HexLattice()
    x = np.zeros(12)
    x[0:2] = L.centre(L.index(0, 0))
    x[3] = 0.8  # moving along +x, then coasts
    P = np.diag([1e-4] * 3 + [1e-3] * 3 + [1e-3] * 6)
    p1 = stop_cell_probabilities(L, x, P, th, 60, 1 / 30)
    p2 = stop_cell_probabilities(L, x, P, th, 60, 1 / 30)
    assert np.array_equal(p1, p2) and p1.sum() == pytest.approx(1.0)
    assert L.centre(p1.argmax())[0] > 0.0


def test_cell_of_and_probabilities_match_the_direct_distances():
    from kineticcomputing.interface.hexcell import HexLattice, _whitened_grid, cell_probabilities

    lat = HexLattice()
    rng = np.random.default_rng(0)
    r = rng.normal(size=(500, 2)) * 0.6
    assert (lat.cell_of(r) == np.argmin(((r[:, None, :] - lat.centres) ** 2).sum(-1), -1)).all()
    m, C = np.array([0.1, -0.2]), np.array([[0.05, 0.01], [0.01, 0.02]])
    z, w = _whitened_grid(41, 6.0)
    ref = np.bincount(lat.cell_of(m + z @ np.linalg.cholesky(C + 1e-14 * np.eye(2)).T), weights=w, minlength=lat.n_cells)
    assert np.allclose(cell_probabilities(lat, m, C, n=41), ref, atol=1e-15)
