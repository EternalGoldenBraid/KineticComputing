import numpy as np
import pytest

from kineticcomputing.interface.controlmode import Flux
from kineticcomputing.interface.physics import Sphere
from kineticcomputing.interface.predict import (
    D,
    Theta,
    expected_sq_distance,
    jacobian,
    loss_gradient,
    predicted_loss,
    rollout,
    step,
)

DT = 1 / 120


def _spd(rng, n, scale):
    A = rng.normal(size=(n, n))
    return scale * (A @ A.T + n * np.eye(n))


def test_linear_case_matches_closed_form():
    rng = np.random.default_rng(0)
    th = Theta()
    m0, P0, Q = rng.normal(size=D), _spd(rng, D, 1e-3), _spd(rng, D, 1e-5)
    h = 30
    means, covs = rollout(m0, P0, np.zeros(3), th, h, DT, "coast", Q)
    A = jacobian(np.zeros(D), np.zeros(3), th, DT)
    Ah = np.linalg.matrix_power(A, h)
    np.testing.assert_allclose(means[-1], Ah @ m0, atol=1e-9)
    P = Ah @ P0 @ Ah.T + sum(np.linalg.matrix_power(A, j) @ Q @ np.linalg.matrix_power(A, j).T for j in range(h))
    np.testing.assert_allclose(covs[-1], P, rtol=1e-6, atol=1e-10)


def test_matches_monte_carlo():
    rng = np.random.default_rng(1)
    th = Theta()
    m0, P0, Q = rng.normal(size=D) * 0.2, _spd(rng, D, 1e-3), _spd(rng, D, 1e-5)
    u, h, n = np.array([0.3, -0.2, 0.1]), 40, 2000
    means, covs = rollout(m0, P0, u, th, h, DT, "held", Q)
    x = rng.multivariate_normal(m0, P0, n)
    for _ in range(h):
        x = np.array([step(xi, u, th, DT) for xi in x]) + rng.multivariate_normal(np.zeros(D), Q, n)
    assert np.abs(x.mean(0) - means[-1]).max() < 4 * np.sqrt(np.diag(covs[-1]).max() / n)
    np.testing.assert_allclose(np.cov(x.T), covs[-1], rtol=0.2, atol=0.1 * np.diag(covs[-1]).max())


def test_coast_matches_sphere_and_flux():
    fx = Flux()
    fx.grid[:], fx.mom[:] = [0.4, -0.2, 0.1], [0.3, 0.0, -0.1]  # a uniform field stays uniform: the reduced model is exact
    sp = Sphere(dt=DT)
    sp.reset([-0.2, 0.1, 0.0])
    sp.v = np.array([0.5, 0.0, 0.2])
    th = Theta(rho=fx.inertia, gamma_s=fx.damping, k_s=fx.restoring_pull, kappa=fx.push_gain, gamma=sp.gamma, mass=sp.mass)
    m0 = np.concatenate([sp.r, sp.v, fx.force(sp.r), fx.sample(sp.r, fx.mom)])
    h = 120
    means, _ = rollout(m0, np.zeros((D, D)), None, th, h, DT, "coast")
    for _ in range(h):
        fx.step(DT)
        sp.step(fx.force(sp.r))
    np.testing.assert_allclose(means[-1, 0:3], sp.r, atol=1e-9)
    np.testing.assert_allclose(means[-1, 3:6], sp.v, atol=1e-9)


def test_more_damping_lowers_predicted_overshoot_loss():
    cue = np.array([0.3, 0.0, 0.0])
    m0 = np.zeros(D)
    m0[3] = 2.0  # moving at the cue much faster than the drag can stop
    P0 = 1e-4 * np.eye(D)

    def loss(th):
        return predicted_loss(m0, P0, None, th, cue, h=120, dt=DT, mode="coast", Q=1e-8 * np.eye(D))

    assert loss_gradient(loss, Theta(), names=("gamma",))["gamma"] < 0
    means, covs = rollout(m0, P0, None, Theta(), 120, DT, "coast")
    assert expected_sq_distance(means, covs, cue)[-1] > 0.3**2


def test_bad_mode():
    with pytest.raises(ValueError):
        rollout(np.zeros(D), np.zeros((D, D)), None, Theta(), 3, DT, "free")


def test_linear_rollout_matches_per_step_jacobians():
    from kineticcomputing.interface import predict as PR

    th, rng = PR.Theta(), np.random.default_rng(0)
    m0 = rng.normal(size=12) * 0.3
    A = rng.normal(size=(12, 12))
    P0 = A @ A.T * 0.01
    means, covs = PR.rollout(m0, P0, rng.normal(size=3), th, 20, 1 / 30)
    m, P = m0.copy(), P0.copy()
    u = np.zeros(3)
    for k in range(20):
        J = np.stack([(PR.step(m + e, u, th, 1 / 30) - PR.step(m - e, u, th, 1 / 30)) / 2e-6 for e in 1e-6 * np.eye(12)], 1)
        m = PR.step(m, u, th, 1 / 30)
        P = J @ P @ J.T
    assert np.allclose(covs[-1], 0.5 * (P + P.T), atol=1e-8) and np.allclose(PR.jacobian(m0, u, th, 1 / 30), PR.jacobian(m0 + 0.1, u, th, 1 / 30))
