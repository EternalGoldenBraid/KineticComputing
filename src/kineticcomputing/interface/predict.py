"""Gaussian rollout of the sphere and its local flux (WP7.4, proposal): predicted mean and covariance, no sampling.

Reduced state x = (r, v, F, P), 12 numbers: sphere position and velocity, the substrate force F at the sphere and its
rate P = dF/dt. The cube's other cells are dropped: the Laplacian term and the advection of F by the moving sphere are
not modelled, so this is exact for the uniform substrate and a local approximation for the spatial one. Walls and the
speed cap are not modelled either (the horizon is meant to stay inside the cube).

    P' = (rho P + dt (kappa u - k_s F)) / (rho + gamma_s dt);   F += dt P            (Flux._step2, one substep)
    v += dt (F - gamma v) / mass;                               r += dt v            (Sphere.step)

The observed output z = (r, v, a), a = (F - gamma v) / mass, is what targets are written in. The mean follows f, the
covariance P_{k+1} = J P_k J^T + Q with J = df/dx by central differences (exact for this map, which is linear in x).
Pure numpy.
"""

from dataclasses import dataclass, replace

import numpy as np

D = 12  # state size
Z = 9  # output size (r, v, a)


@dataclass(frozen=True)
class Theta:
    """Substrate and sphere parameters the loss is differentiated against; defaults are those of Flux and Sphere."""

    rho: float = 0.5
    gamma_s: float = 1.0
    k_s: float = 0.6
    kappa: float = 8.0
    mass: float = 1.0
    gamma: float = 1.5


def step(x, u, theta: Theta, dt: float, lattice=None) -> np.ndarray:
    """One step of the reduced dynamics; u is the drive at the sphere (3,), in the units of Flux.drive.
    `lattice` (hexcell.HexLattice, optional) adds its well force -grad U(r) to the sphere's acceleration."""
    x = np.asarray(x, float)
    r, v, F, P = x[..., 0:3], x[..., 3:6], x[..., 6:9], x[..., 9:12]
    P = (theta.rho * P + dt * (theta.kappa * u - theta.k_s * F)) / (theta.rho + theta.gamma_s * dt)
    F = F + dt * P
    f = F - theta.gamma * v
    if lattice is not None and lattice.depth != 0.0:
        f = f + lattice.force(r)
    v = v + dt * f / theta.mass
    r = r + dt * v
    return np.concatenate([r, v, F, P], axis=-1)


def jacobian(x, u, theta: Theta, dt: float, eps: float = 1e-6, lattice=None) -> np.ndarray:
    """df/dx at (x, u) by central differences (all 2 D perturbed states in one batched `step`)."""
    d = eps * np.eye(D)
    return ((step(x + d, u, theta, dt, lattice) - step(x - d, u, theta, dt, lattice)) / (2 * eps)).T


def output_matrix(theta: Theta) -> np.ndarray:
    """H with z = H x = (r, v, a)."""
    H = np.zeros((Z, D))
    H[0:6, 0:6] = np.eye(6)
    H[6:9, 3:6] = -theta.gamma / theta.mass * np.eye(3)
    H[6:9, 6:9] = np.eye(3) / theta.mass
    return H


def rollout(m0, P0, u, theta: Theta, h: int, dt: float, mode: str = "held", Q=None, lattice=None):
    """Propagate N(m0, P0) for h steps; returns means (h, 12) and covariances (h, 12, 12) for k = 1..h.

    mode 'held': the drive u (3,) is held, or (h, 3) is the given sequence. mode 'coast': the drive is zero, so the result
    is where the sphere stops if the user lets go. `lattice` adds the well force of hexcell.HexLattice. Q (12, 12) is the process noise added each step (default 0).
    """
    m = np.asarray(m0, float).copy()
    P = np.asarray(P0, float).copy()
    Q = np.zeros((D, D)) if Q is None else np.asarray(Q, float)
    if mode == "coast":
        us = np.zeros((h, 3))
    elif mode == "held":
        us = np.broadcast_to(np.asarray(u, float), (h, 3))
    else:
        raise ValueError(f"mode must be 'held' or 'coast', not {mode!r}")
    means, covs = np.empty((h, D)), np.empty((h, D, D))
    linear = lattice is None or lattice.depth == 0.0  # the step is affine in x: one Jacobian serves every k
    J = jacobian(m, us[0], theta, dt, lattice=lattice) if linear else None
    for k in range(h):
        if not linear:
            J = jacobian(m, us[k], theta, dt, lattice=lattice)
        m = step(m, us[k], theta, dt, lattice)
        P = J @ P @ J.T + Q
        means[k], covs[k] = m, 0.5 * (P + P.T)
    return means, covs


def output_moments(means, covs, theta: Theta):
    """Means (h, 9) and covariances (h, 9, 9) of z = (r, v, a)."""
    H = output_matrix(theta)
    return means @ H.T, H @ covs @ H.T


def default_target(cue, h: int, s_pos=(0.5, 0.05), s_vel=(2.0, 0.1), s_acc=(10.0, 1.0)):
    """Arrive at the cue at rest: x*_k = (cue, 0, 0); S_k tightens geometrically from the first to the last step.

    Each s_* is (loose, tight) standard deviation; returns means (h, 9) and covariances (h, 9, 9).
    """
    tgt = np.zeros((h, Z))
    tgt[:, 0:3] = np.asarray(cue, float)
    w = np.linspace(0.0, 1.0, h)
    sd = np.concatenate([(a ** (1 - w) * b**w)[:, None] * np.ones(3) for a, b in (s_pos, s_vel, s_acc)], axis=1)
    return tgt, np.einsum("ki,ij->kij", sd**2, np.eye(Z))


def kl_gauss(m, P, mt, S, jitter: float = 1e-9) -> float:
    """KL( N(m, P) || N(mt, S) ); jitter keeps a singular P (no process noise) finite."""
    d = len(m)
    P = P + jitter * np.eye(d)
    dm = np.asarray(mt, float) - m
    Si = np.linalg.inv(S)
    return 0.5 * (np.trace(Si @ P) + dm @ Si @ dm - d + np.linalg.slogdet(S)[1] - np.linalg.slogdet(P)[1])


def trajectory_loss(means, covs, target_means, target_covs) -> float:
    """sum_k KL( N(m_k, P_k) || N(x*_k, S_k) ), all in the same space (use `output_moments` for z = (r, v, a))."""
    return float(sum(kl_gauss(m, P, t, S) for m, P, t, S in zip(means, covs, target_means, target_covs)))


def expected_sq_distance(means, covs, cue) -> np.ndarray:
    """E|r_k - c|^2 = |m_k - c|^2 + tr P_k(r), per step (h,)."""
    d = means[:, 0:3] - np.asarray(cue, float)
    return (d**2).sum(1) + np.trace(covs[:, 0:3, 0:3], axis1=1, axis2=2)


def predicted_loss(m0, P0, u, theta: Theta, cue, h: int, dt: float, mode: str = "coast", Q=None, target=None) -> float:
    """Rollout under theta, then the KL trajectory loss against `target` (default: arrive at `cue` at rest)."""
    means, covs = rollout(m0, P0, u, theta, h, dt, mode, Q)
    zm, zc = output_moments(means, covs, theta)
    tm, tc = default_target(cue, h) if target is None else target
    return trajectory_loss(zm, zc, tm, tc)


def loss_gradient(loss_of_theta, theta: Theta, names=("gamma", "mass", "rho", "gamma_s", "k_s", "kappa"), rel: float = 1e-4) -> dict:
    """d loss / d theta_i by central differences (relative step), for the named parameters."""
    g = {}
    for n in names:
        x = getattr(theta, n)
        e = rel * max(abs(x), 1e-3)
        g[n] = (loss_of_theta(replace(theta, **{n: x + e})) - loss_of_theta(replace(theta, **{n: x - e}))) / (2 * e)
    return g
