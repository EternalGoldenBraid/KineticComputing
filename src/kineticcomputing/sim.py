"""Simulated sensors on top of recorded reference motion. All observations here are synthetic."""

import numpy as np

from .model import Observations


def simulate(
    truth: np.ndarray,
    dt: float,
    *,
    imu_joints: np.ndarray,
    sigma_cam: float,
    sigma_imu: float,
    cam_every: int,
    occlusions: list[tuple[int, int, np.ndarray]],
    rng: np.random.Generator,
    dropout: float = 0.2,
    imu_shift: int = 0,
) -> Observations:
    """Camera-like noisy positions at a low rate with dropout and occlusion gaps, and
    IMU-like noisy accelerations (global frame, no gravity or bias: an idealisation).

    occlusions: (start, stop, joints) frame ranges where those joints are not seen by the camera.
    imu_shift: shifts the accelerations in time; a control that should remove the IMU benefit.
    """
    T, J, _ = truth.shape
    t, j = np.meshgrid(np.arange(0, T, cam_every), np.arange(J), indexing="ij")
    t, j = t.ravel(), j.ravel()
    keep = rng.random(t.size) > dropout
    for a, b, js in occlusions:
        keep &= ~((t >= a) & (t < b) & np.isin(j, js))
    t, j = t[keep], j[keep]
    y = truth[t, j] + rng.normal(0, sigma_cam, (t.size, 3))

    acc = np.zeros_like(truth)
    acc[1:-1] = (truth[2:] - 2 * truth[1:-1] + truth[:-2]) / dt**2
    acc = np.roll(acc, imu_shift, axis=0)
    a_obs = acc[:, imu_joints] + rng.normal(0, sigma_imu, (T, len(imu_joints), 3))
    return Observations(t, j, y, imu_joints, a_obs)
