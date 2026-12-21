"""Model: a factor graph over joint positions x[t, j, :], no solver code here.

Factors (all Gaussian, residual = (prediction - value) / sigma):
  dynamics  x[t+1] - 2 x[t] + x[t-1]                  = 0   (white-acceleration prior)
  camera    x[t, j]                                   = y   (position observation)
  imu       (x[t+1] - 2 x[t] + x[t-1]) / dt^2         = a   (acceleration observation)
  bone      |x[t, child] - x[t, parent]|              = L   (spatial constraint, nonlinear)
"""

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp


@dataclass
class Observations:
    cam_t: np.ndarray  # (K,) frame index
    cam_j: np.ndarray  # (K,) joint index
    cam_y: np.ndarray  # (K, 3)
    imu_j: np.ndarray  # (S,) sensor joint indices
    imu_a: np.ndarray  # (T, S, 3), entries at the first/last frame are unused


@dataclass
class Model:
    n_frames: int
    n_joints: int
    dt: float
    edges: np.ndarray  # (E, 2) parent, child joint indices
    bone_len: np.ndarray  # (E,)
    sigma_dyn: float
    sigma_cam: float
    sigma_imu: float
    sigma_bone: float
    obs: Observations
    use_imu: bool = True
    use_bone: bool = True
    use_cam: bool = True
    _lin: tuple = field(default=None, repr=False)

    def idx(self, t, j):
        return (np.asarray(t) * self.n_joints + np.asarray(j)) * 3

    @property
    def n_vars(self) -> int:
        return self.n_frames * self.n_joints * 3

    def _second_diff(self) -> sp.csr_matrix:
        """(T-2)*J*3 x n_vars operator taking x[t+1] - 2 x[t] + x[t-1]."""
        T, J = self.n_frames, self.n_joints
        t = np.arange(1, T - 1)[:, None, None]
        j = np.arange(J)[None, :, None]
        c = np.arange(3)[None, None, :]
        row = ((t - 1) * J + j) * 3 + c
        base = lambda tt: (tt * J + j) * 3 + c
        rows = np.broadcast_to(row, (T - 2, J, 3)).ravel()
        cols = [np.broadcast_to(base(t + d), row.shape).ravel() for d in (-1, 0, 1)]
        vals = [1.0, -2.0, 1.0]
        return sp.csr_matrix(
            (np.concatenate([np.full(rows.size, v) for v in vals]),
             (np.tile(rows, 3), np.concatenate(cols))),
            shape=((T - 2) * J * 3, self.n_vars),
        )

    def linear_system(self) -> tuple[sp.csr_matrix, np.ndarray]:
        """Stack the linear factors as whitened rows A x - b."""
        if self._lin is not None:
            return self._lin
        T, J = self.n_frames, self.n_joints
        D = self._second_diff()
        blocks, rhs = [D / self.sigma_dyn], [np.zeros(D.shape[0])]
        if self.use_imu:
            s = self.obs.imu_j
            sel = (
                ((np.arange(1, T - 1)[:, None, None] - 1) * J + s[None, :, None]) * 3
                + np.arange(3)[None, None, :]
            ).ravel()
            blocks.append(D[sel] / (self.dt**2 * self.sigma_imu))
            rhs.append((self.obs.imu_a[1 : T - 1] / self.sigma_imu).ravel())
        if self.use_cam and len(self.obs.cam_t):
            K = len(self.obs.cam_t)
            cols = self.idx(self.obs.cam_t, self.obs.cam_j)[:, None] + np.arange(3)[None, :]
            P = sp.csr_matrix(
                (np.full(K * 3, 1.0 / self.sigma_cam), (np.arange(K * 3), cols.ravel())),
                shape=(K * 3, self.n_vars),
            )
            blocks.append(P)
            rhs.append((self.obs.cam_y / self.sigma_cam).ravel())
        self._lin = (sp.vstack(blocks).tocsr(), np.concatenate(rhs))
        return self._lin

    def bone_residual(self, x: np.ndarray) -> tuple[np.ndarray, sp.csr_matrix]:
        X = x.reshape(self.n_frames, self.n_joints, 3)
        d = X[:, self.edges[:, 1]] - X[:, self.edges[:, 0]]  # (T, E, 3)
        norm = np.linalg.norm(d, axis=2)
        r = ((norm - self.bone_len[None, :]) / self.sigma_bone).ravel()
        u = d / np.maximum(norm, 1e-9)[..., None] / self.sigma_bone
        T, E = norm.shape
        rows = np.repeat(np.arange(T * E), 3)
        t = np.repeat(np.arange(T), E)
        pc = self.idx(t, self.edges[np.tile(np.arange(E), T), 1])
        pp = self.idx(t, self.edges[np.tile(np.arange(E), T), 0])
        c3 = np.arange(3)[None, :]
        cols_c = (pc[:, None] + c3).ravel()
        cols_p = (pp[:, None] + c3).ravel()
        uu = u.reshape(-1, 3).ravel()
        J = sp.csr_matrix(
            (np.concatenate([uu, -uu]), (np.tile(rows, 2), np.concatenate([cols_c, cols_p]))),
            shape=(T * E, self.n_vars),
        )
        return r, J

    def residual(self, x: np.ndarray) -> np.ndarray:
        A, b = self.linear_system()
        r = A @ x - b
        if self.use_bone:
            r = np.concatenate([r, self.bone_residual(x)[0]])
        return r

    def jacobian(self, x: np.ndarray) -> sp.csr_matrix:
        A, _ = self.linear_system()
        if self.use_bone:
            return sp.vstack([A, self.bone_residual(x)[1]]).tocsr()
        return A
