"""Causal temporal predictive coding of the wind state (WP7.18, proposal): forecasts of the wind from the wind alone.

Observed (clamped) wind state s = (F, P): the force field F and its rate P = dF/dt, on one plane of the grid, in-plane
components only, shape (2, n, n, 2) = (F or P, x, y, component). The predictor sees nothing else: no pose, no node
identities, no cue, no future frame. `observe` and `forecast` take only a time stamp and s.

    z_hat[t+1] = A z[t]                                   latent: external wind-driving dynamics (not a cue, not an intention)
    u[t]       = Phi B z[t]                               drive field on the plane, small fixed Gaussian basis Phi
    s_hat[t+1] = f(s[t], u[t])                            the substrate step of controlmode.Flux, on the plane
    e_z[t+1] = z[t+1] - A z[t],   e_s[t+1] = s[t+1] - f(s[t], u[t])

f is affine in u, f(s, u) = f(s, 0) + G u, so the inference energy is quadratic and exact in z:

    E(z[t]) = |e_s|^2 / (2 sig_s^2) + |z[t] - A z[t-1]|^2 / (2 sig_z^2)

When s[t+1] arrives, z[t] is relaxed to the minimum of E: E is quadratic, so this is one linear solve (a few gradient
steps stall in the poorly conditioned directions of the basis and leave z at its own prediction there). Then the weights
learn, slower than the latent (each step is a fraction of the way to a discounted minimiser): A to the ridge-regularised
least-squares map z[t-1] -> z[t] with forgetting (the preconditioned form of -dE/dA = e_z z[t-1]^T / sig_z^2), B along
-dE/dB = (Phi^T G^T e_s) z[t]^T / sig_s^2, normalised. The spectral radius of A is capped, so the latent forecast cannot
grow. Forecasting rolls z with A and s with f, from the given s, shrinking z by `decay` (0.8) per step: without it the
forecast overshoots at reversals. Defaults (k=5, sig_z=0.03, decay=0.8) were chosen on synthetic seeds 100,101 and
checked on 102,103; with decay, results are flat in sig_z. A fixed-decay AR baseline is within ~2% of this model.

The plane is a slice: the Laplacian and diffusion act in the plane only, and the part of the real drive that is not planar
is absorbed by the latent. Pure numpy; Substrate.step matches Flux._step2 on a field that does not vary along z.
"""

from dataclasses import dataclass, field

from functools import cached_property

import numpy as np

N = 12  # grid size of controlmode.GRID


@dataclass(frozen=True)
class Substrate:
    """Frozen substrate parameters (the defaults of controlmode.Flux, second order); `kappa` multiplies the drive."""

    rho: float = 0.5
    gamma_s: float = 1.0
    k_s: float = 0.6
    c: float = 0.4
    diffuse: float = 0.3
    kappa: float = 8.0
    n: int = N

    @classmethod
    def from_flux(cls, flux) -> "Substrate":
        return cls(flux.inertia, flux.damping, flux.restoring_pull, flux.wave_speed, flux.smoothing, flux.push_gain * flux.gain_mod, flux.n)

    @property
    def dx2(self) -> float:
        return (2.0 / (self.n - 1)) ** 2

    def substeps(self, dt: float) -> int:
        K = self.k_s + 8.0 * self.c**2 / self.dx2
        m = 1
        while m < 64 and (dt / m) ** 2 * K > 2.0 * (self.rho + self.gamma_s * dt / m):
            m *= 2
        return m

    @staticmethod
    def _sum4(g):
        q = np.pad(g, [(0, 0)] * (g.ndim - 3) + [(1, 1), (1, 1), (0, 0)], mode="edge")
        return q[..., :-2, 1:-1, :] + q[..., 2:, 1:-1, :] + q[..., 1:-1, :-2, :] + q[..., 1:-1, 2:, :]

    @cached_property
    def _ops(self):
        """Dense (2 n^2) x (2 n^2) matrices of `_sum4 - 4 I` and of the wave force, on the flattened
        field; the edge-replicate stencil is linear, so a matmul replaces the padded slices (same numbers to rounding)."""
        n = self.n
        m = 2 * n * n
        D = np.empty((m, m))
        for j, e in enumerate(np.eye(m)):
            D[:, j] = (self._sum4(e.reshape(n, n, 2)) - 4.0 * e.reshape(n, n, 2)).ravel()
        return D.T.copy(), (self.c**2 * D / self.dx2 - self.k_s * np.eye(m)).T.copy()

    def step(self, s, u, dt: float):
        """f(s, u): s (..., 2, n, n, 2), u (..., n, n, 2), the drive in the units of Flux.drive. Same law as Flux._step2."""
        n = self.n
        shape = np.shape(s[..., 0, :, :, :])
        F = np.array(s[..., 0, :, :, :]).reshape(shape[:-3] + (-1,))
        P = np.array(s[..., 1, :, :, :]).reshape(shape[:-3] + (-1,))
        ku = self.kappa * np.asarray(u, float).reshape(np.shape(u)[:-3] + (-1,))
        Dt, Wt = self._ops
        m = self.substeps(dt)
        h = dt / m
        den = self.rho + self.gamma_s * h
        for _ in range(m):
            P = (self.rho * P + h * (ku + F @ Wt)) / den
            F = F + h * P
        if self.diffuse > 0:
            F = F + min(self.diffuse * dt, 0.2) * (F @ Dt) / 6.0
        return np.stack([F.reshape(shape), P.reshape(shape)], axis=-4)


def slice_state(flux, k: int | None = None) -> np.ndarray:
    """The observed wind state of a Flux on the plane z = k (default the middle): (2, n, n, 2), in-plane components."""
    k = flux.n // 2 if k is None else k
    return np.stack([flux.grid[:, :, k, :2], flux.mom[:, :, k, :2]])


def embed(F2) -> np.ndarray:
    """A planar force field (n, n, 2) as a Flux grid (n, n, n, 3): the same on every z layer, zero z component."""
    F2 = np.asarray(F2, float)
    n = F2.shape[0]
    out = np.zeros((n, n, n, 3))
    out[..., :2] = F2[:, :, None, :]
    return out


@dataclass
class Forecast:
    t: np.ndarray  # (h,) times of the predicted states
    F: np.ndarray  # (h, n, n, 2) predicted force field
    P: np.ndarray  # (h, n, n, 2) its rate
    u: np.ndarray  # (h, n, n, 2) predicted source (drive) field


@dataclass
class WindTPC:
    sub: Substrate = field(default_factory=Substrate)
    k: int = 5  # basis centres per axis, latent size L = 2 k^2
    width: float = 0.6  # Gaussian basis width, cube half-sides
    sig_s: float = 0.05  # std of the wind residual
    sig_z: float = 0.03  # std of the latent transition; with `decay` the forecast is flat for 0.03 to 1 (WP page)
    lr_a: float = 1.0  # A moves this fraction of the way to the discounted minimiser of sum |e_z|^2 per observation
    forget: float = 0.995  # discount per observation of that sum
    ridge: float = 1e-3  # weight of the pull toward the initial A, so unexcited directions stay put
    lr_b: float = 0.01
    rho_a: float = 0.995  # cap on the spectral radius of A
    a0: float = 0.8  # A starts at a0 I, B at I
    orthonormal: bool = False  # orthonormalise the basis (measured worse here: the unexcited directions get amplified)
    decay: float = 0.8  # extra per-step shrink of z in the forecast only (1 = none): a trust in the extrapolated source
    u_max: float = float("inf")  # clip of the forecast source, in units of the largest source rms seen so far
    horizon: float = 1.0  # default forecast horizon, s
    version: str = "wind_tpc-0.1"

    def __post_init__(self):
        n = self.sub.n
        g = np.linspace(-1.0, 1.0, n)
        c = np.linspace(-1.0, 1.0, self.k)
        X, Y = np.meshgrid(g, g, indexing="ij")
        d2 = (X[..., None, None] - c[:, None]) ** 2 + (Y[..., None, None] - c[None, :]) ** 2
        phi = np.exp(-d2 / (2.0 * self.width**2)).reshape(n, n, -1)  # (n, n, k^2)
        K2 = self.k**2
        Phi = np.zeros((n, n, 2, 2 * K2))
        Phi[:, :, 0, :K2] = phi
        Phi[:, :, 1, K2:] = phi
        Phi = Phi.reshape(n * n * 2, 2 * K2)
        if self.orthonormal:
            Phi = np.linalg.qr(Phi)[0] * n  # unit coefficient = unit rms drive over the plane
        self.Phi = Phi
        self.L = 2 * K2
        self._G: dict[int, np.ndarray] = {}
        self._Gnorm: dict[int, float] = {}
        self.frozen = False
        self.reset()

    def reset(self) -> None:
        """Forget the observations and the learned weights (A = a0 I, B = I); the frozen flag is kept."""
        self.A = self.a0 * np.eye(self.L)
        self.B = np.eye(self.L)
        self.A0 = self.A.copy()
        self.R = self.ridge * np.eye(self.L)  # discounted second moment of the latent z[t-1] ...
        self.C = self.ridge * self.A0  # ... and its cross moment with z[t]; A moves toward C R^-1
        self.u_scale = 0.0  # largest rms of an inferred source so far
        self.z = np.zeros(self.L)  # latest inferred z: the drive of the last observed transition
        self.s = None
        self.t = None
        self.dt = 1.0 / 30.0
        self.n_obs = 0
        self.updates = 0
        self.last = {"e_s": 0.0, "e_z": 0.0, "E": 0.0}

    def freeze(self) -> None:
        self.frozen = True

    def unfreeze(self) -> None:
        self.frozen = False

    def state_dict(self) -> dict:
        return {"version": self.version, "A": self.A.copy(), "B": self.B.copy(), "z": self.z.copy(), "frozen": self.frozen,
                "n_obs": self.n_obs, "updates": self.updates, "dt": self.dt, "t": self.t, "last": dict(self.last),
                "spectral_radius": self.spectral_radius()}

    def spectral_radius(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.A))))

    def _GPhi(self, dt: float) -> np.ndarray:
        """Response of the wind state after one step to a unit coefficient of each basis function: (2 n^2 2, L)."""
        key = int(round(dt * 1e5))
        if key not in self._G:
            n = self.sub.n
            zero = np.zeros((2, n, n, 2))
            cols = self.Phi.T.reshape(self.L, n, n, 2)
            base = self.sub.step(zero, np.zeros((n, n, 2)), dt)
            self._G[key] = (self.sub.step(np.broadcast_to(zero, (self.L, 2, n, n, 2)), cols, dt) - base).reshape(self.L, -1).T
            self._Gnorm[key] = float(np.linalg.norm(self._G[key], 2))
        return self._G[key]

    def _GPhi_norm(self, dt: float) -> float:
        self._GPhi(dt)
        return self._Gnorm[int(round(dt * 1e5))]

    def _cap(self) -> None:
        r = self.spectral_radius()
        if r > self.rho_a:
            self.A *= self.rho_a / r

    def observe(self, t: float, s) -> dict:
        """The wind state s (2, n, n, 2) at time t: infer the latent of the transition that led to it, then learn."""
        s = np.array(s, float)
        if self.s is None or t <= self.t:
            self.s, self.t = s, t
            return self.last
        dt = t - self.t
        GP = self._GPhi(dt)
        res = (s - self.sub.step(self.s, np.zeros(s.shape[1:]), dt)).ravel()  # the wind the drive must explain
        prior = self.A @ self.z
        M = GP @ self.B
        H = M.T @ M / self.sig_s**2 + np.eye(self.L) / self.sig_z**2
        z = prior + np.linalg.solve(H, M.T @ (res - M @ prior) / self.sig_s**2)  # the relaxed (fixed-point) z
        e_s = res - M @ z
        e_z = z - prior
        if not self.frozen:
            self.R = self.forget * self.R + np.outer(self.z, self.z) + (1.0 - self.forget) * self.ridge * np.eye(self.L)
            self.C = self.forget * self.C + np.outer(z, self.z) + (1.0 - self.forget) * self.ridge * self.A0
            self.A += self.lr_a * (np.linalg.solve(self.R, self.C.T).T - self.A)
            self._cap()
            self.B += self.lr_b * np.outer(GP.T @ e_s, z) / ((z @ z + 1e-4) * self._GPhi_norm(dt) ** 2)
            self.updates += 1
        self.z, self.s, self.t, self.dt = z, s, t, dt
        self.u_scale = max(self.u_scale, float(np.sqrt(((self.Phi @ (self.B @ z)) ** 2).mean())))
        self.n_obs += 1
        self.last = {"e_s": float(np.linalg.norm(e_s)), "e_z": float(np.linalg.norm(e_z)),
                     "E": float(0.5 * (e_s @ e_s) / self.sig_s**2 + 0.5 * (e_z @ e_z) / self.sig_z**2)}
        return self.last

    def forecast(self, s=None, h: int | None = None) -> Forecast:
        """Roll the latent (z <- A z) and the wind (s <- f(s, Phi B z)) h steps from s (default the last observed state).

        Uses only what `observe` has seen up to now. h is a number of steps of the mean observation interval; the default
        covers `horizon` seconds. The result is feedback only: nothing here touches a Flux or a sphere.
        """
        if s is None:
            s = self.s
        if s is None:
            raise ValueError("no wind state observed yet")
        h = max(1, int(round(self.horizon / self.dt))) if h is None else h
        n = self.sub.n
        s = np.array(s, float)
        z = self.z.copy()
        Z = np.empty((h, self.L))
        for k in range(h):
            z = self.decay * (self.A @ z)
            Z[k] = z
        U = ((Z @ self.B.T) @ self.Phi.T).reshape(h, n, n, 2)
        Fs, Ps = [], []
        for k in range(h):
            u = U[k]
            if np.isfinite(self.u_max):
                u = u * min(1.0, self.u_max * self.u_scale / max(float(np.sqrt((u**2).mean())), 1e-12))
                U[k] = u
            s = self.sub.step(s, u, self.dt)
            Fs.append(s[0]), Ps.append(s[1])
        t0 = 0.0 if self.t is None else self.t
        return Forecast(t0 + self.dt * np.arange(1, h + 1), np.array(Fs), np.array(Ps), U)

    def coast(self, s=None, h: int | None = None) -> Forecast:
        """The reference: the same rollout with no source (u = 0)."""
        s = self.s if s is None else s
        h = max(1, int(round(self.horizon / self.dt))) if h is None else h
        n = self.sub.n
        s, zero = np.array(s, float), np.zeros((n, n, 2))
        Fs, Ps = [], []
        for _ in range(h):
            s = self.sub.step(s, zero, self.dt)
            Fs.append(s[0]), Ps.append(s[1])
        t0 = 0.0 if self.t is None else self.t
        return Forecast(t0 + self.dt * np.arange(1, h + 1), np.array(Fs), np.array(Ps), np.zeros((h, n, n, 2)))
