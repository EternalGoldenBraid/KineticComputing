"""Gravity-aware graph diffusion for pose sonification (Phase 2).

Pure NumPy + standard library; decoupled from audio, camera, and UI.

Evolves a non-negative scalar energy field e(t) on any Skeleton graph G = (V, E) via
the mass-conserving directed drift-diffusion PDE:

    de/dt = -D * L_g(t) * e - decay * e + inject_scale * u(t)

where L_g(t) is the gravity-biased transport Laplacian (column-sum zero M-matrix)
with edge conductance w_{i->j} = (1 / max(||x_j - x_i||, min_len)) * exp(beta * d_hat_{i->j} . g_hat).
For beta > 0, energy flows preferentially downward along gravity (e.g. from raised
wrists -> elbows -> shoulders -> torso -> hips -> legs) even while the pose is held still.

Time integration uses implicit Euler:
    (I + dt * (D * L_g + decay * I)) e_{k+1} = e_k + dt * inject_scale * u_k
which is unconditionally stable and preserves e >= 0 for any D >= 0, decay >= 0, dt > 0.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from kineticcomputing.sonify.kinematics import (
    KinematicState,
    PitchConfig,
    node_frequency_bounds,
    quantize_frequency,
)


class GraphDiffuser:
    """Continuous gravity-aware graph diffusion over a pose skeleton."""

    def __init__(
        self,
        n_nodes: int,
        edges: Sequence[tuple[int, int]],
        diffusivity: float = 0.4,
        gravity_beta: float = 1.5,
        decay: float = 0.45,
        inject_scale: float = 2.8,
        min_edge_len: float = 0.15,
        gravity_dir: tuple[float, float, float] = (0.0, -1.0, 0.0),
        paused: bool = False,
    ) -> None:
        if n_nodes < 1:
            raise ValueError(f"n_nodes must be >= 1, got {n_nodes}")
        self.n_nodes = int(n_nodes)
        self.edges: tuple[tuple[int, int], ...] = tuple((int(i), int(j)) for i, j in edges)
        self.diffusivity = max(0.0, float(diffusivity))
        self.gravity_beta = float(gravity_beta)
        self.decay = max(0.0, float(decay))
        self.inject_scale = max(0.0, float(inject_scale))
        self.min_edge_len = max(1e-3, float(min_edge_len))
        g = np.asarray(gravity_dir, dtype=np.float64)
        gn = float(np.linalg.norm(g))
        self.gravity_hat = (g / gn) if gn > 1e-9 else np.array([0.0, -1.0, 0.0], dtype=np.float64)
        self.paused = bool(paused)
        self.energy = np.zeros(self.n_nodes, dtype=np.float64)

    def reset(self) -> None:
        self.energy.fill(0.0)

    def build_laplacian(self, X: np.ndarray, ok: np.ndarray) -> np.ndarray:
        """Build mass-conserving directed gravity-biased transport Laplacian L_g (N, N)."""
        X_arr = np.asarray(X, dtype=np.float64)
        ok_arr = np.asarray(ok, dtype=bool)
        L = np.zeros((self.n_nodes, self.n_nodes), dtype=np.float64)
        beta = self.gravity_beta
        g_hat = self.gravity_hat
        min_len = self.min_edge_len

        for i, j in self.edges:
            if not (ok_arr[i] and ok_arr[j]):
                continue
            d_ij = X_arr[j] - X_arr[i]
            dist = float(np.linalg.norm(d_ij))
            w0 = 1.0 / max(dist, min_len)
            if dist > 1e-9 and beta != 0.0:
                align = float(np.dot(d_ij / dist, g_hat))  # >0 when j is lower than i
                w_ij = w0 * float(np.exp(np.clip(beta * align, -4.0, 4.0)))
                w_ji = w0 * float(np.exp(np.clip(-beta * align, -4.0, 4.0)))
            else:
                w_ij = w0
                w_ji = w0

            # Flow i -> j leaves i (+L[i,i]) and enters j (-L[j,i])
            L[i, i] += w_ij
            L[j, i] -= w_ij
            # Flow j -> i leaves j (+L[j,j]) and enters i (-L[i,j])
            L[j, j] += w_ji
            L[i, j] -= w_ji

        return L

    def step(
        self,
        dt: float,
        X: np.ndarray,
        ok: np.ndarray,
        injection: np.ndarray,
    ) -> np.ndarray:
        """Advance energy field by dt seconds via unconditionally stable implicit Euler."""
        dt = float(dt)
        if self.paused or dt <= 0.0:
            return self.energy.copy()
        dt = min(dt, 0.25)

        ok_arr = np.asarray(ok, dtype=bool)
        u = np.maximum(0.0, np.asarray(injection, dtype=np.float64))
        u = np.where(ok_arr, u, 0.0)

        L = self.build_laplacian(X, ok_arr)
        A = np.eye(self.n_nodes, dtype=np.float64) + dt * (
            self.diffusivity * L + self.decay * np.eye(self.n_nodes, dtype=np.float64)
        )
        rhs = self.energy + dt * self.inject_scale * u
        e_next = np.linalg.solve(A, rhs)
        e_next = np.where(e_next > 1e-5, e_next, 0.0)
        e_next = np.minimum(e_next, 12.0)  # soft ceiling so runaway input stays bounded
        self.energy = e_next
        return self.energy.copy()


def kinematic_injection(state: KinematicState, cfg: PitchConfig) -> np.ndarray:
    """Compute per-node non-negative energy injection u_i(t) biased toward opposing gravity.

    Nodes accelerating upward against gravity (gradient ascent along -g_hat) inject
    proportionally more energy; stationary nodes inject 0.
    """
    active = np.asarray(state.ok, dtype=bool) & (state.accel > cfg.still_threshold)
    u_mag = np.maximum(0.0, state.accel - cfg.still_threshold) / max(float(cfg.accel_ref), 1e-6)

    gamma = float(np.clip(cfg.gravity_bias, 0.0, 1.0))
    if gamma > 0.0:
        g_vec = np.asarray(cfg.gravity_dir, dtype=np.float64)
        g_norm = float(np.linalg.norm(g_vec))
        if g_norm > 1e-9:
            up_hat = -g_vec / g_norm
            cos_up = np.clip((state.a @ up_hat) / np.maximum(state.accel, 1e-9), -1.0, 1.0)
            # Lifting against gravity boosts injection; descending injects softly
            dir_weight = np.clip(1.0 + 0.65 * gamma * cos_up, 0.25, 1.65)
            u_mag = u_mag * dir_weight

    return np.where(active, u_mag, 0.0).astype(np.float64)


def map_energy_to_voices(
    energy: np.ndarray,
    ok: np.ndarray,
    cfg: PitchConfig,
    active_nodes: Sequence[int] | None = None,
    energy_threshold: float = 0.015,
    positions: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map diffused per-node energy e_i >= 0 to voice frequencies (Hz) and gains in [0, 1].

    When `positions` is provided and `cfg.height_anchor > 0`, each node's spectral window
    is centered by its 3D height along `-gravity_dir` so nodes stratify across the spectrum
    and downward diffusion cascades from high register (hands/head) to low register (ankles).
    """
    e = np.maximum(0.0, np.asarray(energy, dtype=np.float64))
    active = np.asarray(ok, dtype=bool) & (e > energy_threshold)
    if active_nodes is not None:
        mask = np.zeros(e.shape[0], dtype=bool)
        if len(active_nodes) > 0:
            mask[list(active_nodes)] = True
        active = active & mask

    e_eff = np.maximum(0.0, e - energy_threshold)
    gains = np.where(active, np.tanh(e_eff), 0.0).astype(np.float64)

    f_lo, f_hi = node_frequency_bounds(positions, cfg, n_nodes=e.shape[0])
    s = np.clip(np.tanh(0.75 * e_eff), 0.0, 1.0)
    raw_freqs = f_lo * np.power(f_hi / f_lo, s)
    freqs_hz = quantize_frequency(raw_freqs, cfg).astype(np.float64)
    return freqs_hz, gains
