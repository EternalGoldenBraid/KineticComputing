"""Per-node 3D kinematics tracking (up to jerk) and kinematics-to-voice mapping for sonification.

Pure numpy + standard library; decoupled from audio, camera, and UI.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from kineticcomputing.interface.graph import FACE10, HAND21, MP_POSE33, SKELETONS, Skeleton

MAJOR_JOINT_INDICES: tuple[int, ...] = MP_POSE33.idx(
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

UPPER_JOINT_INDICES: tuple[int, ...] = MP_POSE33.idx(
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)

ALL_NODE_INDICES: tuple[int, ...] = tuple(range(MP_POSE33.n))

VOICE_PRESETS: dict[str, tuple[int, ...]] = {
    "major13": MAJOR_JOINT_INDICES,
    "upper7": UPPER_JOINT_INDICES,
    "all33": ALL_NODE_INDICES,
}

GRAPH_VOICE_PRESETS: dict[str, dict[str, tuple[int, ...]]] = {
    "mp_pose33": VOICE_PRESETS,
    "hand21": {
        "tips5": HAND21.idx("thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"),
        "palm6": HAND21.idx("wrist", "thumb_cmc", "index_mcp", "middle_mcp", "ring_mcp", "pinky_mcp"),
        "all21": tuple(range(HAND21.n)),
    },
    "face10": {
        "core6": FACE10.idx("nose_tip", "chin", "right_eye_outer", "left_eye_outer", "mouth_right", "mouth_left"),
        "all10": tuple(range(FACE10.n)),
    },
}

GRAPH_NAMES: tuple[str, ...] = ("mp_pose33", "hand21", "face10")

SPECTRAL_PRESETS: dict[str, tuple[float, float]] = {
    "mid": (110.0, 880.0),
    "bass": (30.0, 880.0),
    "sub-wide": (5.0, 2000.0),
    "wide": (20.0, 4000.0),
}


def _smoothing_alpha(cutoff: float | np.ndarray, dt: float) -> float | np.ndarray:
    tau = 1.0 / (2.0 * np.pi * np.maximum(cutoff, 1e-6))
    return 1.0 / (1.0 + tau / dt)


@dataclass
class KinematicState:
    t: float
    x: np.ndarray
    v: np.ndarray
    a: np.ndarray
    j: np.ndarray
    speed: np.ndarray
    accel: np.ndarray
    jerk: np.ndarray
    ok: np.ndarray


class KinematicTracker:
    """Per-node adaptive low-pass position filter and smoothed velocity/acceleration/jerk estimator."""

    def __init__(
        self,
        n_nodes: int,
        min_cutoff: float = 1.5,
        beta: float = 2.0,
        d_cutoff: float = 2.5,
        max_dt: float = 0.25,
        coast_max_s: float = 0.35,
        coast_decay_hz: float = 4.0,
    ) -> None:
        if n_nodes < 1:
            raise ValueError(f"n_nodes must be >= 1, got {n_nodes}")
        self.n_nodes = int(n_nodes)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.max_dt = float(max_dt)
        self.coast_max_s = max(0.0, float(coast_max_s))
        self.coast_decay_hz = max(1e-3, float(coast_decay_hz))
        self.reset()

    def reset(self) -> None:
        self._t: float | None = None
        self._seen = np.zeros(self.n_nodes, dtype=bool)
        self._last_seen_t = np.full(self.n_nodes, -np.inf, dtype=np.float64)
        self._x = np.zeros((self.n_nodes, 3), dtype=np.float64)
        self._v = np.zeros((self.n_nodes, 3), dtype=np.float64)
        self._a = np.zeros((self.n_nodes, 3), dtype=np.float64)
        self._j = np.zeros((self.n_nodes, 3), dtype=np.float64)

    def _rollout(self, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Damped kinematic prediction over dt >= 0 (bounded integral of exp(-gamma * s))."""
        if dt <= 0.0:
            return self._x.copy(), self._v.copy(), self._a.copy(), self._j.copy()
        gamma = self.coast_decay_hz
        decay = float(np.exp(-gamma * dt))
        dt_eff = (1.0 - decay) / gamma
        x_p = self._x + self._v * dt_eff + 0.5 * self._a * (dt_eff * dt_eff)
        v_p = self._v * decay
        a_p = self._a * decay
        j_p = self._j * decay
        return x_p, v_p, a_p, j_p

    def predict(self, t: float) -> KinematicState:
        """Predict pose graph state at time `t` between pose captures without altering anchor state."""
        t = float(t)
        if self._t is None:
            zeros = np.zeros((self.n_nodes, 3), dtype=np.float64)
            z1 = np.zeros(self.n_nodes, dtype=np.float64)
            return KinematicState(t=t, x=zeros, v=zeros.copy(), a=zeros.copy(), j=zeros.copy(), speed=z1, accel=z1.copy(), jerk=z1.copy(), ok=np.zeros(self.n_nodes, dtype=bool))
        dt = max(0.0, t - self._t)
        x_p, v_p, a_p, j_p = self._rollout(dt)
        alive = self._seen & ((t - self._last_seen_t) <= self.coast_max_s)
        x_out = np.where(alive[:, None], x_p, 0.0)
        v_out = np.where(alive[:, None], v_p, 0.0)
        a_out = np.where(alive[:, None], a_p, 0.0)
        j_out = np.where(alive[:, None], j_p, 0.0)
        return KinematicState(
            t=t,
            x=x_out,
            v=v_out,
            a=a_out,
            j=j_out,
            speed=np.linalg.norm(v_out, axis=-1),
            accel=np.linalg.norm(a_out, axis=-1),
            jerk=np.linalg.norm(j_out, axis=-1),
            ok=alive,
        )

    def update(self, t: float, X: np.ndarray, ok: np.ndarray) -> KinematicState:
        t = float(t)
        X_arr = np.asarray(X, dtype=np.float64)
        ok_arr = np.asarray(ok, dtype=bool)
        if X_arr.shape != (self.n_nodes, 3):
            raise ValueError(f"X must have shape ({self.n_nodes}, 3), got {X_arr.shape}")
        if ok_arr.shape != (self.n_nodes,):
            raise ValueError(f"ok must have shape ({self.n_nodes},), got {ok_arr.shape}")

        # Mask out unseen rows before arithmetic so NaNs in occluded nodes cannot propagate.
        X_safe = np.where(ok_arr[:, None], X_arr, 0.0)

        dt = None if self._t is None else (t - self._t)
        if dt is None or dt <= 0.0 or dt > self.max_dt:
            self._x = X_safe.copy()
            self._v.fill(0.0)
            self._a.fill(0.0)
            self._j.fill(0.0)
            self._seen = ok_arr.copy()
            self._last_seen_t = np.where(ok_arr, t, -np.inf)
            self._t = t
            return self._snapshot(t, ok_arr)

        cont = ok_arr & self._seen
        reseed = ok_arr & ~self._seen

        alpha_d = float(_smoothing_alpha(self.d_cutoff, dt))

        # One-Euro adaptive position smoothing for continuously tracked nodes.
        dx = (X_safe - self._x) / dt
        dx_hat = self._v + alpha_d * (dx - self._v)
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(dx_hat, axis=-1)
        alpha_x = _smoothing_alpha(cutoff, dt)
        x_cont = self._x + alpha_x[:, None] * (X_safe - self._x)

        v_raw = (x_cont - self._x) / dt
        v_cont = self._v + alpha_d * (v_raw - self._v)
        a_raw = (v_cont - self._v) / dt
        a_cont = self._a + alpha_d * (a_raw - self._a)
        j_raw = (a_cont - self._a) / dt
        j_cont = self._j + alpha_d * (j_raw - self._j)

        x_next = np.where(cont[:, None], x_cont, np.where(reseed[:, None], X_safe, 0.0))
        v_next = np.where(cont[:, None], v_cont, 0.0)
        a_next = np.where(cont[:, None], a_cont, 0.0)
        j_next = np.where(cont[:, None], j_cont, 0.0)

        self._x = x_next
        self._v = v_next
        self._a = a_next
        self._j = j_next
        self._last_seen_t = np.where(ok_arr, t, -np.inf)
        self._seen = ok_arr.copy()
        self._t = t
        return self._snapshot(t, ok_arr)

    def _snapshot(self, t: float, ok: np.ndarray) -> KinematicState:
        x = self._x.copy()
        v = self._v.copy()
        a = self._a.copy()
        j = self._j.copy()
        return KinematicState(
            t=t,
            x=x,
            v=v,
            a=a,
            j=j,
            speed=np.linalg.norm(v, axis=-1),
            accel=np.linalg.norm(a, axis=-1),
            jerk=np.linalg.norm(j, axis=-1),
            ok=ok.copy(),
        )


@dataclass
class PitchConfig:
    f_min: float = 110.0
    f_max: float = 880.0
    accel_ref: float = 4.0
    still_threshold: float = 0.08
    mode: str = "continuous"  # one of "continuous", "edo", "harmonic"
    edo_steps: int = 12  # K in 2^(1/K) equal division of the octave
    quant_strength: float = 0.0  # 0.0 = continuous, 1.0 = full snap to grid
    gravity_dir: tuple[float, float, float] = (0.0, -1.0, 0.0)  # unit downward vector
    gravity_bias: float = 0.6  # 0.0 = isotropic; >0 lifts opposing-gravity freq & energy
    height_anchor: float = 0.8  # 0.0 = all nodes share [f_min, f_max]; 1.0 = height-centered narrow bands
    node_span_oct: float = 0.75  # local per-node spectral width (octaves) at height_anchor = 1.0
    height_range: tuple[float, float] = (-1.0, 1.0)  # [h_low, h_high] along -gravity_dir


def node_frequency_bounds(
    positions: np.ndarray | None,
    cfg: PitchConfig,
    n_nodes: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-node (f_lo, f_hi) spectral windows centered by 3D height along -gravity_dir.

    Lower nodes (closer to ground along g_hat) receive lower frequency centers and narrower
    local windows so nodes stratify cleanly across the spectrum instead of colliding.
    When `cfg.height_anchor <= 0` or `positions is None`, returns global `(f_min, f_max)`.
    """
    f_min = max(float(cfg.f_min), 1e-6)
    f_max = max(float(cfg.f_max), f_min)
    if positions is None:
        n = int(n_nodes or 1)
        return np.full(n, f_min, dtype=np.float64), np.full(n, f_max, dtype=np.float64)

    pos = np.asarray(positions, dtype=np.float64)
    n = pos.shape[0]
    alpha = float(np.clip(cfg.height_anchor, 0.0, 1.0))
    if alpha <= 0.0 or f_max <= f_min * (1.0 + 1e-9):
        return np.full(n, f_min, dtype=np.float64), np.full(n, f_max, dtype=np.float64)

    g_vec = np.asarray(cfg.gravity_dir, dtype=np.float64)
    g_norm = float(np.linalg.norm(g_vec))
    up_hat = (-g_vec / g_norm) if g_norm > 1e-9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

    h = pos @ up_hat
    h_lo, h_hi = float(cfg.height_range[0]), float(cfg.height_range[1])
    z = np.clip((h - h_lo) / max(h_hi - h_lo, 1e-6), 0.0, 1.0)

    l_min = float(np.log2(f_min))
    l_max = float(np.log2(f_max))
    total_w = l_max - l_min
    target_w = min(total_w, max(0.05, float(cfg.node_span_oct)))
    local_w = (1.0 - alpha) * total_w + alpha * target_w
    half_w = 0.5 * local_w

    l_center = (l_min + half_w) + z * max(0.0, total_w - local_w)
    f_lo = np.power(2.0, l_center - half_w)
    f_hi = np.power(2.0, l_center + half_w)
    return f_lo.astype(np.float64), f_hi.astype(np.float64)


def quantize_frequency(freqs: np.ndarray, cfg: PitchConfig) -> np.ndarray:
    """Optionally snap frequencies to an EDO or harmonic grid, soft-blended in log-frequency space."""
    f = np.asarray(freqs, dtype=np.float64)
    if cfg.mode == "continuous" or cfg.quant_strength <= 0.0:
        return f.copy()

    strength = float(np.clip(cfg.quant_strength, 0.0, 1.0))
    f_min = max(float(cfg.f_min), 1e-6)
    f_safe = np.maximum(f, 1e-6)

    if cfg.mode == "edo":
        k = max(1, int(cfg.edo_steps))
        octaves = np.log2(f_safe / f_min)
        snapped = np.round(octaves * k) / k
        blended = (1.0 - strength) * octaves + strength * snapped
        return f_min * np.power(2.0, blended)

    if cfg.mode == "harmonic":
        harmonic_n = np.maximum(1.0, np.round(f_safe / f_min))
        target = harmonic_n * f_min
        log_blended = (1.0 - strength) * np.log(f_safe) + strength * np.log(target)
        return np.exp(log_blended)

    raise ValueError(f"Unknown pitch mode: {cfg.mode!r}")


def map_kinematics_to_voices(
    state: KinematicState,
    cfg: PitchConfig,
    active_nodes: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map per-node kinematic state to voice frequencies (Hz) and gains in [0, 1].

    When `cfg.gravity_bias > 0`, projects each node's acceleration onto `-gravity_dir`
    so opposing gravity (ascension / storing potential energy) shifts toward higher
    frequency and energy, while descending along gravity shifts toward lower frequency
    and softer energy. Horizontal motion (`a · g = 0`) is invariant.
    """
    n = state.accel.shape[0]
    active = np.asarray(state.ok, dtype=bool) & (state.accel > cfg.still_threshold)
    if active_nodes is not None:
        node_mask = np.zeros(n, dtype=bool)
        if len(active_nodes) > 0:
            node_mask[list(active_nodes)] = True
        active = active & node_mask

    u = np.maximum(0.0, state.accel - cfg.still_threshold) / max(float(cfg.accel_ref), 1e-6)
    s_base = np.clip(np.tanh(0.7 * u), 0.0, 1.0)
    g_base = np.tanh(u)

    gamma = float(np.clip(cfg.gravity_bias, 0.0, 1.0))
    if gamma > 0.0:
        g_vec = np.asarray(cfg.gravity_dir, dtype=np.float64)
        g_norm = float(np.linalg.norm(g_vec))
        if g_norm > 1e-9:
            up_hat = -g_vec / g_norm
            # Signed cosine of acceleration against gravity in [-1, +1]
            cos_up = np.clip((state.a @ up_hat) / np.maximum(state.accel, 1e-9), -1.0, 1.0)
            s = np.where(s_base > 0.0, np.power(np.maximum(s_base, 1e-12), np.exp(-gamma * cos_up)), 0.0)
            g_mod = np.clip(g_base * (1.0 + 0.35 * gamma * cos_up), 0.0, 1.0)
        else:
            s = s_base
            g_mod = g_base
    else:
        s = s_base
        g_mod = g_base

    gains = np.where(active, g_mod, 0.0).astype(np.float64)

    f_lo, f_hi = node_frequency_bounds(state.x, cfg, n_nodes=n)
    raw_freqs = f_lo * np.power(f_hi / f_lo, np.clip(s, 0.0, 1.0))
    freqs_hz = quantize_frequency(raw_freqs, cfg).astype(np.float64)
    return freqs_hz, gains
