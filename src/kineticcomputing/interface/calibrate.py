"""Stillness calibration (WP7.17 stage 1): fit the velocity deadband and One-Euro cutoff of `Flux` to the noise of a still body.

While the person holds still, every node velocity is detector noise, so the idle field should be zero. `Calibration`
records node positions in memory only (never frames, never to disk) for a few seconds after a countdown. `fit` then
 1. estimates the per-node velocity noise sigma_v (finite differences of consecutive frames, per axis, root mean square);
 2. picks the One-Euro cutoff `rest_filter_hz` in closed form so the filtered velocity noise is about `target`: for a first-order
    low-pass with smoothing factor a = dt / (dt + tau) the noise variance falls by a / (2 - a);
 3. runs the real filter over the recording and sets the deadband to `k` times the filtered noise (the robust upper
    quantile over nodes), clamped so it never exceeds `max_dead * v_full`;
 4. replays the recording through a fresh `Flux` with the old and the new values and reports the idle field energy.
Nodes come from the slot state, so a selection (7.16) and several slots (7.15) are handled by the presence mask.
"""

import math
import warnings
from dataclasses import dataclass, field

import numpy as np

from .controlmode import Flux
from .filters import OneEuro

K_DEAD = 3.0  # deadband = K_DEAD * filtered speed noise
TARGET = 0.01  # wanted filtered velocity noise per axis (shoulder widths / s): the old default deadband / 3
FC_RANGE = (0.5, 8.0)  # Hz: below 0.5 the lag is over 0.3 s
MAX_DEAD = 0.5  # of v_full: a deadband above this makes the interface insensitive
WARMUP = 0.5  # s ignored when measuring idle energy (filter and field spin-up)


@dataclass
class Fit:
    sigma_v: np.ndarray  # per node, flattened over slots (NaN where never measured)
    rest_deadband: float
    rest_filter_hz: float
    filter_opening: float
    energy_before: float
    energy_after: float
    frames: int
    seconds: float
    sigma_f: float = 0.0
    note: str = ""

    def summary(self) -> str:
        sig = np.nanmedian(self.sigma_v)  # per axis
        return (f"calibrated from {self.seconds:.1f} s still: sigma_v {sig:.3f}/s -> rest_deadband {self.rest_deadband:.3f}, rest_filter_hz {self.rest_filter_hz:.2f} Hz, filter_opening {self.filter_opening:.2f}; "
                f"idle energy {self.energy_before:.2e} -> {self.energy_after:.2e}" + (f" ({self.note})" if self.note else ""))


def velocities(frames, min_vis: float = 0.5):
    """(T-1, S, N, 3) finite-difference velocities and the (T-1, S, N) mask where both frames carry the node."""
    t = np.array([f[0] for f in frames])
    X = np.stack([f[1] for f in frames])
    ok = np.stack([f[2] for f in frames]) >= min_vis
    dt = np.diff(t)[:, None, None, None]
    return np.diff(X, axis=0) / dt, ok[1:] & ok[:-1], t


def node_sigma(frames, min_vis: float = 0.5) -> np.ndarray:
    """Per-node velocity noise (root mean square over axes), flattened to (S*N,); NaN for nodes with fewer than 5 samples."""
    v, ok, _ = velocities(frames, min_vis)
    s = np.where(ok[..., None], v**2, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # nodes never seen are all-NaN
        out = np.sqrt(np.nanmean(s, axis=(0, 3)))  # (S, N)
    out[ok.sum(axis=0) < 5] = np.nan
    return out.reshape(-1)


def cutoff_for(sigma_v: float, dt: float, target: float = TARGET) -> float:
    """Closed form: the cutoff (Hz) whose first-order low-pass leaves `target` of white noise `sigma_v` (r = target^2 / sigma_v^2)."""
    r = (target / max(sigma_v, 1e-9)) ** 2
    if r >= 1.0:
        return FC_RANGE[1]
    a = 2.0 * r / (1.0 + r)
    return float(np.clip(a / (2.0 * math.pi * dt * (1.0 - a)), *FC_RANGE))


def _new_flux(base: Flux, rest_deadband: float, rest_filter_hz: float, filter_opening: float) -> Flux:
    f = Flux(push_gain=base.push_gain, rest_deadband=rest_deadband, v_full=base.v_full, smoothing=base.smoothing, inject=base.inject,
             reach=base.reach, inertia=base.inertia, damping=base.damping, restoring_pull=base.restoring_pull, wave_speed=base.wave_speed)
    for flt, ref in ((f.vel_filter, base.vel_filter), (f.node_filter, base.node_filter)):
        flt.min_cutoff, flt.beta, flt.d_cutoff = rest_filter_hz, filter_opening, ref.d_cutoff
    return f


def energy(f: Flux) -> float:
    """Energy density 0.5 |F|^2: mean over the grid."""
    return float(0.5 * np.mean(np.sum(f.grid**2, axis=-1)))


def idle_energy(frames, base: Flux, rest_deadband: float, rest_filter_hz: float, filter_opening: float, warmup: float = WARMUP) -> float:
    """Replay the recording through a fresh Flux with these values; mean field energy after the warm-up."""
    f, vals = _new_flux(base, rest_deadband, rest_filter_hz, filter_opening), []
    t0, last = frames[0][0], frames[0][0]
    for t, X, m in frames:
        f.observe(X, m, t)
        f.step(max(t - last, 1e-3))
        last = t
        if t - t0 >= warmup:
            vals.append(energy(f))
    return float(np.mean(vals)) if vals else 0.0


def filtered_noise(frames, rest_filter_hz: float, filter_opening: float, base: Flux, min_vis: float = 0.5):
    """(speed samples (K, nodes) after the warm-up, rms norm of the filter's velocity derivative) for these One-Euro settings."""
    v, ok, t = velocities(frames, min_vis)
    flt = OneEuro(rest_filter_hz, filter_opening, base.node_filter.d_cutoff)
    out, dx = [], []
    for k in range(len(v)):
        vf = flt(v[k], t[k + 1])
        if t[k + 1] - t[0] >= WARMUP:
            out.append(np.where(ok[k], np.linalg.norm(vf, axis=-1), np.nan).reshape(-1))
            dx.append(np.where(ok[k], np.sum(flt._dx**2, axis=-1), np.nan).reshape(-1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.array(out), float(np.sqrt(np.nanmean(dx))) if dx else 0.0


LAG_WEIGHT = 0.3  # loss = idle energy / start energy + LAG_WEIGHT * (lag / 0.1 s)^2 + DEAD_WEIGHT * (dead / v_full)^2
DEAD_WEIGHT = 0.3


def _soft_energy(sp: np.ndarray, dead: float, v_full: float) -> float:
    """Mean squared drive of filtered speeds `sp` with a smooth shrinkage (softplus) in place of the hard deadband."""
    w = 0.3 * dead
    r = w * np.logaddexp(0.0, (sp - dead) / w) / max(v_full - dead, 1e-6)
    return float(np.nanmean(np.minimum(r, 1.0) ** 2))


def refine(frames, base: Flux, start: tuple[float, float, float], min_vis: float = 0.5):
    """Stage 2: minimise energy + lag penalties over (rest_filter_hz, rest_deadband) from the closed-form start (cutoff, dead, filter_opening).

    The filtered speeds depend on the cutoff through the real One-Euro filter; the deadband enters through a smooth
    shrinkage. The lag term, 1 / (2 pi rest_filter_hz) in units of 0.1 s, and the deadband term stop the optimum from
    being 'filter everything'. `filter_opening` is re-capped for each cutoff as in the closed form. Nelder-Mead, no gradients needed.
    """
    from scipy.optimize import minimize

    fc0, dead0, _ = start
    lo, hi = np.log([0.3, 0.005]), np.log([FC_RANGE[1], MAX_DEAD * base.v_full])

    def speeds(fc):
        _, dx = filtered_noise(frames, fc, 0.0, base, min_vis)
        filter_opening = float(min(base.node_filter.beta, 0.25 * fc / dx)) if dx > 1e-9 else base.node_filter.beta
        return filter_opening, filtered_noise(frames, fc, filter_opening, base, min_vis)[0]

    e0 = max(_soft_energy(speeds(base.vel_filter.min_cutoff)[1], base.rest_deadband, base.v_full), 1e-12)

    def loss(z):
        fc, dead = np.exp(np.clip(z, lo, hi))
        lag = 1.0 / (2 * math.pi * fc) / 0.1
        return _soft_energy(speeds(fc)[1], dead, base.v_full) / e0 + LAG_WEIGHT * lag**2 + DEAD_WEIGHT * (dead / base.v_full) ** 2

    z = minimize(loss, np.log([fc0, dead0]), method="Nelder-Mead", options={"xatol": 0.02, "fatol": 1e-4, "maxiter": 80}).x
    fc, dead = np.exp(np.clip(z, lo, hi))
    return float(fc), float(dead), speeds(float(fc))[0]


def fit(frames, base: Flux, min_vis: float = 0.5, refine_: bool = True) -> Fit:
    """Closed-form fit of (rest_deadband, rest_filter_hz) from a still recording `frames` = [(t, X (S, N, 3), m (S, N)), ...]."""
    if len(frames) < 10:
        raise ValueError("too few frames: nobody was tracked during the recording")
    sig = node_sigma(frames, min_vis)
    if np.all(np.isnan(sig)):
        raise ValueError("no node was visible long enough")
    t = np.array([f[0] for f in frames])
    dt = float(np.median(np.diff(t)))
    axis_sigma = float(np.nanpercentile(sig, 75))  # per-axis noise of a typical-to-noisy node
    fc = cutoff_for(axis_sigma, dt)
    _, dx = filtered_noise(frames, fc, 0.0, base, min_vis)
    # the One-Euro cutoff is rest_filter_hz + filter_opening |dv/dt|, and dv/dt of noise is large: cap filter_opening so the noise alone raises the cutoff by at most a quarter
    filter_opening = float(min(base.node_filter.beta, 0.25 * fc / dx)) if dx > 1e-9 else base.node_filter.beta
    sp, _ = filtered_noise(frames, fc, filter_opening, base, min_vis)
    note = ""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_node = np.sqrt(np.nanmean(sp**2, axis=0) / 3.0)  # filtered noise per axis, per node
    sigma_f = float(np.nanpercentile(per_node, 75)) if np.isfinite(per_node).any() else 0.0
    dead = K_DEAD * sigma_f
    cap = MAX_DEAD * base.v_full
    if dead > cap:
        dead, note = cap, "deadband capped: very noisy, lag or sensitivity will suffer"
    dead = max(dead, 0.005)
    e_old = idle_energy(frames, base, base.rest_deadband, base.vel_filter.min_cutoff, base.node_filter.beta)
    e_new = idle_energy(frames, base, dead, fc, filter_opening)
    if refine_:
        cand = refine(frames, base, (fc, dead, filter_opening), min_vis)
        e_ref = idle_energy(frames, base, cand[1], cand[0], cand[2])
        if e_ref <= e_new:  # keep the refinement only if the replayed field really is quieter than the closed form
            (fc, dead, filter_opening), e_new = cand, e_ref
            note = (note + "; " if note else "") + "refined"
    return Fit(sig, dead, fc, filter_opening, e_old, e_new, len(frames), float(t[-1] - t[0]), sigma_f, note)


def apply(fit_: Fit, flux: Flux) -> None:
    flux.rest_deadband = fit_.rest_deadband
    for flt in (flux.vel_filter, flux.node_filter):
        flt.min_cutoff, flt.beta = fit_.rest_filter_hz, fit_.filter_opening


class Calibration:
    """Countdown, then record node positions in memory for `seconds`, then fit. Driven once per frame by `feed`."""

    def __init__(self, countdown: float = 3.0, seconds: float = 4.0):
        self.countdown, self.seconds = countdown, seconds
        self.phase, self.t0, self.frames, self.result, self.error = "idle", 0.0, [], None, ""
        self._seen = -1

    @property
    def active(self) -> bool:
        return self.phase in ("countdown", "record")

    def start(self, t: float) -> None:
        self.phase, self.t0, self.frames, self.result, self.error, self._seen = "countdown", t, [], None, "", -1

    def cancel(self) -> None:
        self.phase, self.frames = "idle", []

    def remaining(self, t: float) -> float:
        return max(0.0, (self.t0 + self.countdown - t) if self.phase == "countdown" else (self.t0 + self.countdown + self.seconds - t))

    def feed(self, t: float, st, flux: Flux):
        """Advance with the slot state `st` at time t; returns the Fit when it completes this call, else None."""
        if self.phase == "countdown" and t >= self.t0 + self.countdown:
            self.phase = "record"
        if self.phase == "record":
            if st.n_seen != self._seen:
                self._seen = st.n_seen
                self.frames.append((float(st.t), st.X.copy(), st.m.copy()))  # numbers only
            if t >= self.t0 + self.countdown + self.seconds:
                frames, self.frames = self.frames, []
                try:
                    self.result, self.phase = fit(frames, flux), "done"
                    if self.result.energy_after < self.result.energy_before:
                        apply(self.result, flux)
                    else:
                        self.result.note = "not applied: no improvement over the current values"
                    return self.result
                except ValueError as e:
                    self.error, self.phase = str(e), "failed"
        return None
