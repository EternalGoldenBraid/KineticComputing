"""Live IR -> RGB calibration for the camera blend (WP7.6). Numpy only; wraps online_cal.OnlineCal.

    om = OnlineMapping()
    # per app frame, positions in normalised image coords, (K, 2) for K nodes (wrist + fingertips):
    om.update(t, x_ir, x_rgb, ok_ir, ok_rgb, conf=(c_ir, c_rgb))
    x_ir_in_rgb = om.mapping(x_ir)          # fuse.Mapping; identity until converged
    om.status                               # converged / frozen / bias floor / jump / offset
    d = Delay(om.status.offset_s)           # align the streams before blending (see below)

Contract for `update`: pass ok_* = False for a camera that has no NEW detection this frame (a dropout
or a repeated stale frame). Repeating a stale position would be read as a fresh sample and bias the fit.
`t` is the camera's capture stamp on one common clock (not the arrival time), the same for both cameras.

What it can and cannot see:
* Planar: the map is one affine plane-to-plane transform. A hand moving in depth shows parallax
  between the two lenses that no single plane map follows, so the residual grows with depth range;
  the calibration then reflects where the hand spends its time. Keep the working distance steady
  (a hand held close to the camera) or fit per depth band.
* Shared model: both cameras run the same landmark model, so an error the two share (a consistently
  misplaced wrist, a wrong finger) is identical in both views and invisible to this calibration, and
  to the residual. A small bias floor means the cameras agree, not that either is right.
* Offset: observable only while the hand moves; `status.offset_ready` says whether it was estimated.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from kineticcomputing.interface.fuse import Mapping
from kineticcomputing.interface.online_cal import OnlineCal, OnlineParams


@dataclass(frozen=True)
class Status:
    converged: bool
    frozen: bool  # low excitation (hand still): the map is held, not forgotten
    bias_floor: float  # live RMS residual of accepted pairs, normalised image-width units
    jump: bool  # persistent disagreement since the last convergence: a camera was probably bumped
    offset_s: float  # IR stamp minus RGB stamp of the same event
    offset_ready: bool
    n_pairs: int
    n_rejected: int


class OnlineMapping:
    def __init__(self, kind: str = "similarity", params: OnlineParams | None = None, min_pairs: int = 60, min_conf: float = 0.0):
        if kind != "similarity":  # the live map is affine (stored as a 2x3); a homography needs more excitation than a hand gives
            raise ValueError("only the similarity/affine kind is estimated online")
        self.cal = OnlineCal(params or OnlineParams())
        self.min_pairs = min_pairs
        self.min_conf = min_conf
        self._ever = False
        self._jump_clear_at = 0

    def update(self, t, x_ir, x_rgb, ok_ir, ok_rgb, conf=None):
        """Feed one frame. conf: None, a scalar, or (conf_ir, conf_rgb); a camera below `min_conf` is ignored this frame."""
        c_ir, c_rgb = (conf if isinstance(conf, (tuple, list)) else (conf, conf))
        for cam, x, ok, c in (("rgb", x_rgb, ok_rgb, c_rgb), ("ir", x_ir, ok_ir, c_ir)):
            x = np.array(np.atleast_2d(x), float)
            ok = np.broadcast_to(np.asarray(ok, bool), x.shape[:1]) & np.isfinite(x).all(1)
            if c is not None and float(np.mean(c)) < self.min_conf:
                ok = ok & False
            x[~ok] = np.nan
            self.cal.push(cam, t, x if ok.any() else None)

    @property
    def converged(self):
        self._ever = self._ever or (self.cal.n_acc >= self.min_pairs and self.cal.tau_locked)
        return self._ever  # sticky: after a jump the map keeps adapting (covariance re-opened) rather than reverting to identity

    @property
    def mapping(self) -> Mapping:
        return Mapping(self.cal.theta.T.copy()) if self.converged else Mapping()

    @property
    def status(self) -> Status:
        c = self.cal
        return Status(self.converged, c.frozen, c.bias_floor, len(c.jumps) > self._jump_clear_at, c.tau, c.tau_locked, c.n_acc, c.n_rej)

    def clear_jump(self):
        """Acknowledge a jump flag (e.g. once the UI has shown it)."""
        self._jump_clear_at = len(self.cal.jumps)


class Delay:
    """Time-aligns one stream to another: push samples with their stamps, read the value as of t - delay.

    Delay the camera whose stamp runs EARLY: with offset tau = IR stamp - RGB stamp, tau > 0 means RGB
    shows an event tau before IR does, so read RGB with Delay(tau) and IR with none (tau < 0: the reverse).
    Linear interpolation between the two neighbouring samples; None if they are more than `max_gap` apart.
    """

    def __init__(self, delay_s: float = 0.0, max_gap: float = 0.15, keep_s: float = 2.0):
        self.delay, self.max_gap, self.keep = delay_s, max_gap, keep_s
        self._buf: deque = deque()

    def push(self, t, x):
        self._buf.append((t, np.asarray(x, float)))
        while self._buf and self._buf[0][0] < t - self.keep:
            self._buf.popleft()

    def at(self, t):
        """Interpolated value at t - delay, or None (not buffered yet / gap / NaN)."""
        tq = t - self.delay
        b = self._buf
        if len(b) < 2 or tq < b[0][0] or tq > b[-1][0]:
            return None
        ts = [x[0] for x in b]
        i = int(np.clip(np.searchsorted(ts, tq), 1, len(ts) - 1))
        (t0, a), (t1, c) = b[i - 1], b[i]
        if t1 - t0 > self.max_gap:
            return None
        out = (1 - (tq - t0) / max(t1 - t0, 1e-9)) * a + ((tq - t0) / max(t1 - t0, 1e-9)) * c
        return None if np.isnan(out).any() else out
