"""Online IR -> RGB calibration from streaming keypoint pairs (WP7.6, camera fusion).

Two pieces, both driven by timestamped landmark samples (no frames):

* the time offset tau (IR stamp - RGB stamp of the same event), from a sliding-window
  cross-correlation of the two trajectories with an affine fit absorbing the mapping;
* the affine IR -> RGB map (6 dof, normalised image coords), by recursive least squares with
  forgetting, fed with offset-corrected pairs (the RGB track is interpolated at t_ir - tau).

Gating: a pair whose residual exceeds `k_out` robust sigmas is rejected; the estimator FREEZES
(no update, no forgetting, so nothing is lost) while the recent IR spread is too small to constrain
the map; a run of `jump_run` consecutive outliers flags a camera bump and re-opens the covariance.
`bias_floor` is the live RMS residual of accepted pairs, i.e. the part of the IR-RGB disagreement
that no per-camera weighting can remove.

Limits (documented on the benchmark page): one affine map is a plane-to-plane model, so a hand
moving in depth breaks it (parallax between the two lenses); and both cameras run the same
landmark model, so a shared error (e.g. a systematically misplaced wrist) is invisible to this
calibration by construction.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from kineticcomputing.interface import fuse_bench as fb


@dataclass
class OnlineParams:
    forget: float = 0.995  # RLS forgetting per accepted pair (about 1 / (1 - forget) pairs of memory)
    p0: float = 1e3  # initial covariance scale (weak prior toward identity)
    k_out: float = 4.0  # outlier gate in robust sigmas
    sigma_floor: float = 0.004  # normalised units: never gate tighter than this
    spread_min: float = 0.01  # min std of recent IR points (normalised) to count as excited
    spread_win: float = 1.5  # s
    jump_run: int = 15  # consecutive outliers that flag a camera shift
    off_win: float = 4.0  # s, offset window
    off_every: float = 0.5  # s between offset updates
    off_span: float = 0.3  # s
    off_step: float = 0.005  # s
    off_vel: float = 0.3  # min RMS speed of the RGB track (normalised units/s) in the window to estimate the offset
    off_alpha: float = 0.2  # EMA on the offset
    max_gap: float = fb.MAX_GAP


@dataclass
class OnlineCal:
    p: OnlineParams = field(default_factory=OnlineParams)

    def __post_init__(self):
        self.theta = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])  # [x y 1] @ theta -> RGB xy
        self.P = np.eye(3) * self.p.p0
        self.tau = 0.0
        self.tau_locked = False
        self.sigma = 0.02
        self.floor2 = None  # EWMA of squared residual
        self.n_acc = self.n_rej = self.run = 0
        self.frozen = True
        self.jumps: list[float] = []
        self._rgb: deque = deque()
        self._ir: deque = deque()
        self._pend: deque = deque()
        self._recent: deque = deque()
        self._last_off = -np.inf
        self.log: list[tuple] = []  # (t, tau, bias_floor, frozen, n_acc) per accepted pair, for replay analysis

    @property
    def bias_floor(self):
        return float("nan") if self.floor2 is None else float(np.sqrt(self.floor2))

    def map(self, xy):
        xy = np.atleast_2d(xy)
        return np.c_[xy, np.ones(len(xy))] @ self.theta

    def push(self, cam, t, pts, score=1.0):
        """Feed one detection (pts: K x 2 normalised, or None for a dropout)."""
        if pts is None:
            return
        pts = np.atleast_2d(np.asarray(pts, float))
        if np.isnan(pts).all():  # NaN rows are nodes missing in this frame
            return
        if cam == "rgb":
            self._rgb.append((t, pts))
            while self._rgb and self._rgb[0][0] < t - 2 * self.p.off_win:
                self._rgb.popleft()
            self._resolve(t)
            self._maybe_offset(t)
        else:
            self._ir.append((t, pts))
            while self._ir and self._ir[0][0] < t - 2 * self.p.off_win:
                self._ir.popleft()
            self._pend.append((t, pts))

    def _rgb_at(self, tq):
        r = self._rgb
        if len(r) < 2 or tq < r[0][0] or tq > r[-1][0]:
            return None
        ts = np.fromiter((x[0] for x in r), float, len(r))
        i = int(np.clip(np.searchsorted(ts, tq), 1, len(ts) - 1))
        (t0, a), (t1, b) = r[i - 1], r[i]
        if t1 - t0 > self.p.max_gap or a.shape != b.shape:
            return None
        w = (tq - t0) / max(t1 - t0, 1e-9)
        return (1 - w) * a + w * b

    def _resolve(self, t_rgb):
        while self._pend and self._pend[0][0] - self.tau <= t_rgb:
            t, pts = self._pend.popleft()
            ref = self._rgb_at(t - self.tau)
            if ref is not None and ref.shape == pts.shape:
                ok = np.isfinite(pts).all(1) & np.isfinite(ref).all(1)
                if ok.any():
                    self._update(t, pts[ok], ref[ok])

    def _update(self, t, src, dst):
        p = self.p
        self._recent.append((t, src.mean(0)))
        while self._recent and self._recent[0][0] < t - p.spread_win:
            self._recent.popleft()
        c = np.array([x[1] for x in self._recent])
        self.frozen = len(c) < 5 or float(np.sqrt(c.var(0).sum())) < p.spread_min
        X = np.c_[src, np.ones(len(src))]
        res = dst - X @ self.theta
        r = float(np.sqrt(np.mean(np.sum(res**2, 1))))
        gate = max(p.k_out * self.sigma, p.sigma_floor * p.k_out)
        if self.n_acc >= 10 and self.tau_locked and r > gate:
            self.n_rej += 1
            self.run += 1
            if self.run == p.jump_run:  # persistent disagreement: the geometry changed
                self.jumps.append(t)
                self.P = np.eye(3) * p.p0
                self.sigma = max(self.sigma, r)
                self.n_acc = 0
            return
        self.run = 0
        if self.frozen and self.n_acc >= 10:
            self.log.append((t, self.tau, self.bias_floor, True, self.n_acc))
            return
        for x, y in zip(X, dst):  # one RLS step per keypoint, shared regressor covariance
            Px = self.P @ x
            k = Px / (p.forget + x @ Px)
            self.theta = self.theta + np.outer(k, y - x @ self.theta)
            self.P = (self.P - np.outer(k, Px)) / p.forget
        self.n_acc += 1
        r2 = r * r
        self.floor2 = r2 if self.floor2 is None else 0.98 * self.floor2 + 0.02 * r2
        self.sigma = 0.98 * self.sigma + 0.02 * max(r, p.sigma_floor) * 1.25
        self.log.append((t, self.tau, self.bias_floor, False, self.n_acc))

    def _maybe_offset(self, t):
        p = self.p
        if t - self._last_off < p.off_every:
            return
        self._last_off = t
        rg = [(a, np.nanmean(b, 0)) for a, b in self._rgb if a > t - p.off_win]
        ir = [(a, np.nanmean(b, 0)) for a, b in self._ir if a > t - p.off_win - p.off_span]
        if len(rg) < 30 or len(ir) < 20:
            return
        t1, x1 = (np.array(v) for v in zip(*rg))
        t2, x2 = (np.array(v) for v in zip(*ir))
        grid = np.arange(t - p.off_win + p.off_span, t - p.off_span, 0.02)
        if len(grid) < 50:
            return
        ones = np.ones(len(t1))
        a, _ = fb.interp(t1, x1, ones, grid, p.max_gap)
        va = np.diff(a, axis=0) / np.diff(grid)[:, None]
        if np.sqrt(np.nanmean(np.sum(va**2, 1))) < p.off_vel:  # too still: the offset is not observable
            return
        taus = np.arange(-p.off_span, p.off_span + 1e-9, p.off_step)
        errs = np.full(len(taus), np.inf)
        for i, tau in enumerate(taus):
            b, _ = fb.interp(t2 - tau, x2, np.ones(len(t2)), grid, p.max_gap)
            ok = ~np.isnan(a[:, 0]) & ~np.isnan(b[:, 0])
            if ok.sum() < 30:
                continue
            A = np.c_[b[ok], np.ones(ok.sum())]  # affine fit absorbs the camera map
            coef, *_ = np.linalg.lstsq(A, a[ok], rcond=None)
            errs[i] = float(np.mean((A @ coef - a[ok]) ** 2))
        k = int(np.argmin(errs))
        if not np.isfinite(errs[k]) or k in (0, len(taus) - 1):
            return
        den = errs[k - 1] - 2 * errs[k] + errs[k + 1]
        est = taus[k] + (0.5 * p.off_step * (errs[k - 1] - errs[k + 1]) / den if den > 0 else 0.0)
        al = 1.0 if not self.tau_locked else p.off_alpha
        self.tau += al * (est - self.tau)
        self.tau_locked = True


def replay(rows, params: OnlineParams | None = None, use="wrist"):
    """Feed a fuse-bench-v1 recording (time ordered) through OnlineCal; returns it."""
    cal = OnlineCal(params or OnlineParams())
    for r in sorted(rows, key=lambda x: x["t"]):
        pts = None
        if r["wrist"] is not None:
            pts = [r["wrist"]]
            if use == "tips" and r.get("img21"):
                pts += [r["img21"][i] for i in (4, 8, 12, 16, 20)]
        cal.push(r["cam"], r["t"], pts, r.get("score") or 0.0)
    return cal


def gap_to_batch(cal: OnlineCal, M, width_px, region=((0.2, 0.2), (0.8, 0.8)), n=7):
    """RMS (px) between the online map and a batch 2x3 similarity M (applied in px) over a grid of IR positions."""
    g = np.linspace(0, 1, n)
    xy = np.array([[region[0][0] + a * (region[1][0] - region[0][0]), region[0][1] + b * (region[1][1] - region[0][1])] for a in g for b in g])
    online = cal.map(xy) * width_px
    batch = fb.apply_map("similarity", M, xy * width_px)
    return float(np.sqrt(np.mean(np.sum((online - batch) ** 2, 1))))


def convergence_time(cal: OnlineCal, tol_ms=10.0, t0=None):
    """First time the offset estimate stays within tol of its final value (s from the start of the log)."""
    if not cal.log:
        return float("nan")
    t = np.array([x[0] for x in cal.log])
    tau = np.array([x[1] for x in cal.log])
    bad = np.where(np.abs(tau - cal.tau) > tol_ms / 1000)[0]
    k = 0 if len(bad) == 0 else bad[-1] + 1
    return float(t[min(k, len(t) - 1)] - (t0 if t0 is not None else t[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recording")
    ap.add_argument("--tips", action="store_true", help="use wrist + fingertips")
    a = ap.parse_args()
    head, rows = fb.load(a.recording)
    cal = replay(rows, use="tips" if a.tips else "wrist")
    w = head["cameras"]["rgb"]["width_px"]
    print(f"offset {cal.tau * 1000:.1f} ms  bias floor {cal.bias_floor * w:.1f} px  accepted {cal.n_acc}  rejected {cal.n_rej}  jumps {len(cal.jumps)}")
    print("theta", np.round(cal.theta, 4).tolist())
    tau, _ = fb.estimate_offset(rows)
    src, dst = fb.pairs(rows, tau, tuple(f"calib{i}" for i in range(5)), w)
    M = fb.fit_maps(src, dst)["similarity"]
    print(f"batch offset {tau * 1000:.1f} ms; gap to batch similarity {gap_to_batch(cal, M, w):.1f} px")
    print(f"offset converged (±10 ms) after {convergence_time(cal, t0=min(r['t'] for r in rows)):.1f} s")


if __name__ == "__main__":
    main()
