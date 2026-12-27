"""WP7.25 visual proof of the calibration (landmarks and numbers only, no frames): unprojection, uncertainty, ground truth, bone lengths.

Pure functions and small state classes, drawn by the calibration screen and the in-app pane (`ProofPanel.draw`). Built on `camgeom.CameraPose`
(world -> camera) only, so it does not wait for `Fuser3D` or Cairn's report API; `Posterior3D` is used for the uncertainty when it is given.

  unproject(pose, pts, size)        rays (origin, directions) through observed landmarks (normalised image coordinates)
  unprojection_view(...)            scene lines: camera rays, the triangulated points, and ray-to-point distance lines (the unprojection error)
  ellipsoid_segments(mean, cov)     three great ellipses per node, drawn as scene lines
  triangulation_cov(poses, X, ok)   hypothesis: covariance of each triangulated point from `sigma_px` pixel noise; excludes calibration error
  UncertaintyTrack                  depth_sd and covariance trace over time, and the first value to compare with
  BoneStats                         per-bone length mean/sd over time (constant if the triangulation and scale are right)
  baseline_report(...)              entered vs estimated baseline length and direction between two cameras
"""

from __future__ import annotations

from collections import deque

import numpy as np

from . import theme as T
from .graph import HAND21

WARNING = "covariance covers detection noise only, not calibration error"
VIEWS = ("projection", "unprojection", "both")
BONES = tuple(HAND21.edges)


def unproject(pose, pts, size):
    """(origin (3,), dirs (N, 3)): world-frame unit rays through normalised image points `pts` (N, 2) for a camera of pixel `size`
    (`fuse3d.unproject` on the pixels)."""
    from .fuse3d import unproject as _unproject

    return _unproject(pose, np.asarray(pts, float) * np.asarray(size, float))


def ray_point_distance(origin, dirs, X):
    """(distance (N,), foot points (N, 3)): from each 3D point to its own ray; the foot is the closest point on the ray (in front only)."""
    v = np.asarray(X, float) - origin
    s = np.maximum(np.einsum("ij,ij->i", v, dirs), 0.0)
    foot = origin + s[:, None] * dirs
    return np.linalg.norm(X - foot, axis=1), foot


def unprojection_view(poses: dict, sizes: dict, obs: dict, X, colours: dict, nodes=range(21)):
    """Scene lines for `draw_scene(rays=...)` and the per-camera unprojection error.
    poses/sizes/obs/colours are by tag (obs: tag -> (pts, ok)); X (N, 3) the triangulated points (NaN where missing).
    Returns (lines [(a, b, colour)], error {tag: mean distance of the points to that camera's rays, scene units})."""
    lines, err = [], {}
    good = ~np.isnan(X).any(1)
    for tag, (pts, ok) in obs.items():
        if tag not in poses:
            continue
        o, d = unproject(poses[tag], np.nan_to_num(pts), sizes[tag])
        use = np.array([k in nodes for k in range(len(X))]) & ok & good
        if not use.any():
            continue
        d = d[use]
        dist, foot = ray_point_distance(o, d, X[use])
        far = np.linalg.norm(X[use] - o, axis=1) * 1.15
        for k, e in enumerate(np.flatnonzero(use)):
            lines.append((o, o + d[k] * far[k], colours[tag]))
            lines.append((foot[k], X[e], T.CLAY))  # the miss: how far the ray passes from the triangulated point
        err[tag] = float(dist.mean())
    return lines, err


def ellipsoid_segments(mean, cov, colour, nsig=2.0, n=24):
    """Three ellipses (the principal planes of the covariance ellipsoid at `nsig` sigma) as [(a, b, colour)] line segments."""
    w, V = np.linalg.eigh(np.asarray(cov, float))
    ax = V * (nsig * np.sqrt(np.maximum(w, 0)))[None, :]
    a = np.linspace(0, 2 * np.pi, n + 1)
    out = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        ring = mean + np.outer(np.cos(a), ax[:, i]) + np.outer(np.sin(a), ax[:, j])
        out += [(ring[k], ring[k + 1], colour) for k in range(n)]
    return out


def triangulation_cov(poses, X, ok, sigma_px=1.0):
    """(N, 3, 3) covariance of each point `X` (N, 3) given the cameras `poses` that saw it (ok: (C, N)): (sum_c J_c^T J_c / sigma^2)^-1.
    NaN for points seen by fewer than two cameras. Detection noise only; the calibration error is not in it."""
    N = len(X)
    info = np.zeros((N, 3, 3))
    n = np.zeros(N, int)
    for c, p in enumerate(poses):
        Xc = X @ p.R.T + p.t
        z = np.where(np.abs(Xc[:, 2]) < 1e-9, 1e-9, Xc[:, 2])
        fx, fy = p.K[0, 0], p.K[1, 1]
        J = np.zeros((N, 2, 3))
        J[:, 0, 0], J[:, 0, 2] = fx / z, -fx * Xc[:, 0] / z**2
        J[:, 1, 1], J[:, 1, 2] = fy / z, -fy * Xc[:, 1] / z**2
        J = J @ p.R
        seen = ok[c] & (Xc[:, 2] > 0)
        info[seen] += np.einsum("nki,nkj->nij", J[seen], J[seen]) / sigma_px**2
        n += seen
    cov = np.full((N, 3, 3), np.nan)
    for i in np.flatnonzero(n >= 2):
        try:
            cov[i] = np.linalg.inv(info[i])
        except np.linalg.LinAlgError:
            pass
    return cov


class UncertaintyTrack:
    """Mean depth sd (along the reference camera's axis, `axis`) and mean covariance trace over time; `first` is the first finite value."""

    def __init__(self, n=300):
        self.depth, self.trace = deque(maxlen=n), deque(maxlen=n)
        self.first_depth = self.first_trace = np.nan

    def reset(self) -> None:
        """Forget the history (the unit of the numbers changed, e.g. a baseline set the metric scale)."""
        self.__init__(self.depth.maxlen)

    def add(self, cov, axis=(0.0, 0.0, 1.0)) -> None:
        cov = np.asarray(cov, float)
        good = ~np.isnan(cov).reshape(len(cov), -1).any(1)
        if not good.any():
            self.depth.append(np.nan); self.trace.append(np.nan)
            return
        a = np.asarray(axis, float)
        d = float(np.mean(np.sqrt(np.einsum("i,nij,j->n", a, cov[good], a))))
        tr = float(np.mean(np.trace(cov[good], axis1=-2, axis2=-1)))
        self.depth.append(d); self.trace.append(tr)
        if np.isnan(self.first_depth):
            self.first_depth, self.first_trace = d, tr

    def now(self) -> float:
        return next((v for v in reversed(self.depth) if np.isfinite(v)), np.nan)

    def trace_now(self) -> float:
        return next((v for v in reversed(self.trace) if np.isfinite(v)), np.nan)


class BoneStats:
    """The triangulated skeleton over time; per-bone length statistics come from `fuse3d.bone_stats` (cv = sd/mean, constant if right)."""

    def __init__(self, n=200, known_hand_length=None):
        self.hist = deque(maxlen=n)
        self.known = known_hand_length  # metres, wrist to middle fingertip; sets `scale` once the chain is seen
        self.chain = (0, 9, 10, 11, 12)  # wrist, middle mcp, pip, dip, tip

    def reset(self) -> None:
        self.hist.clear()

    def add(self, X) -> None:
        self.hist.append(np.asarray(X, float))

    def scale(self) -> float:
        """Metres per scene unit if a hand length is known and the middle-finger chain was triangulated, else 1."""
        if not self.known or not self.hist:
            return 1.0
        P = self.hist[-1][list(self.chain)]
        length = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
        return float(self.known / length) if np.isfinite(length) and length > 0 else 1.0

    def stats(self):
        """(mean (B,), sd (B,), cv (B,)) over the history (NaN where never seen)."""
        if not self.hist:
            e = np.full(len(BONES), np.nan)
            return e, e, e
        from .fuse3d import bone_stats

        rows = bone_stats(np.array(self.hist) * self.scale(), BONES)
        return tuple(np.array([r[k] for r in rows]) for k in ("mean", "sd", "cv"))


def baseline_report(poses: dict, ref: str, tag: str, entered=None, angle=None, unit_m=None):
    """Entered vs estimated baseline between camera `ref` and `tag`. Estimated length is in scene units unless `unit_m` (metres per unit) is
    given; the direction is the angle (deg) of the baseline in the reference camera's frame from its x axis (0 = side by side, 90 = along
    the optical axis). Returns a dict: length, angle, entered, entered_angle, length_err (m or ratio), angle_err (deg), metric (bool)."""
    pr, pt = poses[ref], poses[tag]
    v = (np.asarray(pt.centre) - np.asarray(pr.centre))
    length = float(np.linalg.norm(v))
    vr = np.asarray(pr.R) @ v / max(length, 1e-12)  # in the reference camera frame
    ang = float(np.degrees(np.arccos(np.clip(vr[0], -1, 1))))
    out = dict(length=length * (unit_m or 1.0), angle=ang, entered=entered, entered_angle=angle, metric=unit_m is not None,
               length_err=np.nan, angle_err=np.nan)
    if entered:
        out["length_err"] = (length * unit_m - entered) if unit_m else length / entered  # metres, else estimate per entered (scale needed)
    if angle is not None:
        out["angle_err"] = ang - angle
    return out


def err_colour(rel):
    """Colour for a relative error: sage under 10 %, amber under 25 %, clay above (hypothesis thresholds)."""
    return T.DIM if not np.isfinite(rel) else T.SAGE if abs(rel) < 0.10 else T.ACCENT if abs(rel) < 0.25 else T.CLAY


def run_checkerboard_intrinsics(device):
    """Entry point for a checkerboard intrinsics capture (not built yet); the calibrator will take the K and mark its source 'checkerboard'."""
    raise NotImplementedError("checkerboard intrinsics capture is not implemented yet; K comes from the spec FOV table or a guess")


def _line(pg, surf, rect, vals, col, lo=None, hi=None):
    a = np.array(list(vals), float)
    if len(a) < 2 or not np.isfinite(a).any():
        return
    lo = np.nanmin(a) if lo is None else lo
    hi = np.nanmax(a) if hi is None else hi
    span = (hi - lo) or 1.0
    xs = np.linspace(rect.x, rect.right, len(a))
    ys = rect.bottom - rect.h * (a - lo) / span
    ok = np.isfinite(ys)
    if ok.sum() > 1:
        pg.draw.lines(surf, col, False, list(zip(xs[ok], ys[ok])), 2)


def nice_ceiling(v: float, floor: float = 1.0) -> float:
    """The smallest 1-2-5 step value at or above `v` (at least `floor`), for an axis end."""
    v = max(float(v), floor)
    e = 10.0 ** np.floor(np.log10(v))
    return next(m * e for m in (1, 2, 5, 10) if m * e >= v - 1e-12)


class ReprojPlot:
    """Reprojection error (px) per camera over a fixed time window: bounded (`window` s and `maxlen` samples per camera), one line per camera.
    The error is the mean distance between each detected landmark and the reprojection of the fused 3D point; it is a consistency measure of
    the cameras with each other, not an accuracy against ground truth."""

    def __init__(self, window: float = 30.0, maxlen: int = 900):
        self.window, self.maxlen, self.data, self.order = float(window), maxlen, {}, []

    def add(self, tag, t: float, px: float) -> None:
        if tag not in self.data:
            self.data[tag] = deque(maxlen=self.maxlen)
            self.order.append(tag)
        d = self.data[tag]
        d.append((float(t), float(px)))
        while d and d[0][0] < t - self.window:
            d.popleft()

    def reset(self) -> None:
        self.data, self.order = {}, []

    def latest(self) -> float:
        return max((d[-1][0] for d in self.data.values() if d), default=np.nan)

    def ymax(self) -> float:
        v = [p for d in self.data.values() for _, p in d if np.isfinite(p)]
        return nice_ceiling(max(v) if v else 1.0)

    def draw(self, pg, surf, rect, font, colours=None) -> None:
        """Axes in px (y, 0 to a 1-2-5 ceiling) and seconds before now (x, -window to now); the legend shows each camera's latest value."""
        rect = pg.Rect(rect)
        colours = colours or (T.ACCENT, T.SAGE, T.GOLD, T.CLAY, T.MIST, T.BERRY)
        lab = font.size("00.0")[0] + 6
        legend_h = 20  # the top y label (centred on the line) must not touch the legend
        plot = pg.Rect(rect.x + lab, rect.y + legend_h, rect.w - lab - 4, rect.h - legend_h - 30)
        if plot.w < 20 or plot.h < 12:
            return
        pg.draw.rect(surf, T.BG, plot)
        pg.draw.rect(surf, T.BARK, plot, 1)
        top, now = self.ymax(), self.latest()
        for frac in (0.0, 0.5, 1.0):
            yy = plot.bottom - int(frac * plot.h)
            pg.draw.line(surf, T.BARK, (plot.x, yy), (plot.right, yy), 1)
            txt = font.render(f"{frac * top:g}", True, T.DIM)
            surf.blit(txt, (plot.x - txt.get_width() - 3, min(max(yy - 6, rect.y), plot.bottom - 10)))
        for k, frac in enumerate((0.0, 0.5, 1.0)):
            xx = plot.x + int(frac * plot.w)
            txt = font.render("now" if frac == 1.0 else f"-{(1 - frac) * self.window:g} s", True, T.DIM)
            surf.blit(txt, (min(max(xx - txt.get_width() // 2, plot.x), plot.right - txt.get_width()), plot.bottom + 3))
        surf.blit(font.render("seconds ago", True, T.DIM), (plot.centerx - font.size("seconds ago")[0] // 2, plot.bottom + 15))
        x = rect.x + 2
        prev = surf.get_clip()
        for k, tag in enumerate(self.order):
            col, d = colours[k % len(colours)], self.data[tag]
            pts = [(plot.x + (1 + (t - now) / self.window) * plot.w, plot.bottom - min(p / top, 1.0) * plot.h) for t, p in d if np.isfinite(p) and t >= now - self.window]
            surf.set_clip(plot.clip(prev))
            if len(pts) > 1:
                pg.draw.lines(surf, col, False, pts, 2)
            surf.set_clip(prev)
            last = next((p for _, p in reversed(d) if np.isfinite(p)), None)
            txt = font.render(f"{tag} {'-' if last is None else f'{last:.1f}'} px", True, col)
            if x + txt.get_width() > rect.right:
                break
            surf.blit(txt, (x, rect.y))
            x += txt.get_width() + 12


class ProofPanel:
    """State and drawing of the proof panel: uncertainty timeline, baseline ground truth, bone consistency, K sources, unprojection errors."""

    def __init__(self):
        self.view = "both"
        self.unc, self.bones, self.reproj = UncertaintyTrack(), BoneStats(), ReprojPlot()
        self.baseline_in = None  # (tag, metres, angle or None) entered by the user
        self.unproj_err, self.k_source, self.unit_m = {}, {}, None
        self.truth = {}  # tag -> OnlineCalibrator.ground_truth_check() row for the entered baseline

    def cycle_view(self) -> str:
        self.view = VIEWS[(VIEWS.index(self.view) + 1) % 3]
        return self.view

    def draw(self, pg, surf, rect, font, poses=None, ref=None) -> None:
        rect = pg.Rect(rect)
        pg.draw.rect(surf, T.PANEL, rect)
        pg.draw.rect(surf, T.BARK, rect, 1)
        x, y, w = rect.x + 8, rect.y + 6, rect.w - 16
        prev = surf.get_clip()
        surf.set_clip(rect)

        def say(txt, col=T.TEXT):
            nonlocal y
            line = ""
            for word in txt.split(" "):
                if line and font.size(line + " " + word)[0] > w:
                    surf.blit(font.render(line, True, col), (x, y))
                    y += 16
                    line = word
                else:
                    line = (line + " " + word) if line else word
            surf.blit(font.render(line, True, col), (x, y))
            y += 17

        say(f"proof   view: {self.view} (U cycles)")
        d0, dn = self.unc.first_depth, self.unc.now()
        say(f"depth sd  start {'-' if np.isnan(d0) else f'{d0:.3f}'} -> now {'-' if np.isnan(dn) else f'{dn:.3f}'}   cov trace {self.unc.first_trace:.2g} -> {self.unc.trace_now():.2g}", T.TEXT)
        _line(pg, surf, pg.Rect(x, y, w, 24), self.unc.depth, T.SAGE)
        y += 28
        _h = min(96, rect.bottom - y - 130)  # what is left for the plot once the lines and the bone bars below have their room
        if self.reproj.order and _h >= 70:
            say("reprojection error per camera (px, mean over landmarks)", T.TEXT)
            self.reproj.draw(pg, surf, pg.Rect(x, y, w, _h), font)
            y += _h + 4
        say(WARNING, T.CLAY)
        if self.unproj_err:
            say("unprojection error  " + "  ".join(f"{k} {v:.3f}" for k, v in self.unproj_err.items()), T.DIM)
        if self.k_source:
            say("K source  " + "  ".join(f"{k}: {v}" for k, v in self.k_source.items()), T.DIM)
        if self.baseline_in and poses:
            tag, m, ang = self.baseline_in
            if tag in poses and ref in poses and tag != ref:
                r = baseline_report(poses, ref, tag, m, ang, self.unit_m)
                rel = (r["length_err"] / m) if self.unit_m else (r["length_err"] - 1.0)
                unit = "m" if self.unit_m else "u"
                say(f"baseline {ref}-{tag}: entered {m:.2f} m" + (f" at {ang:.0f} deg" if ang is not None else "")
                    + f"   estimated {r['length']:.3f} {unit} at {r['angle']:.0f} deg", err_colour(rel))
                say(("error " + (f"{r['length_err']:+.3f} m" if self.unit_m else f"x{r['length_err']:.2f} (scale needed {1 / r['length_err']:.2f} m/u)"))
                    + ("" if not np.isfinite(r["angle_err"]) else f"   direction {r['angle_err']:+.1f} deg"), err_colour(rel))
            row = self.truth.get(tag)
            if row:
                f = lambda v, u: "-" if v is None else f"{v:{u}}"
                say(f"calibrator check: direction {f(row.get('direction_err_deg'), '.1f')} deg, baseline {f(None if row.get('baseline_err') is None else 100 * row['baseline_err'], '+.0f')} % (scale from {row.get('scale_from') or 'the entry itself'})", T.DIM)
        elif poses and len(poses) > 1:
            say("baseline ground truth: press B, then 'tag metres [deg]'", T.DIM)
        m, s, cv = self.bones.stats()
        say(f"bone lengths (cv = sd/mean, constant if correct): median cv {np.nanmedian(cv) if np.isfinite(cv).any() else float('nan'):.2f}"
            + ("" if not self.bones.known else f"   scale {self.bones.scale():.3f} m/u from {self.bones.known:.3f} m hand"), T.TEXT)
        bh = max(rect.bottom - y - 6, 20)
        for k in range(len(BONES)):
            if not np.isfinite(cv[k]):
                continue
            bw = max(w // len(BONES) - 2, 2)
            h = int(min(cv[k] / 0.3, 1.0) * bh)  # full bar = 30 % variation
            col = T.SAGE if cv[k] < 0.05 else T.ACCENT if cv[k] < 0.15 else T.CLAY
            pg.draw.rect(surf, col, (x + k * (bw + 2), y + bh - h, bw, max(h, 1)))
        surf.set_clip(prev)
