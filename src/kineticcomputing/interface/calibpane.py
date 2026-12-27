"""WP7.25: the calibration and fusion view as a pane for the app (pure draw into a rect, no event loop, landmarks and numbers only).

    pane = CalibPane(devices, calibrator)       # CameraSelect + tracker health + triangulation, the app owns the lifetime
    pane.feed(t, {tag: Obs(pts (N, 2) normalised, ok (N,), conf, latency_ms)})     # per paired frame set, from `Pairer`
    pane.draw(pg, surf, rect, font)             # scene on top; per camera: tracker graph with residuals, and rolling strips

The scene shows frustums at the calibrated poses, the fused 3D skeleton (multi-view DLT of the calibrated cameras, or a `Posterior3D`
given to `draw` with .mean (N, 3) and optional .depth_sd (N,)), and the rays from each camera to a few observed landmarks. The tracker
graph draws each camera's detected skeleton as nodes and edges with the reprojection of the fused 3D point as a residual line."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from . import theme as T
from .calibview import CameraSelect, _get, FEED_RECTS, draw_feed, draw_scene, pose_of
from .calibproof import ProofPanel, ellipsoid_segments, triangulation_cov, unprojection_view
from .graph import HAND21

RAY_NODES = (0, 4, 8, 12, 16, 20)  # wrist and fingertips
HIST = 150  # samples kept per strip (about 5 s at 30 Hz)
STRIPS = ("reproj px", "detected", "nodes seen", "jitter /s", "latency ms")


@dataclass
class Obs:
    pts: np.ndarray  # (N, 2) normalised image coordinates; NaN rows allowed
    ok: np.ndarray  # (N,) bool
    conf: float = 1.0
    latency_ms: float = 0.0


def triangulate_dlt(poses, pts_px, ok) -> np.ndarray:
    """(N, 3) points from >= 2 views by linear least squares; NaN where fewer than two views see a node. poses: CameraPose list, pts_px: (V, N, 2), ok: (V, N)."""
    V, N = ok.shape
    out = np.full((N, 3), np.nan)
    for n in range(N):
        rows = []
        for v in range(V):
            if ok[v, n] and np.isfinite(pts_px[v, n]).all():
                P = poses[v].K @ poses[v].P
                rows += [pts_px[v, n, 0] * P[2] - P[0], pts_px[v, n, 1] * P[2] - P[1]]
        if len(rows) >= 4:
            X = np.linalg.svd(np.array(rows))[2][-1]
            if abs(X[3]) > 1e-12:
                out[n] = X[:3] / X[3]
    return out


class Health:
    """Rolling tracker health per camera: reprojection error, detection, nodes seen, jitter (mean node speed) and latency."""

    def __init__(self):
        self.h = {}
        self.prev = {}

    def update(self, tag, t, o: Obs | None, reproj: float = np.nan):
        d = self.h.setdefault(tag, {k: deque(maxlen=HIST) for k in STRIPS})
        seen = 0 if o is None else int(np.sum(o.ok))
        jit = np.nan
        if o is not None and tag in self.prev and t > self.prev[tag][0]:
            both = o.ok & self.prev[tag][2]
            if both.any():
                jit = float(np.mean(np.linalg.norm(o.pts[both] - self.prev[tag][1][both], axis=1)) / (t - self.prev[tag][0]))
        if o is not None:
            self.prev[tag] = (t, o.pts, o.ok)
        for k, v in zip(STRIPS, (reproj, float(seen > 0), seen, jit, np.nan if o is None else o.latency_ms)):
            d[k].append(v)

    def summary(self, tag) -> dict:
        d = self.h.get(tag, {})
        return {k: (float(np.nanmean(v)) if len(v) and not np.all(np.isnan(v)) else float("nan")) for k, v in d.items()}


class CalibPane:
    def __init__(self, devices, calibrator, cal_dir="data/calibration", sel=None):
        self.sel = sel or CameraSelect(devices, calibrator, cal_dir=cal_dir)  # `sel`: share the camera screen's state (the screen computes its views with a pane)
        self.health, self.obs, self.fused, self.reproj, self.rays = Health(), {}, None, {}, []
        self.frames_fn = None  # callable -> {tag: RGB frame}, e.g. `lambda: {t: w.latest_frame() for ...}`; only read while the feed is on
        self.proof, self.poses, self.ref, self.has_posterior = self.sel.proof, {}, None, False  # proof panel (P toggles it), U cycles projection/unprojection/both
        self.feed_on, self.mirror = False, False  # camera thumbnails in the tracker boxes (off until toggled: `toggle_feed()`)

    def feed(self, t: float, obs: dict) -> None:
        """One paired set of observations (cameras that did not detect a hand pass None or are absent). Updates the calibrator and the health."""
        have = {tag: o for tag, o in obs.items() if o is not None}
        self.sel.cal.update(t, {tag: (o.pts, o.ok) for tag, o in have.items()})
        self.obs = have
        st = self.sel.cal.state()
        cams = [tag for tag in have if tag in st and pose_of(st[tag]) is not None and _get(st[tag], "verdict") in ("agree", "disagree", "reference")]
        self.fused, self.reproj, self.rays = None, {}, []
        if len(cams) >= 2:
            poses = [_get(st[tag], "pose") for tag in cams]
            size = [np.array([2 * p.K[0, 2], 2 * p.K[1, 2]]) for p in poses]
            px = np.stack([have[tag].pts * sz for tag, sz in zip(cams, size)])
            self.fused = triangulate_dlt(poses, px, np.stack([have[tag].ok for tag in cams]))
            for tag, p, sz in zip(cams, poses, size):
                proj = p.project(np.nan_to_num(self.fused, nan=0.0)) / sz
                bad = np.isnan(self.fused).any(1)
                self.reproj[tag] = np.where(bad[:, None], np.nan, proj)
            self._proof(cams, poses, size, have)
        for tag, o in have.items():
            r = np.nan
            if tag in self.reproj:
                d = np.linalg.norm((self.reproj[tag] - o.pts) * [_size(st[tag])[0], _size(st[tag])[1]], axis=1)
                d = d[o.ok & np.isfinite(d)]
                r = float(np.mean(d)) if len(d) else np.nan
            self.health.update(tag, t, o, r)
            self.proof.reproj.add(tag, t, r)
        for tag in self.sel.on:
            if tag not in have:
                self.health.update(tag, t, None)

    COLOURS = (T.ACCENT, T.SAGE, T.GOLD, T.CLAY)

    def _proof(self, cams, poses, size, have) -> None:
        """Scene lines for the view (projection: rays to the fused nodes; unprojection: rays through the observed landmarks, ray-to-point
        distances; ellipsoids for 2 sigma) and the numbers of the proof panel."""
        P, view = self.proof, self.proof.view
        self.poses, self.ref = dict(zip(cams, poses)), cams[0]
        st = self.sel.cal.state()
        for tag in cams:
            P.k_source[tag] = str(_get(st.get(tag), "K_source", None) or "?")
        metric = getattr(self.sel.cal, "metric", None)
        P.unit_m = 1.0 if metric and metric() else None  # metric scale known (a measured baseline or bones): scene units are metres
        P.truth = self.sel.cal.ground_truth_check() if hasattr(self.sel.cal, "ground_truth_check") else {}
        col = {tag: self.COLOURS[k % 4] for k, tag in enumerate(cams)}
        if view in ("projection", "both"):
            for tag, p in zip(cams, poses):
                self.rays += [(p.centre, self.fused[k], T.FAINT) for k in RAY_NODES if not np.isnan(self.fused[k]).any()]
        if view in ("unprojection", "both"):
            sz = {tag: s for tag, s in zip(cams, size)}
            lines, P.unproj_err = unprojection_view(self.poses, sz, {t: (have[t].pts, have[t].ok) for t in cams}, self.fused, col, RAY_NODES)
            self.rays += lines
        okm = np.stack([have[t].ok for t in cams])
        cov = triangulation_cov(poses, np.nan_to_num(self.fused), okm)
        cov[np.isnan(self.fused).any(1)] = np.nan
        if not self.has_posterior:
            P.unc.add(cov, poses[0].R[2])  # depth = along the reference camera's optical axis
        for k in RAY_NODES:
            if not np.isnan(cov[k]).any():
                self.rays += ellipsoid_segments(self.fused[k], cov[k], T.GOLD)
        if all(_get(st[t], "verdict") in ("agree", "reference") for t in cams):  # bone lengths only count once the poses are settled
            P.bones.add(self.fused)

    def toggle_feed(self, on=None) -> bool:
        self.feed_on = (not self.feed_on) if on is None else bool(on)
        return self.feed_on

    def draw(self, pg, surf, rect, font, posterior3d=None, dt=0.033, frames=None) -> None:
        """`frames`: {tag: RGB uint8 array} for the thumbnails (from `worker.latest_frame()`, else `frames_fn()`); drawn on screen only, never kept."""
        if frames is None and self.feed_on and self.frames_fn:
            frames = self.frames_fn()
        FEED_RECTS.clear() if frames is not None else None
        rect = pg.Rect(rect)
        tg = self.sel.step(dt)
        self.has_posterior = self.has_posterior or posterior3d is not None
        if posterior3d is not None:  # the app's Fuser3D posterior replaces the triangulation covariance (same caveat: no calibration error)
            self.proof.unc.add(posterior3d.cov, self.poses[self.ref].R[2] if self.ref in self.poses else (0.0, 0.0, 1.0))
        top = pg.Rect(rect.x, rect.y, rect.w, rect.h * (7 if self.sel.proof_on else 11) // 20)  # the proof panel needs room for its plots
        sk, bars = None, None
        if posterior3d is not None:
            sk, bars = (np.asarray(posterior3d.mean, float), HAND21.edges), getattr(posterior3d, "depth_sd", None)
        elif self.fused is not None:
            sk = (self.fused, HAND21.edges)
        draw_scene(pg, surf, top, self.sel.orbit, self.sel.devices, tg, self.sel.shown, self.sel.on, font, skeleton=sk, rays=self.rays, bars=bars)
        on = [d for d in self.sel.devices if d.tag in self.sel.on]
        if self.sel.proof_on:
            avail = rect.bottom - top.bottom
            h = min(max(280, avail // 2), max(avail - 60, 0))  # tall enough for the reprojection plot; the columns keep at least 60 px
            self.proof.draw(pg, surf, pg.Rect(rect.x, rect.bottom - h, rect.w, h), font, self.poses, self.ref)
            rect = pg.Rect(rect.x, rect.y, rect.w, rect.h - h)
        if not on:
            surf.blit(font.render("calibration: toggle cameras on (camera selection) to start", True, T.DIM), (rect.x + 8, top.bottom + 8))
            return
        w = rect.w // len(on)
        for k, d in enumerate(on):
            col = pg.Rect(rect.x + k * w, top.bottom, w, rect.bottom - top.bottom)
            old = surf.get_clip()
            surf.set_clip(col.clip(old))  # a column never paints into the proof panel below it, however small the pane
            self._column(pg, surf, col, font, d.tag, tg[d.tag][2], (frames or {}).get(d.tag))
            surf.set_clip(old)

    def _column(self, pg, surf, r, font, tag, state, frame=None) -> None:
        verdict = _get(state, "verdict", "uncalibrated") if state is not None else "uncalibrated"
        col = {"agree": T.SAGE, "reference": T.SAGE, "disagree": T.CLAY, "calibrating": T.ACCENT}.get(verdict, T.DIM)
        sd, nm = _get(state, "rotation_sd_deg"), _get(state, "n_matches")
        surf.blit(font.render(f"{tag}  {verdict}" + ("" if sd is None or np.isnan(sd) else f"  rot ±{sd:.1f}°") + ("" if nm is None else f"  n {nm}"), True, col), (r.x + 6, r.y + 2))
        box = pg.Rect(r.x + 6, r.y + 20, min(r.w // 2 - 8, 150), min(r.h - 24, 150))
        o, rp = self.obs.get(tag), self.reproj.get(tag)
        if self.feed_on and frame is not None:
            box = pg.Rect(box.x, box.y, box.w, box.w * frame.shape[0] // frame.shape[1])
            draw_feed(pg, surf, box, frame, None if o is None else o.pts, None if o is None else o.ok, self.mirror)
            o = None  # the skeleton is on the picture; the plain graph would draw over it
        else:
            pg.draw.rect(surf, T.PANEL, box)
            pg.draw.rect(surf, T.BARK, box, 1)
        if o is not None:
            to = lambda P: np.stack([box.x + 4 + P[:, 0] * (box.w - 8), box.y + 4 + P[:, 1] * (box.h - 8)], 1)
            P = to(np.nan_to_num(o.pts))
            for i, j in HAND21.edges:
                if o.ok[i] and o.ok[j]:
                    pg.draw.line(surf, T.DIM, P[i], P[j], 1)
            for i in np.flatnonzero(o.ok):
                c = T.vis_colour(o.conf)
                if rp is not None and np.isfinite(rp[i]).all():  # residual: observed -> reprojection of the fused point
                    pg.draw.line(surf, T.CLAY, P[i], to(rp[i][None])[0], 1)
                pg.draw.circle(surf, c, P[i].astype(int), 2)
        h = self.health.h.get(tag, {})
        sm = self.health.summary(tag)
        x0, y = box.right + 8, box.y
        for name in STRIPS:
            v = list(h.get(name, ()))
            val = sm.get(name, np.nan)
            surf.blit(font.render(f"{name} {'-' if np.isnan(val) else f'{val:.1f}'}", True, T.DIM), (x0, y))
            arr = np.array(v, float)
            if len(arr) > 1 and np.isfinite(arr).any():
                lo, hi = np.nanmin(arr), np.nanmax(arr)
                span = (hi - lo) or 1.0
                xs = np.linspace(x0, r.right - 8, len(arr))
                ys = y + 26 - 10 * (arr - lo) / span
                ok = np.isfinite(ys)
                if ok.sum() > 1:
                    pg.draw.lines(surf, col, False, list(zip(xs[ok], ys[ok])), 1)
            y += 30


def _size(st):
    p = _get(st, "pose")
    return (2 * p.K[0, 2], 2 * p.K[1, 2]) if p is not None and getattr(p, "K", None) is not None else (640.0, 480.0)


class Pairer:
    """Pairs each camera's latest hand to the reference camera's by time: stamps are mapped to the reference clock with `to_ref(tag, t)`
    (e.g. `SyncResult.to_ref`; identity when None), and a sample pairs with the other cameras' nearest sample within `tol` s.
    Unpaired reference samples are dropped once the others have moved `tol` past them or `max_wait` s have gone by."""

    def __init__(self, tags, ref=None, tol=0.04, max_wait=0.25, to_ref=None):
        self.tags, self.ref, self.tol, self.max_wait, self.to_ref = list(tags), ref or tags[0], tol, max_wait, to_ref or (lambda tag, t: t)
        self.buf = {t: deque(maxlen=40) for t in self.tags}
        self.last_ref = -np.inf
        self.skew = deque(maxlen=200)

    def push(self, tag, t, o: Obs | None) -> None:
        self.buf[tag].append((float(self.to_ref(tag, t)), o))

    def pairs(self, now: float) -> list:
        """[(t_ref, {tag: Obs or None})] for every new reference sample that can be decided; `now` is the reference-clock time."""
        out = []
        for t, o in self.buf[self.ref]:
            if t <= self.last_ref:
                continue
            got, wait = {self.ref: o}, False
            for tag in self.tags:
                if tag == self.ref:
                    continue
                cand = list(self.buf[tag])
                near = min(cand, key=lambda x: abs(x[0] - t), default=None)
                if near is not None and abs(near[0] - t) <= self.tol:
                    got[tag] = near[1]
                    self.skew.append(near[0] - t)
                elif (not cand or cand[-1][0] < t + self.tol) and now - t < self.max_wait:
                    wait = True  # the other camera has not reached this instant yet
                else:
                    got[tag] = None
            if wait:
                break  # keep order: later reference samples wait too
            self.last_ref = t
            out.append((t, got))
        return out
