"""Symmetry check of the gust pipeline (WP7.20, synthetic): both hands move in mirror-symmetric, opposite directions
through the real Flux; the net force at the midline (sphere at the centre) should be 0.

    uv run python -m kineticcomputing.interface.gust_symmetry [--seeds 4]

Reports max |Fx| at the centre divided by the peak |F| anywhere in the field, for the flux's own per-node injection and
the gust at several coarsen levels, with the right hand's amplitude reduced and with random per-frame dropouts of the
right hand (n = seeds runs; amplitude cases are deterministic). Synthetic: scripted sinusoids, 30 fps, 4 s, one
setting of the Flux defaults. Velocities of the gust path are unfiltered finite differences."""

import argparse

import numpy as np

from . import gust as GU
from .controlmode import Flux
from .graph import MP_POSE33 as SK

WIDE = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_pinky",
        "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip")
_POS = {"shoulder": (0.3, 0.6), "elbow": (0.45, 0.3), "wrist": (0.5, 0.0), "pinky": (0.55, -0.05), "index": (0.55, 0.05),
        "thumb": (0.5, 0.1), "hip": (0.2, -0.5)}


class Setup:
    def __init__(self, names=WIDE):
        self.sel = list(SK.idx(*names))
        self.base = np.zeros((33, 3))
        for n in names:
            x, y = _POS[n.split("_", 1)[1]]
            self.base[SK.idx(n)[0]] = (-x if n.startswith("left") else x, y, 0)
        moving = [n for n in names if "shoulder" not in n and "hip" not in n]
        self.left = [SK.idx(n)[0] for n in moving if n.startswith("left")]
        self.right = [SK.idx(n)[0] for n in moving if n.startswith("right")]

    def frames(self, amp=0.15, amp_right=None, T=4.0, fps=30, f=0.5):
        amp_right = amp if amp_right is None else amp_right
        ts = np.arange(0, T, 1 / fps)
        Xs = []
        for t in ts:
            X = self.base.copy()
            d = np.sin(2 * np.pi * f * t)
            X[self.right, 0] += amp_right * d
            X[self.left, 0] -= amp * d
            Xs.append(X)
        return ts, Xs

    def present(self, n, p=0.0, per_node=False, rng=None):
        out = []
        for _ in range(n):
            m = np.zeros(33)
            m[self.sel] = 1
            if p > 0:
                if per_node:
                    m[[i for i in self.right if rng.random() < p]] = 0
                elif rng.random() < p:
                    m[self.right] = 0
            out.append(m)
        return out


def run(ts, Xs, ms, level=None, mirror=False, ell=0.3, hold=0.0, sel=None):
    """level None: the flux's own injection; else the gust at that coarsen level. Returns (Fc (T, 3), field peak)."""
    f, dt, Fc, peak = Flux(), ts[1] - ts[0], [], 0.0
    if level is not None:
        lab, _ = GU.coarsen(SK, level, nodes=sel)
        tr = GU.MultiPointerTracker(lab, hold=hold)
    for t, X, m in zip(ts, Xs, ms):
        if level is None:
            f.observe(X[None], m[None], t, mirror=mirror)
        else:
            pos = np.clip(X * np.array([-1.0 if mirror else 1.0, 1, 1]) * f.reach, -1, 1)
            P, U = tr(pos, None, m >= 0.5, t)
            GU.set_flux_drive(f, P, U, ell)
        f.step(dt)
        Fc.append(f.sample(np.zeros(3)))
        peak = max(peak, float(np.abs(f.grid).max()))
    return np.array(Fc), peak


def net(Fc, peak):
    return float(np.abs(Fc[:, 0]).max() / peak) if peak > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    a = ap.parse_args()
    S = Setup()
    top = GU.top_level(SK, nodes=S.sel)
    levels = [None] + list(range(top))
    head = "".join(("flux" if lv is None else f"L{lv}").rjust(13) for lv in levels)
    print("levels (pointers):", [GU.coarsen(SK, lv, nodes=S.sel)[1] for lv in range(top + 1)])
    print("case".ljust(26) + head)
    for r in (1.0, 0.8, 0.6, 0.5):
        ts, Xs = S.frames(amp_right=0.15 * r)
        ms = S.present(len(ts))
        print(f"right amplitude x{r}".ljust(26) + "".join(f"{net(*run(ts, Xs, ms, lv, sel=S.sel)):.3f}".rjust(13) for lv in levels))
    for p, per_node in ((0.1, False), (0.3, False), (0.1, True), (0.3, True)):
        vals = [[] for _ in levels]
        for seed in range(a.seeds):
            ts, Xs = S.frames()
            ms = S.present(len(ts), p, per_node, np.random.default_rng(seed))
            for k, lv in enumerate(levels):
                vals[k].append(net(*run(ts, Xs, ms, lv, sel=S.sel)))
        print(f"dropout p={p} {'node' if per_node else 'hand'}".ljust(26)
              + "".join(f"{np.mean(v):.3f}±{np.std(v):.3f}".rjust(13) for v in vals))


if __name__ == "__main__":
    main()
