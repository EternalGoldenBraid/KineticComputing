"""Synthetic user steering the sphere to hexagonal cells (WP7.19, issue #25). Synthetic data only; no camera, no human.

A hexagonal lattice (axial coordinates, pointy top, radius R, spacing a) with an optional lattice potential
U(r) = -depth sum_i exp(-|r - c_i|^2 / 2 w^2) acts on the passive sphere next to the wind of the real second-order Flux.
The synthetic user (`trial_sim.SyntheticUser`, noisy delayed pursuit) steers the sphere to a cue *cell* centre; the planar
slice only (z is dropped: sphere z = 0, node z = 0, force z = 0). A cell is *committed* when the sphere has moved and
has left its starting cell, then stays in one cell for `dwell` s at less than `stop_speed` (the dwell rule of WP7.19).

Two files per session, as in trace_gen: `<stem>.npz` observations (t, F, P, r, v: what a predictor may read) and
`<stem>.labels.json` (cue cells, commits, provenance), read only by the scorer.

    uv run python -m kineticcomputing.interface.cell_sim --out data/cells --kind spell --depth 0.05 --seed 0
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .controlmode import Flux
from .physics import Sphere
from .trial_sim import FRAME_HZ, SyntheticUser, UserParams

GENERATOR_VERSION = "cell-sim-1"
SUB = 4


@dataclass(frozen=True)
class Lattice:
    """Hexagonal cells, axial (q, r); `depth` = 0 is the readout-only lattice (no wells, the physics is unchanged)."""

    R: int = 3
    a: float = 0.25  # centre spacing, cube half-sides
    w_frac: float = 0.35  # well width as a fraction of a
    depth: float = 0.0

    @property
    def centres(self) -> np.ndarray:
        c = [(self.a * (q + r / 2), self.a * np.sqrt(3) / 2 * r) for q in range(-self.R, self.R + 1)
             for r in range(max(-self.R, -q - self.R), min(self.R, -q + self.R) + 1)]
        return np.array(c)

    def axial(self) -> list[tuple[int, int]]:
        return [(q, r) for q in range(-self.R, self.R + 1) for r in range(max(-self.R, -q - self.R), min(self.R, -q + self.R) + 1)]

    def cell_of(self, xy) -> int:
        """Voronoi cell (= the hexagon) of a point; points outside the lattice go to the nearest edge cell."""
        return int(np.argmin(((self.centres - np.asarray(xy, float)[:2]) ** 2).sum(-1)))

    def force(self, xy) -> np.ndarray:
        """-grad U (2,): attraction to the nearby cell centres; zero when depth = 0."""
        if self.depth == 0.0:
            return np.zeros(2)
        w = self.w_frac * self.a
        d = np.asarray(xy, float)[:2] - self.centres
        g = np.exp(-(d**2).sum(-1) / (2 * w * w))
        return -self.depth * (g[:, None] * d).sum(0) / (w * w)

    def row(self, r: int) -> list[int]:
        """Cell indices of lattice row r, ordered by q."""
        ax = self.axial()
        return [i for i, (q, rr) in sorted(enumerate(ax), key=lambda t: t[1][0]) if rr == r]


@dataclass(frozen=True)
class Commit:
    stop_speed: float = 0.12
    dwell: float = 0.4
    timeout: float = 6.0
    gap: float = 0.6  # s between a commit and the next cue


def cue_sequence(kind: str, lat: Lattice, rng, n: int) -> list[int]:
    """`reach`: random cells 0.4 to 0.9 from the previous one. `spell`: groups of five adjacent cells in a lattice row (left to right)."""
    C = lat.centres
    if kind == "spell":
        seq = []
        while len(seq) < n:
            row = lat.row(int(rng.integers(-1, 2)))
            start = int(rng.integers(0, max(1, len(row) - 4)))
            seq += row[start : start + 5]
        return seq[:n]
    seq, cur = [], lat.cell_of((0, 0))
    while len(seq) < n:
        d = np.linalg.norm(C - C[cur], axis=1)
        ok = np.flatnonzero((d >= 0.4) & (d <= 0.9))
        cur = int(rng.choice(ok))
        seq.append(cur)
    return seq


def run_session(kind: str, lat: Lattice, seed: int, n_cues: int = 40, user: UserParams | None = None, com: Commit = Commit(),
                theta: dict | None = None):
    """One continuous session: returns (obs, labels). Cues appear one at a time; the session ends after `n_cues` commits."""
    rng = np.random.default_rng([seed, 11])
    cues = cue_sequence(kind, lat, rng, n_cues)
    fx = Flux(**(theta or {}))
    sphere = Sphere(dt=1 / (FRAME_HZ * SUB))
    up = user or UserParams(kp=1.5, kd=1.5)  # a calmer user than the WP7.4 default, which orbits a cell without settling
    usr = SyntheticUser(up, np.random.default_rng([seed, 12]))
    usr.reset(sphere.r)
    C = lat.centres
    n = fx.n
    sim_dt = sphere.dt
    rows = {"t": [], "F": [], "P": [], "r": [], "v": []}
    events, results = [], []
    cur, t_cue, still, armed, cells = 0, None, 0.0, False, []
    next_cue_t, k = up.cue_delay, 0
    while cur < len(cues):
        t = k * sim_dt
        if k % SUB == 0:
            X = usr.nodes(fx.reach)
            X[:, 2] = 0.0
            m = np.ones(len(X)) if usr.visible(t) else np.zeros(len(X))
            fx.observe(X[None], m[None], t)
            rows["t"].append(t)
            rows["F"].append((0.5 * (fx.grid[:, :, n // 2 - 1] + fx.grid[:, :, n // 2]))[..., :2].astype(np.float32))
            rows["P"].append((0.5 * (fx.mom[:, :, n // 2 - 1] + fx.mom[:, :, n // 2]))[..., :2].astype(np.float32))
            rows["r"].append(sphere.r.copy())
            rows["v"].append(sphere.v.copy())
            if t_cue is None and t >= next_cue_t:
                t_cue, still, armed, cells = t, 0.0, False, [lat.cell_of(sphere.r)]
                events.append({"t": t, "kind": "cue_on", "cell": cues[cur]})
            if t_cue is not None:
                speed = float(np.linalg.norm(sphere.v[:2]))
                c = lat.cell_of(sphere.r)
                armed |= c != cells[0]
                if c != cells[-1]:
                    cells.append(c)
                    still = 0.0
                still = still + 1 / FRAME_HZ if armed and speed < com.stop_speed else 0.0
                to = t - t_cue > com.timeout
                if still >= com.dwell or to:
                    cue = cues[cur]
                    hit = c == cue
                    # neighbour-cell entries after first reaching the cue cell, and cells entered in total
                    after = cells[cells.index(cue):] if cue in cells else []
                    results.append({"cue": cue, "commit": c, "ok": bool(hit), "timeout": bool(to and still < com.dwell),
                                    "time": t - t_cue, "cells_entered": len(cells) - 1,
                                    "neighbour_entries": max(0, len(after) - 1) if after else 0, "reached_cue_cell": cue in cells})
                    events.append({"t": t, "kind": "commit", "cell": c, "cue": cue, "ok": bool(hit)})
                    cur, t_cue, next_cue_t = cur + 1, None, t + com.gap
        cue_on = t_cue is not None
        target = np.array([*C[cues[cur]], 0.0]) if cue_on and cur < len(cues) else np.zeros(3)
        usr.step(t, sim_dt, sphere.r, sphere.v, target, cue_on)
        fx.step(sim_dt)
        f = np.zeros(3)
        f[:2] = fx.force(sphere.r)[:2] + lat.force(sphere.r)
        sphere.step(f)
        sphere.r[2] = sphere.v[2] = 0.0
        k += 1
    obs = {kk: np.array(v) for kk, v in rows.items()}
    digest = hashlib.sha256(b"".join(obs[kk].tobytes() for kk in ("t", "F", "P", "r", "v"))).hexdigest()
    labels = {"generator_version": GENERATOR_VERSION, "kind": kind, "seed": seed, "depth": lat.depth, "R": lat.R, "a": lat.a,
              "w_frac": lat.w_frac, "frame_hz": FRAME_HZ, "flux": {kk: getattr(fx, kk) for kk in ("inertia", "damping", "restoring_pull", "wave_speed", "push_gain")},
              "obs_sha256": digest, "events": events, "results": results}
    return obs, labels


def summarise(results: list[dict]) -> dict:
    """Per-session acquisition statistics (the cue is a cell: success = the committed cell is the cue cell)."""
    ok = np.array([r["ok"] for r in results])
    t = np.array([r["time"] for r in results])
    return {"n": len(results), "success": float(ok.mean()), "wrong_cell": float(np.mean([not r["ok"] and not r["timeout"] for r in results])),
            "timeout": float(np.mean([r["timeout"] for r in results])), "time_ok": float(t[ok].mean()) if ok.any() else float("nan"),
            "neighbour_entries": float(np.mean([r["neighbour_entries"] for r in results])),
            "cells_entered": float(np.mean([r["cells_entered"] for r in results]))}


def save(obs, labels, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(stem.with_suffix(".npz"), **obs)
    stem.with_suffix(".labels.json").write_text(json.dumps(labels, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("data/cells"))
    ap.add_argument("--kind", choices=["reach", "spell"], default="spell")
    ap.add_argument("--depth", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cues", type=int, default=40)
    a = ap.parse_args()
    obs, lab = run_session(a.kind, Lattice(depth=a.depth), a.seed, a.cues)
    save(obs, lab, a.out / f"{a.kind}-d{a.depth}-s{a.seed}")
    print(json.dumps(summarise(lab["results"])), "frames", len(obs["t"]))


if __name__ == "__main__":
    main()
