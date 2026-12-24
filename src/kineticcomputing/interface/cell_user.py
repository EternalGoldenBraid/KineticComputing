"""WP7.20 synthetic pointer user and local-gust sessions (synthetic only, no camera data).

The user moves a pointer node p in the plane and sees the sphere (delay, noise). The gust it makes is
    G(r) = m K(|r - p|) u,   K(d) = exp(-d^2 / 2 l^2)   (l = inf: K = 1, the global wind)
with u the pointer velocity. The force is along u wherever the pointer is; the reach only sets how much of it the sphere
feels. The force comes from `gust.py` (Cairn): direct push or the wave carrier.

Policy (aim a push toward the cue cell): predict where the sphere would rest, e = cue - (r + v/gamma). Inside the cell
tolerance, stop. Otherwise push along e with speed proportional to |e| (compensating the reach loss, capped); if the pointer
is outside the reach of the sphere, first approach the point `lead` behind the sphere on the line from the cue.

    uv run python -m kineticcomputing.interface.cell_user --out data/cells --depth 0.1 --ell 0.3 --seed 0
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cell_sim import Commit, Lattice, cue_sequence, save, summarise
from .controlmode import Flux
from .gust import gust_force, set_flux_drive
from .physics import Sphere
from .trial_sim import FRAME_HZ

SUB = 4
USER_VERSION = "pointer-user-0.1"


def kernel(d, ell: float):
    return np.ones_like(d, dtype=float) if not np.isfinite(ell) else np.exp(-(d**2) / (2 * ell**2))


@dataclass(frozen=True)
class PointerParams:
    delay: float = 0.15  # visual-motor delay on the perceived sphere
    cue_delay: float = 0.25
    perceive_noise: float = 0.01
    kp: float = 3.0  # push speed per unit predicted-rest error
    v_max: float = 1.2
    max_acc: float = 8.0
    motor_noise: float = 0.3
    tol: float = 0.07  # stop pushing when the predicted rest point is this close to the cue centre
    lead: float = 0.2  # approach point behind the sphere (capped by 0.8 l)
    gamma: float = 1.5  # the user's model of the sphere drag (the true one)
    k_cap: float = 3.0  # cap on the reach compensation 1/K


class PointerUser:
    def __init__(self, p: PointerParams, rng):
        self.p, self.rng = p, rng
        self.pos, self.vel = np.zeros(2), np.zeros(2)
        self._hist: list = []

    def perceive(self, t, r, v):
        self._hist.append((t, r.copy(), v.copy()))
        while len(self._hist) > 1 and self._hist[1][0] <= t - self.p.delay:
            self._hist.pop(0)
        _, rp, vp = self._hist[0]
        return rp + self.p.perceive_noise * self.rng.standard_normal(2), vp

    def command(self, rp, vp, cue, ell) -> np.ndarray:
        q = self.p
        e = cue - (rp + vp / q.gamma)
        n = float(np.linalg.norm(e))
        if n < q.tol:
            return np.zeros(2)
        u_hat = e / n
        d = float(np.linalg.norm(rp - self.pos))
        k = float(kernel(np.array(d), ell))
        if k < 0.3:  # out of reach: go behind the sphere
            goal = rp - min(q.lead, 0.8 * ell) * u_hat
            g = goal - self.pos
            return g / max(float(np.linalg.norm(g)), 1e-9) * q.v_max
        return u_hat * min(q.v_max, q.kp * n / max(k, 1.0 / q.k_cap))

    def step(self, t, dt, r, v, cue, cue_on, ell):
        rp, vp = self.perceive(t, r, v)
        u = self.command(rp, vp, cue, ell) if cue_on else np.zeros(2)
        da = (u - self.vel) / dt
        na = float(np.linalg.norm(da))
        da = da * min(1.0, self.p.max_acc / na) if na > 1e-9 else da
        self.vel = self.vel + dt * (da + self.p.motor_noise * self.rng.standard_normal(2))
        self.pos = np.clip(self.pos + dt * self.vel, -1.0, 1.0)


def run_gust_session(kind: str, lat: Lattice, seed: int, n_cues: int = 30, ell: float = float("inf"), com: Commit = Commit(),
                     pp: PointerParams = PointerParams(), drive: str = "carrier", gain: float = 1.5):
    """Like `cell_sim.run_session` with the pointer user and the gust of `gust.py` in place of the node injection (same commit rule).
    drive = "direct": instantaneous push `gust_force` (gain `gain`); "carrier": the gust drives the wave substrate (`Flux`) and the
    sphere samples its field."""
    rng = np.random.default_rng([seed, 21])
    cues = cue_sequence(kind, lat, rng, n_cues)
    sphere = Sphere(dt=1 / (FRAME_HZ * SUB))
    fx = Flux() if drive == "carrier" else None
    usr = PointerUser(pp, np.random.default_rng([seed, 22]))
    C = lat.centres
    dt = sphere.dt
    rows = {"t": [], "r": [], "v": [], "p": [], "u": []}
    events, results = [], []
    cur, t_cue, still, armed, cells, next_cue_t, k = 0, None, 0.0, False, [], pp.cue_delay, 0
    while cur < len(cues):
        t = k * dt
        if k % SUB == 0:
            for key, val in (("t", t), ("r", sphere.r[:2].copy()), ("v", sphere.v[:2].copy()), ("p", usr.pos.copy()), ("u", usr.vel.copy())):
                rows[key].append(val)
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
                    after = cells[cells.index(cue):] if cue in cells else []
                    results.append({"cue": cue, "commit": c, "ok": bool(c == cue), "timeout": bool(to and still < com.dwell),
                                    "time": t - t_cue, "cells_entered": len(cells) - 1,
                                    "neighbour_entries": max(0, len(after) - 1) if after else 0, "reached_cue_cell": cue in cells})
                    events.append({"t": t, "kind": "commit", "cell": c, "cue": cue, "ok": bool(c == cue)})
                    cur, t_cue, next_cue_t = cur + 1, None, t + com.gap
        cue_on = t_cue is not None and cur < len(cues)
        usr.step(t, dt, sphere.r[:2], sphere.v[:2], C[cues[cur]] if cue_on else np.zeros(2), cue_on, ell)
        f = np.zeros(3)
        if fx is not None:
            set_flux_drive(fx, usr.pos, usr.vel, ell)
            fx.step(dt)
            f[:2] = fx.force(sphere.r)[:2]
        else:
            f[:2] = gust_force(sphere.r[:2], usr.pos, usr.vel, ell, gain)[:2]
        f[:2] += lat.force(sphere.r)
        sphere.step(f)
        sphere.r[2] = sphere.v[2] = 0.0
        k += 1
    obs = {kk: np.array(v) for kk, v in rows.items()}
    labels = {"generator_version": USER_VERSION, "kind": kind, "seed": seed, "depth": lat.depth, "ell": None if not np.isfinite(ell) else ell, "drive": drive, "gain": gain,
              "frame_hz": FRAME_HZ, "events": events, "results": results}
    return obs, labels


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("data/cells"))
    ap.add_argument("--kind", choices=["reach", "spell"], default="reach")
    ap.add_argument("--depth", type=float, default=0.0)
    ap.add_argument("--ell", type=float, default=float("inf"))
    ap.add_argument("--drive", choices=["carrier", "direct"], default="carrier")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cues", type=int, default=30)
    a = ap.parse_args()
    obs, lab = run_gust_session(a.kind, Lattice(depth=a.depth), a.seed, a.cues, a.ell, drive=a.drive)
    save(obs, lab, a.out / f"gust-{a.kind}-d{a.depth}-l{a.ell}-s{a.seed}")
    print(json.dumps(summarise(lab["results"])), "frames", len(obs["t"]))


if __name__ == "__main__":
    main()
