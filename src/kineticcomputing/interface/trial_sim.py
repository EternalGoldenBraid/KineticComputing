"""Synthetic user for the adaptive sphere control evaluation (WP7.4, issue #8). Synthetic data only; no camera.

A simple noisy controller moves a small rigid cluster of nodes (a hand and four offsets) so that the Flux substrate
(`controlmode.Flux`, second order) drives the Sphere to a random 3D cue. The user sees the sphere with a delay and
perceptual noise, pursues the cue with a proportional-derivative command on the *perceived* state, and moves the hand
with bounded acceleration plus motor noise. It never sees theta and has no cue term in the physics: the cue only
shapes the user's command, as in the experiment. The user does not adapt to theta (fixed policy), so a sweep over theta
asks what the substrate does for one fixed user, not what a learning person would do.

    uv run python -m kineticcomputing.interface.trial_sim --out data/trials/sim.jsonl --trials 20

Log: JSONL, one line per logged frame (30 Hz), the shared trial schema:
{"trial", "t", "cue"[3], "r"[3], "v"[3], "X"[N,3] node positions normalised, "m"[N], "theta"{rho, gamma_s, k_s, c,
 kappa, sigma}, "event" start|cue_on|acquired|timeout|lost|rest|null, "meta"{dynamics, select, slots}}.
`t` is seconds from the start of the trial; the cue appears `cue_delay` s after `start` (event `cue_on`).
"""

import argparse
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .controlmode import Flux
from .physics import Sphere

THETA_KEYS = ("rho", "gamma_s", "k_s", "c", "kappa", "sigma")
FRAME_HZ = 30.0
NODE_OFFSETS = np.array([[0, 0, 0], [0.08, 0, 0], [-0.08, 0, 0], [0, 0.08, 0], [0, -0.08, 0]], float)


@dataclass
class UserParams:
    """The synthetic user. Lengths are cube half-sides, times are seconds."""

    delay: float = 0.15  # visual-motor delay on the perceived sphere state
    cue_delay: float = 0.25  # reaction time: the cue is on for this long before the user starts
    perceive_noise: float = 0.02  # SD of the perceived sphere position
    kp: float = 3.0  # pursuit gain: hand speed per unit cue error (1/s)
    kd: float = 0.5  # braking gain on the perceived sphere velocity (a low kd gives overshoot)
    v_max: float = 1.2  # cap on the commanded hand speed
    max_acc: float = 6.0  # bounded hand acceleration
    motor_noise: float = 0.4  # SD of the acceleration noise
    reach_r: float = 0.5  # the hand can push only near the sphere; beyond this distance it is re-placed at the sphere
    regrab: float = 0.2  # s the nodes are out of view (mask 0) while the hand is re-placed
    node_noise: float = 0.002  # SD of the node measurement noise (normalised units)


@dataclass
class SyntheticUser:
    p: UserParams = field(default_factory=UserParams)
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    hand: np.ndarray = field(default_factory=lambda: np.zeros(3))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    _hist: deque = field(default_factory=deque)
    gone_until: float = -1.0

    def reset(self, r0):
        self.hand, self.vel, self._hist, self.gone_until = np.asarray(r0, float).copy(), np.zeros(3), deque(), -1.0

    def visible(self, t) -> bool:
        return t >= self.gone_until

    def perceived(self, t, r, v):
        """Sphere state as seen `delay` s ago, with noise."""
        self._hist.append((t, r.copy(), v.copy()))
        while len(self._hist) > 1 and self._hist[1][0] <= t - self.p.delay:
            self._hist.popleft()
        _, rp, vp = self._hist[0]
        return rp + self.p.perceive_noise * self.rng.standard_normal(3), vp

    def step(self, t, dt, r, v, cue, cue_on: bool):
        rp, vp = self.perceived(t, r, v)
        if cue_on:
            u = self.p.kp * (cue - rp) - self.p.kd * vp
            n = float(np.linalg.norm(u))
            u = u * min(1.0, self.p.v_max / n) if n > 1e-9 else u
        else:
            u = np.zeros(3)
        da = (u - self.vel) / dt
        na = float(np.linalg.norm(da))
        da = da * min(1.0, self.p.max_acc / na) if na > 1e-9 else da
        self.vel = self.vel + dt * (da + self.p.motor_noise * self.rng.standard_normal(3))
        self.hand = np.clip(self.hand + dt * self.vel, -1.0, 1.0)
        if self.visible(t) and float(np.linalg.norm(self.hand - rp)) > self.p.reach_r:
            self.hand, self.vel, self.gone_until = np.clip(rp, -1.0, 1.0), np.zeros(3), t + self.p.regrab

    def nodes(self, reach: float) -> np.ndarray:
        """(N, 3) node positions in the normalised units Flux.observe reads (cube position / reach)."""
        return np.clip(self.hand + NODE_OFFSETS, -1, 1) / reach + self.p.node_noise * self.rng.standard_normal(NODE_OFFSETS.shape)


def random_cue(rng, min_dist=0.5, max_dist=1.2, lim=0.8):
    """A cue in the cube at least `min_dist` from the origin start, drawn uniformly and rejected otherwise."""
    while True:
        c = rng.uniform(-lim, lim, 3)
        if min_dist <= np.linalg.norm(c) <= max_dist:
            return c


def theta_of(fx: Flux) -> dict:
    return {k: float(getattr(fx, k)) for k in THETA_KEYS}


@dataclass
class CueState:
    """What an adapter needs of the trial loop (the attributes of `trials.TrialLoop` it reads)."""

    index: int
    cue: np.ndarray
    state: str = "rest"
    used: bool = True


def run_trial(trial: int, cue, theta: dict, user_params: UserParams | None = None, seed: int = 0, tol: float = 0.15,
              hold: float = 0.3, timeout: float = 8.0, sim_dt: float = 1 / 120, hook=None,
              scenario: dict | None = None) -> list[dict]:
    """One trial from rest at the origin; returns the logged frames (the shared schema). Ends on acquisition or timeout.

    Acquired = within `tol` of the cue for `hold` s (the same rule as `physics.Trial`). `theta` sets Flux fields.
    `hook(fx, sphere, cue_state, valid)` is called once per logged frame (30 Hz) after the frame is logged; it may change
    fx parameters (an adapter) and the next frames log the new theta. `scenario` perturbs the trial, times in s from
    cue_on: {"dropout": (t0, duration)} nodes masked; {"cue_jump": (t, new_cue)} the cue moves; {"stop": t} the user
    stops commanding. The perturbed cue is what the log and the success test use from then on.
    """
    scenario = scenario or {}
    fx, sphere = Flux(), Sphere(dt=sim_dt)
    for k, val in theta.items():
        setattr(fx, k, float(val))
    cue = np.asarray(cue, float)
    user = SyntheticUser(user_params or UserParams(), np.random.default_rng(seed))
    sphere.reset()
    user.reset(sphere.r)
    meta = {"dynamics": fx.dynamics, "select": "synthetic", "slots": 1}
    mask, th = [1.0] * len(NODE_OFFSETS), theta_of(fx)
    frames, inside_since, event = [], None, "start"
    every, k = round(1.0 / FRAME_HZ / sim_dt), 0
    cue_t = user.p.cue_delay
    while True:
        t = k * sim_dt
        cue_on = t >= cue_t
        if k % every == 0:
            X = user.nodes(fx.reach)
            tc = t - cue_t
            if "cue_jump" in scenario and tc >= scenario["cue_jump"][0]:
                cue = np.asarray(scenario["cue_jump"][1], float)
            hidden = "dropout" in scenario and cue_on and scenario["dropout"][0] <= tc < sum(scenario["dropout"])
            m = mask if user.visible(t) and not hidden else [0.0] * len(mask)
            fx.observe(X[None], np.asarray(m)[None], t)
            if event is None and cue_on and not any(f["event"] == "cue_on" for f in frames):
                event = "cue_on"
            d = float(np.linalg.norm(sphere.r - cue))
            frames.append({"trial": trial, "t": round(t, 5), "cue": cue.tolist(), "r": sphere.r.tolist(),
                           "v": sphere.v.tolist(), "X": np.round(X, 5).tolist(), "m": m, "theta": th,
                           "event": event, "meta": meta})
            event = None
            if hook is not None:
                hook(fx, sphere, CueState(trial, cue, "cue_on" if cue_on else "rest"), m[0] > 0)
                th = theta_of(fx)
            if cue_on and d <= tol:
                inside_since = t if inside_since is None else inside_since
                if t - inside_since >= hold:
                    frames[-1]["event"] = "acquired"
                    return frames
            elif cue_on:
                inside_since = None
            if t - cue_t > timeout:
                frames[-1]["event"] = "timeout"
                return frames
        user.step(t, sim_dt, sphere.r, sphere.v, cue, cue_on and not ("stop" in scenario and t - cue_t >= scenario["stop"]))
        fx.step(sim_dt)
        sphere.step(fx.force(sphere.r))
        k += 1


def run_session(n_trials: int, theta: dict, seed: int = 0, user_params: UserParams | None = None, **kw) -> list[dict]:
    """`n_trials` trials; cue c_i and user noise seed depend only on (seed, i), so every theta sees the same cues."""
    frames = []
    for i in range(n_trials):
        cue = random_cue(np.random.default_rng([seed, i, 1]))
        frames += run_trial(i, cue, theta, user_params, seed=seed * 100003 + i, **kw)
    return frames


def write_jsonl(frames, path: Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    for k in ("rho", "gamma_s", "k_s", "c", "kappa", "sigma"):
        ap.add_argument(f"--{k}", type=float, default=getattr(Flux(), k))
    a = ap.parse_args()
    write_jsonl(run_session(a.trials, {k: getattr(a, k) for k in THETA_KEYS}, a.seed), a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
