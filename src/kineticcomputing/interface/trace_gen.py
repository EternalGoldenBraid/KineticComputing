"""Deterministic synthetic wind-state traces for WP7.18 (issue #24). Synthetic data only; no camera, no human.

Scripted node motion (directed swipes, reversals, stillness, two simultaneous sources) drives the real second-order
`controlmode.Flux`; the passive `physics.Sphere` is pushed by the field at 120 Hz. At 30 Hz the *observation* is
recorded: the planar wind state s = (F, P) of the z = 0 plane (mean of the two grid planes that straddle it, x and y
components, shape (n, n, 2) each) plus the sphere (r, v). That is all a predictor may read.

Two files per trace, so that leakage is structural:
  <name>.npz          observations: t, F, P, r, v  (what the predictor and the log see)
  <name>.labels.json  provenance and evaluation labels: generator version, seed, scenario, Flux parameters, and the
                      scripted events (swipe_start, swipe_end, reversal, rest). Read only by the evaluator.

    uv run python -m kineticcomputing.interface.trace_gen --out data/wind --seed 0
"""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .controlmode import Flux
from .physics import Sphere
from .trial_sim import NODE_OFFSETS

GENERATOR_VERSION = "trace-gen-1"
FRAME_HZ = 30.0
SUB = 4  # 120 Hz physics steps per observed frame
KEYS = ("inertia", "damping", "restoring_pull", "wave_speed", "push_gain")  # Flux parameters recorded as provenance


@dataclass(frozen=True)
class Scenario:
    sources: int = 1
    p_reversal: float = 0.0  # chance that a swipe is interrupted and reversed
    rest: tuple = (1.0, 2.0)  # s of stillness between swipes
    swipe: tuple = (0.4, 0.8)  # swipe duration, s
    span: float = 0.6  # swipe end points are drawn from [-span, span]^2
    still_only: bool = False


SCENARIOS = {
    "swipes": Scenario(),
    "reversals": Scenario(p_reversal=1.0, rest=(0.8, 1.5)),
    "stillness": Scenario(still_only=True),
    "two": Scenario(sources=2, p_reversal=0.4, rest=(0.8, 2.0)),
    "mixed": Scenario(p_reversal=0.4, rest=(0.5, 2.5)),
}


def minjerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s**3 * (10 - 15 * s + 6 * s**2)


class Script:
    """A hand path as a list of minimum-jerk strokes (t0, p_from, p_to, dur); events are labels for the evaluator only."""

    def __init__(self, sc: Scenario, T: float, rng, source: int, centre):
        self.strokes, self.events = [], []
        p, t = np.array(centre, float), float(rng.uniform(0.3, 1.0))
        self.p0 = p.copy()
        while not sc.still_only and t < T:
            dur = float(rng.uniform(*sc.swipe))
            q = rng.uniform(-sc.span, sc.span, 2)
            self.events.append({"t": t, "kind": "swipe_start", "source": source})
            if rng.random() < sc.p_reversal:
                f = float(rng.uniform(0.4, 0.8))
                tr = t + f * dur
                mid = p + (q - p) * minjerk(f)
                self.strokes.append((t, p, q, dur, tr))
                back = mid + (p - mid) * float(rng.uniform(0.6, 1.2))
                d2 = float(rng.uniform(*sc.swipe))
                self.strokes.append((tr, mid, back, d2, tr + d2))
                self.events.append({"t": tr, "kind": "reversal", "source": source})
                p, t = back, tr + d2
            else:
                self.strokes.append((t, p, q, dur, t + dur))
                p, t = q, t + dur
            self.events.append({"t": t, "kind": "swipe_end", "source": source})
            t += float(rng.uniform(*sc.rest))
            self.events.append({"t": t, "kind": "rest", "source": source})

    def pos(self, t):
        p = self.p0
        for t0, a, b, dur, tend in self.strokes:
            if t < t0:
                break
            p = a + (b - a) * minjerk((min(t, tend) - t0) / dur) if t < tend else b
        return p


def generate(scenario: str, seed: int, T: float = 60.0, theta: dict | None = None, node_noise: float = 0.002):
    """Run one scripted scenario through the real Flux and Sphere; returns (obs dict, labels dict)."""
    sc = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    fx = Flux(**(theta or {}))
    if fx.substeps(1 / (FRAME_HZ * SUB)) != 1:
        raise ValueError("the recorder assumes one Flux substep per 120 Hz step")
    centres = [(0.0, 0.0)] if sc.sources == 1 else [(-0.35, 0.0), (0.35, 0.0)]
    scripts = [Script(sc, T, rng, k, c) for k, c in enumerate(centres)]
    sphere = Sphere()
    nT = int(T * FRAME_HZ)
    n = fx.n
    obs = {k: np.zeros((nT, n, n, 2), np.float32) for k in ("F", "P")}
    obs.update(t=np.zeros(nT), r=np.zeros((nT, 3)), v=np.zeros((nT, 3)))
    for i in range(nT):
        t = i / FRAME_HZ
        X = np.zeros((sc.sources, len(NODE_OFFSETS), 3))
        for k, s in enumerate(scripts):
            X[k, :, :2] = s.pos(t) + NODE_OFFSETS[:, :2]
        X += rng.normal(0.0, node_noise, X.shape)
        fx.observe(X, np.ones(X.shape[:2]), t)
        for _ in range(SUB):
            fx.step(1 / (FRAME_HZ * SUB))
            sphere.step(fx.force(sphere.r))
        obs["F"][i] = (0.5 * (fx.grid[:, :, n // 2 - 1] + fx.grid[:, :, n // 2]))[..., :2]
        obs["P"][i] = (0.5 * (fx.mom[:, :, n // 2 - 1] + fx.mom[:, :, n // 2]))[..., :2]
        obs["t"][i], obs["r"][i], obs["v"][i] = t, sphere.r, sphere.v
    events = sorted((e for s in scripts for e in s.events if e["t"] < T), key=lambda e: e["t"])
    digest = hashlib.sha256(b"".join(obs[k].tobytes() for k in ("t", "F", "P", "r", "v"))).hexdigest()
    labels = {
        "generator_version": GENERATOR_VERSION,
        "scenario": scenario,
        "seed": seed,
        "T": T,
        "frame_hz": FRAME_HZ,
        "flux": {k: getattr(fx, k) for k in KEYS},
        "scenario_params": asdict(sc),
        "obs_sha256": digest,
        "events": events,
    }
    return obs, labels


def save(obs, labels, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(stem.with_suffix(".npz"), **obs)
    stem.with_suffix(".labels.json").write_text(json.dumps(labels, indent=1))


def load_obs(stem: Path) -> dict:
    """Observations only: labels are in a separate file that this function never opens."""
    with np.load(Path(stem).with_suffix(".npz")) as z:
        return {k: z[k] for k in z.files}


def load_labels(stem: Path) -> dict:
    return json.loads(Path(stem).with_suffix(".labels.json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("data/wind"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T", type=float, default=60.0, help="seconds per trace")
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    a = ap.parse_args()
    for name in a.scenarios:
        obs, lab = generate(name, a.seed, a.T)
        save(obs, lab, a.out / f"{name}-s{a.seed}")
        print(f"{name}-s{a.seed}: {len(obs['t'])} frames, {len(lab['events'])} events, sha256 {lab['obs_sha256'][:12]}")


if __name__ == "__main__":
    main()
