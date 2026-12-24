"""Cue and trial loop for the app (WP7.4): a target for the user to steer the sphere onto, and a streaming log of each trial.

The cue is for the training and evaluation loop only: it exerts no force and is never an input to Flux. The log is JSON
lines, one per frame, in a schema shared with the synthetic-user generator:

    {"trial": int, "t": s, "cue": [3], "r": [3], "v": [3], "X": [N, 3] normalised node positions, "m": [N] presence,
     "theta": {"inertia", "damping", "restoring_pull", "wave_speed", "push_gain"}, "event": "start|cue_on|acquired|timeout|lost|rest" | null,
     "meta": {"select", "slots"}}

Only node positions and numbers are written, never camera frames. Frames between the first rest and the first cue carry
trial 0 and cue [0, 0, 0]; during a rest the cue is the one just finished. A skipped trial ends with event "rest".
For several slots, X and m are those of the first occupied slot and meta.slots gives the capacity.

State machine: rest -> (start, cue_on) -> acquired | timeout | lost -> rest. A trial is the frames from "start" to the end
of the following rest.
"""

import json
from pathlib import Path

import numpy as np

THETA = ("inertia", "damping", "restoring_pull", "wave_speed", "push_gain")
KEYS = ("trial", "t", "cue", "r", "v", "X", "m", "theta", "event", "meta")
EVENTS = ("start", "cue_on", "acquired", "timeout", "lost", "rest")
VOLUME = 0.7  # cue positions are drawn from [-VOLUME, VOLUME]^3, inside the cube of half-side 1


class TrialLoop:
    """Trial state machine, driven once per frame with the sphere position and whether the body is tracked."""

    def __init__(self, n: int = 0, radius: float = 0.15, hold: float = 0.3, timeout: float = 8.0, rest: float = 1.5, grace: float = 0.3, seed: int = 0):
        self.n, self.radius, self.hold, self.timeout, self.rest, self.grace = n, radius, hold, timeout, rest, grace
        self.rng = np.random.default_rng(seed)
        self.enabled, self.state, self.index = False, "off", 0
        self.cue, self.results, self._last_r = np.zeros(3), [], np.zeros(3)
        self.cells, self.cue_cell = None, None  # planar mode: a hexgrid.Cells; the cue is then a cell and 'acquired' means the sphere stays inside it
        self._t_state, self._pending, self._inside, self._lost = 0.0, None, None, None

    def start(self, t: float, n: int | None = None) -> None:
        self.n = self.n if n is None else n
        self.enabled, self.state, self.index, self.results = True, "rest", 0, []
        self.cue = np.zeros(3)
        self._t_state, self._pending = t, "rest"

    def stop(self) -> None:
        self.enabled, self.state, self._pending = False, "off", None

    def skip(self, t: float) -> None:
        """End the running trial without an outcome (or cut a rest short)."""
        if self.state == "cue_on":
            self._end(t, "skipped", np.linalg.norm(self._last_r - self.cue))
        elif self.state == "rest":
            self._t_state = -np.inf

    def restart_cue(self, t: float) -> None:
        """Same cue, fresh clock and hold (the sphere was reset to the centre)."""
        if self.state == "cue_on":
            self._t_state, self._inside, self._lost = t, None, None

    @property
    def used(self) -> bool:
        """The loop owns the cue (running or finished); the app's free-running cues are off."""
        return self.state != "off"

    @property
    def cue_visible(self) -> bool:
        return self.state == "cue_on"

    @property
    def done(self) -> bool:
        return self.state == "done"

    def counts(self) -> dict:
        return {k: sum(r["outcome"] == k for r in self.results) for k in ("acquired", "timeout", "lost", "skipped")}

    def left(self, t: float) -> float:
        return max(self.timeout - (t - self._t_state), 0.0) if self.state == "cue_on" else 0.0

    def hud(self) -> str:
        if not self.enabled:
            return "trials done" if self.done else ""
        c = self.counts()
        total = f"/{self.n}" if self.n else ""
        phase = "cue on" if self.state == "cue_on" else "rest, hold still"
        return f"trial {max(self.index, 1)}{total} {phase}   reached {c['acquired']}  timeout {c['timeout']}  lost {c['lost']}"

    def _end(self, t: float, outcome: str, dist: float) -> str:
        self.results.append({"trial": self.index, "outcome": outcome, "time": t - self._t_state, "final_distance": float(dist)})
        self.state, self._t_state, self._pending = "rest", t, "rest"
        return outcome

    def step(self, t: float, r, tracked: bool = True) -> str | None:
        """Advance to time t; returns this frame's event (one of EVENTS) or None."""
        r = np.asarray(r, float)
        self._last_r = r
        if not self.enabled:
            return None
        ev, self._pending = self._pending, None
        if self.state == "rest":
            if t - self._t_state < self.rest:
                return ev
            if self.n and self.index >= self.n:
                self.enabled, self.state = False, "done"
                return ev
            while True:
                if self.cells is not None:
                    self.cue_cell = int(self.rng.integers(len(self.cells.lat.centres)))
                    self.cue = np.append(self.cells.lat.centres[self.cue_cell], 0.0)
                else:
                    self.cue = self.rng.uniform(-VOLUME, VOLUME, 3)
                if np.linalg.norm(self.cue - r) > (0.5 if self.cells is not None else 0.7):
                    break
            self.index += 1
            self.state, self._t_state, self._inside, self._lost, self._pending = "cue_on", t, None, None, "cue_on"
            return "start"
        d = float(np.linalg.norm(r - self.cue))
        if not tracked:
            self._lost = t if self._lost is None else self._lost
            if t - self._lost >= self.grace:
                return self._end(t, "lost", d)
        else:
            self._lost = None
        if (self.cells.cell_of(r) == self.cue_cell) if self.cells is not None else d <= self.radius:
            self._inside = t if self._inside is None else self._inside
            if t - self._inside >= self.hold:
                return self._end(t, "acquired", d)
        else:
            self._inside = None
        if t - self._t_state >= self.timeout:
            return self._end(t, "timeout", d)
        return ev


def frame_record(loop: TrialLoop, t: float, r, v, X, m, theta: dict, event, meta: dict, extra: dict | None = None) -> dict:
    """`extra` adds fields after the shared schema (WP7.19: cue_cell, sphere_cell, p_top3 of the stop point, model)."""
    rd = lambda a, k=4: np.round(np.asarray(a, float), k).tolist()
    return {**{"trial": loop.index, "t": round(float(t), 4), "cue": rd(loop.cue), "r": rd(r), "v": rd(v),
            "X": [] if X is None else rd(X), "m": [] if m is None else rd(m, 2),
            "theta": {k: round(float(theta[k]), 4) for k in THETA}, "event": event, "meta": meta}, **(extra or {})}


class TrialLog:
    """Streams frame records to a .jsonl file; nothing is kept in memory."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f, self.n = open(self.path, "w"), 0

    def write(self, rec: dict) -> None:
        self._f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.n += 1
        if self.n % 60 == 0:
            self._f.flush()

    def close(self) -> None:
        self._f.close()


def log_path(name: str, root="data/trials") -> Path:
    import datetime

    return Path(root) / f"{datetime.date.today():%Y-%m-%d}-{name}.jsonl"


def frames(path):
    """Every frame record of a log, streamed."""
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load(path):
    """Yield one dict per trial: {"trial", "cue", "outcome", "frames": [...]} streamed, one trial in memory at a time.

    `outcome` is the acquired / timeout / lost event of the trial, or None when it was skipped or cut off.
    """
    cur = None
    for rec in frames(path):
        if cur is None or rec["trial"] != cur["trial"]:
            if cur is not None:
                yield cur
            cur = {"trial": rec["trial"], "cue": rec["cue"], "outcome": None, "frames": []}
        cur["frames"].append(rec)
        if rec["event"] in ("acquired", "timeout", "lost"):
            cur["outcome"] = rec["event"]
    if cur is not None:
        yield cur


class ReachScript:
    """Synthetic user for the camera-free loop: gets the virtual hand behind the sphere, then pushes it toward the cue.

    The push is local (felt near the hand) and driven by velocity, so the hand moves at about the saturation speed and
    stops pushing when the sphere is closing on the cue (the hand cannot brake it). Same interface as devpanel.Script plus
    `analog(t)`; `where()` returns the hand position in plane coordinates (None if unknown). The deflection is a position
    command integrated here from the measured hand position, so the gauge between command and plane does not matter.
    AvatarInput centres the hand for such a script. Not a model of a human.
    """

    PUSH, REPOSITION = 0.6, 1.5  # deflection rate (1/s): the push toward the cue (about the saturation speed), and getting behind the sphere
    COAST_DIST = 0.1  # stop pushing this close to the cue (plus 2 s of the closing speed)
    BEHIND = 0.12  # plane units the hand waits behind the sphere, opposite the cue

    def __init__(self, loop: TrialLoop, sphere, where=None):
        self.loop, self.sphere, self.where = loop, sphere, where
        self.holds, self.taps = [], []
        self.d, self._t, self.pushing = np.zeros(3), None, False

    def held(self, t: float) -> set:
        return set()

    def due(self, t: float) -> list:
        return []

    def analog(self, t: float) -> np.ndarray:
        dt = 0.0 if self._t is None else min(t - self._t, 0.1)
        self._t = t
        hand = None if self.where is None else self.where()
        if not self.loop.cue_visible or hand is None:
            return self.d.copy()
        r, e = self.sphere.r[:2], self.loop.cue[:2] - self.sphere.r[:2]
        n = float(np.linalg.norm(e))
        if n < 1e-6:
            return self.d.copy()
        u = e / n
        behind = float((r - hand) @ u)  # > 0: the hand is on the far side of the sphere from the cue
        side = float(np.linalg.norm((hand - r) - ((hand - r) @ u) * u))
        if not self.pushing and behind > 0.05 and side < 0.1:
            self.pushing = True
        elif self.pushing and (behind < -0.15 or side > 0.25):  # the hand got ahead of the sphere or left it: start over
            self.pushing = False
        if self.pushing:
            closing = float(self.sphere.v[:2] @ u)  # coast once the sphere is on its way (the hand cannot brake it)
            target, rate = (hand, 0.0) if n < self.COAST_DIST + 2.0 * closing else (hand + u, self.PUSH)
        else:
            target, rate = r - self.BEHIND * u, self.REPOSITION
        gap = target - hand
        step = gap / max(float(np.linalg.norm(gap)), 1e-9) * rate * dt
        self.d[:2] = np.clip(self.d[:2] + step, -1.0, 1.0)
        return self.d.copy()
