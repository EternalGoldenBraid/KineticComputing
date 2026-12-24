"""Fist clutch and brake (WP7.21, proposal): closed-fist gestures from the 21 hand landmarks.

    left fist   clutch   the pointer is disengaged: gust gain fades to 0, the sphere coasts
    right fist  brake    extra damping while held: m r'' = G - grad U - (gamma + gamma_brake) r'

Curl score. Per finger (index, middle, ring, little) the ratio |tip - wrist| / |MCP - wrist| is about 2 for an open
finger and below 1 for a curled one; it is a ratio of distances in one frame, so it is scale free and needs no
calibration or frame history. `curl` maps it linearly between `r_open` and `r_closed` to [0, 1] and averages the four
fingers (the thumb is ignored). Works on world (metres) or normalised image landmarks, 2D or 3D.

Hysteresis and debounce. A hand becomes a fist once curl > `on` has held for `debounce` seconds, and stops being one
once curl < `off` has held for `debounce` seconds (on > off), so tracking noise around one threshold does not toggle it.
A hand that is not seen is not a fist.

Handedness. Labels are MediaPipe's raw labels. `mirrored` has the convention of hand.MediaPipeHand: True if the image
given to the model was a mirror (selfie view), so the raw label already is the person's own hand; False if it was
the unflipped camera image, so the raw label is the opposite of the person's hand. "left" in FistState is the
person's own left hand. Nothing here reads a cue. Pure numpy.
"""

from dataclasses import dataclass

import numpy as np

WRIST = 0
MCP = (5, 9, 13, 17)
TIP = (8, 12, 16, 20)


def curl(lm, r_open: float = 1.8, r_closed: float = 0.9) -> float:
    """Mean curl of the four fingers in [0, 1] (0 open, 1 closed) from landmarks (21, 2 or 3)."""
    lm = np.asarray(lm, float)
    w = lm[WRIST]
    ratio = np.linalg.norm(lm[list(TIP)] - w, axis=1) / np.maximum(np.linalg.norm(lm[list(MCP)] - w, axis=1), 1e-9)
    return float(np.clip((r_open - ratio) / (r_open - r_closed), 0.0, 1.0).mean())


def person_hand(raw_label: str, mirrored: bool) -> str:
    """The person's own hand ('Left'/'Right', '' if unknown) from MediaPipe's raw label; see the module docstring."""
    if raw_label not in ("Left", "Right"):
        return ""
    return raw_label if mirrored else ("Right" if raw_label == "Left" else "Left")


@dataclass(frozen=True)
class FistState:
    left: bool = False
    right: bool = False


class Fist:
    """Hysteresis and debounce of one hand's fist."""

    def __init__(self, on: float = 0.7, off: float = 0.4, debounce: float = 0.08):
        if not off < on:
            raise ValueError("off must be below on")
        self.on, self.off, self.debounce = on, off, debounce
        self.state = False
        self._since = None

    def reset(self) -> None:
        self.state, self._since = False, None

    def update(self, t: float, score: float | None) -> bool:
        """score None = hand not seen (released at once)."""
        if score is None:
            self.reset()
            return False
        want = score > self.on if not self.state else not score < self.off
        if want == self.state:
            self._since = None
        else:
            self._since = t if self._since is None else self._since
            if t - self._since >= self.debounce:
                self.state, self._since = want, None
        return self.state


class FistTracker:
    """FistState per frame from the hands seen: hands = [(raw_label, landmarks), ...]."""

    def __init__(self, on: float = 0.7, off: float = 0.4, debounce: float = 0.08, mirrored: bool = False):
        self.mirrored = mirrored
        self.hands = {"Left": Fist(on, off, debounce), "Right": Fist(on, off, debounce)}

    def update(self, t: float, hands, mirrored: bool | None = None) -> FistState:
        m = self.mirrored if mirrored is None else mirrored
        scores = {"Left": None, "Right": None}
        for raw, lm in hands:
            side = person_hand(raw, m)
            if side and lm is not None:
                c = curl(lm)
                scores[side] = c if scores[side] is None else max(scores[side], c)
        out = {k: self.hands[k].update(t, scores[k]) for k in self.hands}
        return FistState(left=out["Left"], right=out["Right"])


class Ramp:
    """Gain in [0, 1] that moves toward 1 (engaged) or 0 at the rate 1/fade per second, so a force does not jump."""

    def __init__(self, fade: float = 0.1, gain: float = 1.0):
        self.fade, self.gain = fade, gain

    def __call__(self, dt: float, target: bool) -> float:
        goal = 1.0 if target else 0.0
        if self.fade <= 0:
            self.gain = goal
        else:
            self.gain += np.clip(goal - self.gain, -dt / self.fade, dt / self.fade)
        return self.gain


class ClutchBrake:
    """Per step, from a FistState: `pointer_gain` scales the gust (clutch: left fist fades it to 0), `brake_gain` scales
    gamma_brake (right fist fades it in)."""

    def __init__(self, fade: float = 0.1, brake_fade: float = 0.05, gamma_brake: float = 6.0):
        self.clutch = Ramp(fade)
        self.brake = Ramp(brake_fade, 0.0)
        self.gamma_brake = gamma_brake

    def step(self, dt: float, fist: FistState) -> tuple[float, float]:
        return self.clutch(dt, not fist.left), self.brake(dt, fist.right)

    def force(self, f, v, gust_f, pointer_gain: float, brake_gain: float):
        """Sphere force: other forces f plus the clutched gust gust_f, minus the extra damping. With the gains (1, 0)
        this is f + gust_f exactly (no extra operation), so the no-fist path is bit-identical."""
        out = f + gust_f if pointer_gain == 1.0 else f + pointer_gain * gust_f
        return out if brake_gain == 0.0 else out - brake_gain * self.gamma_brake * np.asarray(v, float)
