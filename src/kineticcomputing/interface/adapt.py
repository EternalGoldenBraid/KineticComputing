"""Online adaptation of the substrate parameters during deliberate approaches (WP7.4, proposal).

One predictive-coding (or BPTT) step per frame on a window built from the live state, using Cairn's `predict_diff`
(torch, optional `diff` group, imported on first use). Only kappa, rho, gamma_s, k_s move, in log-parameters, rate-limited
and kept within +-50 % of the baseline theta0. The sphere's mass and damping are never touched. Adaptation runs only while a
cue is on, tracking is valid and the sphere moves toward the cue; it freezes itself when a parameter reaches the trust
bound or the prediction becomes non-finite. Positions only; nothing here sees a camera frame.
"""

import numpy as np

NAMES = ("kappa", "rho", "gamma_s", "k_s")
TRUST, H, DT, EVERY = 0.5, 30, 1 / 30, 4  # a step every EVERY approach frames


class Adapter:
    def __init__(self, mode: str = "off", lr: float = 0.01, lam: float = 0.01):
        self.mode = mode if mode in ("pc", "bptt") else "off"
        self.pref = self.mode if self.mode != "off" else "pc"
        self.lr, self.lam = lr, lam
        self.state = "on" if self.mode != "off" else "off"  # off | on | frozen
        self.theta0 = self.theta = None
        self.xs = None
        self.trial, self.loss_start, self.loss_now, self.steps, self.event = -1, None, None, 0, ""
        self._live = False
        self.trace = []  # per applied step: parameter / baseline for NAMES
        self.history = []  # (trial, loss at the first window, loss at the last window)

    def theta_of(self, fx, sphere):
        from .predict import Theta

        return Theta(fx.rho, fx.gamma_s, fx.k_s, fx.kappa * fx.gain_mod, sphere.mass, sphere.gamma)

    def apply(self, fx, th):
        fx.rho, fx.gamma_s, fx.k_s = th.rho, th.gamma_s, th.k_s
        fx.kappa = th.kappa / max(fx.gain_mod, 1e-6)

    def command(self, what: str, fx, sphere) -> str:
        if what == "on":
            if self.mode == "off":
                self.mode = self.pref
            self.state = "on"
        elif what == "off":
            self.state = "off"
        elif what == "freeze":
            if self.state != "off":
                self.state = "frozen"
        elif what == "baseline":
            self.theta0, self.xs = self.theta_of(fx, sphere), None
            return "baseline = present parameters"
        elif what == "reset":
            if self.theta0 is not None:
                self.apply(fx, self.theta0)
            self.theta, self.xs, self.loss_start, self.loss_now, self.steps, self.trace = None, None, None, None, 0, []
            return "parameters restored to the baseline"
        else:
            return "usage: adapt on|off|freeze|reset|baseline"
        return f"adapt {self.state} ({self.mode})"

    def _freeze(self, why):
        self.state, self.event, self.xs = "frozen", "frozen: " + why, None

    def update(self, fx, sphere, loop, valid: bool, calibrating: bool = False):
        """One adaptation step if conditions allow; returns a message when something noteworthy happened."""
        approach = False
        if self.state == "on" and valid and not calibrating and loop.used and loop.state == "cue_on":
            d = loop.cue - sphere.r
            n, s = np.linalg.norm(d), np.linalg.norm(sphere.v)
            approach = s > 0.05 and n > 1e-6 and float(sphere.v @ d) / (s * n) > 0.3
        if loop.index != self.trial:
            if self.loss_start is not None:
                self.history.append({"trial": self.trial, "loss_first": round(self.loss_start, 2), "loss_last": round(self.loss_now, 2)})
            self.trial, self.loss_start = loop.index, None
        if not approach:
            self._live, self.xs = False, None
            return None
        if fx.dynamics != "second" or fx.rho <= 0:
            self._freeze("needs the second-order substrate (rho > 0)")
            return self.event
        self._n = getattr(self, "_n", 0) + 1
        if self._n % EVERY:
            return None
        from . import predict_diff as PD

        th = self.theta_of(fx, sphere)
        if self.theta0 is None:
            self.theta0 = th
        drive = fx.sample(sphere.r, fx.drive) * fx.gain_mod if fx.substrate == "spatial" else fx.shape(fx.v_mean)
        x0 = np.concatenate([sphere.r, sphere.v, fx.force(sphere.r), fx.sample(sphere.r, fx.mom) if fx.substrate == "spatial" else fx.pmom])
        win = PD.Window(x0, np.asarray(loop.cue, float), np.tile(np.asarray(drive, float), (H, 1)), H, DT)
        if self.mode == "pc" and self.xs is not None and self._live:
            self.xs = PD.shift_latents(th, self.xs, win)
        new, self.xs, info = PD.adapt_step(th, win, self.lr, self.lam, self.theta0, self.mode, self.xs if self._live else None, names=NAMES, trust=TRUST)
        self._live = True
        loss = PD.rollout_loss(new, win, "coast")
        vals = [getattr(new, n) for n in NAMES]
        if not np.all(np.isfinite(vals)) or not np.isfinite(loss):
            self._freeze("non-finite prediction")
            return self.event
        edge = [n for n in NAMES if abs(getattr(new, n) / getattr(self.theta0, n) - 1) >= TRUST - 1e-6]
        self.apply(fx, new)
        self.theta, self.loss_now, self.steps = new, loss, self.steps + 1
        self.trace = (self.trace + [tuple(getattr(new, n) / getattr(self.theta0, n) for n in NAMES)])[-300:]
        if self.loss_start is None:
            self.loss_start = loss
        if edge:
            self._freeze(f"{', '.join(edge)} reached the trust bound")
            return self.event
        return None

    def drift(self, fx):
        """Percent change of each adapted parameter from the baseline."""
        if self.theta0 is None:
            return {}
        th = self.theta_of(fx, type("S", (), {"mass": 1.0, "gamma": 1.5})())
        return {n: 100 * (getattr(th, n) / getattr(self.theta0, n) - 1) for n in NAMES if getattr(self.theta0, n)}

    def badge(self, fx) -> str:
        if self.state == "off":
            return ""
        txt = "ADAPTING" if self.state == "on" else "FROZEN"
        if self.loss_now is not None and self.loss_start is not None:
            txt += f" loss {self.loss_start:.0f}>{self.loss_now:.0f}"
        d = " ".join(f"{n} {v:+.0f}%" for n, v in self.drift(fx).items() if abs(v) >= 1)
        return txt + (f" [{d}]" if d else "")
