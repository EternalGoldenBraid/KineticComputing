"""Differentiable rollout of the 12-state sphere model (WP7.4, proposal), as an energy over an explicit latent trajectory.

Needs the optional dependency group `diff` (torch, CPU). `predict.py` (numpy) is the reference these functions are tested
against. The weak-constraint (multiple-shooting) form keeps the local prediction errors as values:

    e_k = x_k - f(x_{k-1}; theta, u_k),   k = 1..h,   x_0 observed
    E(theta, x_1:h) = sum_k 0.5 e_k^T Q^-1 e_k + target(theta, x_1:h)

Two ways to a gradient on theta, with the same energy:
  1. `grad_bptt`: set x_1:h to the forward rollout (all e_k = 0) and differentiate the target through time.
  2. `infer_latents` + `grad_local`: relax x_1:h by descending E (inference), then take dE/dtheta at the relaxed x. Each
     term e_k depends on theta only through its own f(x_{k-1}), so no gradient crosses time steps.

Targets. kind='coast' (drive zero, primary): the stopping point x_h's r + (mass/gamma) v at the cue, sd `s_stop`; the tail
term makes it nearly independent of the horizon once the flux force has died away. kind='held' (secondary): the mean part
of the KL trajectory loss of `predict.default_target` (covariances are not propagated here).
"""

from dataclasses import dataclass, field, fields, replace

import numpy as np
import torch

from .predict import D, Z, Theta, default_target

torch.set_default_dtype(torch.float64)
NAMES = tuple(f.name for f in fields(Theta))


def to_vec(theta: Theta) -> torch.Tensor:
    return torch.tensor([getattr(theta, n) for n in NAMES])


def from_vec(v) -> Theta:
    return Theta(**{n: float(x) for n, x in zip(NAMES, v)})


def step(x, u, th, dt: float):
    """Torch twin of `predict.step`; x (..., 12), u (..., 3), th the parameter vector in NAMES order."""
    rho, gs, ks, kap, m, g = th
    r, v, F, P = x[..., 0:3], x[..., 3:6], x[..., 6:9], x[..., 9:12]
    P = (rho * P + dt * (kap * u - ks * F)) / (rho + gs * dt)
    F = F + dt * P
    v = v + dt * (F - g * v) / m
    r = r + dt * v
    return torch.cat([r, v, F, P], -1)


def rollout(th, x0, u, dt: float, h: int):
    """Forward mean rollout, (h, 12); u (h, 3) or None for coasting. Differentiable in th."""
    x, out = x0, []
    for k in range(h):
        x = step(x, torch.zeros(3) if u is None else u[k], th, dt)
        out.append(x)
    return torch.stack(out)


@dataclass
class Loss:
    s_stop: float = 0.05  # sd of the stopping point about the cue
    w_held: float = 0.2  # weight of the held-input trajectory term relative to the coast term
    q: float = 1e-3  # sd of the one-step model error, same for every state component


def outputs(th, x):
    """z = (r, v, a), (..., 9)."""
    m, g = th[4], th[5]
    return torch.cat([x[..., 0:6], (x[..., 6:9] - g * x[..., 3:6]) / m], -1)


def target_term(th, x_traj, cue, kind: str, loss: Loss, h: int):
    if kind == "coast":
        xh = x_traj[-1]
        stop = xh[0:3] + th[4] / th[5] * xh[3:6]
        return 0.5 * ((stop - cue) ** 2).sum() / loss.s_stop**2
    tm, tc = default_target(cue.detach().numpy(), h)
    z = outputs(th, x_traj)
    inv = torch.from_numpy(1.0 / np.einsum("kii->ki", tc))
    return loss.w_held * 0.5 * (((z - torch.from_numpy(tm)) ** 2) * inv).sum()


def errors(th, x_traj, x0, u, dt: float):
    """Local prediction errors e_k = x_k - f(x_{k-1}), (h, 12)."""
    prev = torch.cat([x0[None], x_traj[:-1]])
    return x_traj - step(prev, u, th, dt)


def energy(th, x_traj, x0, u, cue, dt: float, kind: str = "coast", loss: Loss = Loss()):
    """E(theta, x_1:h) = sum_k 0.5 |e_k|^2 / q^2 + target term. u is (h, 3); use zeros for coasting."""
    e = errors(th, x_traj, x0, u, dt)
    return 0.5 * (e**2).sum() / loss.q**2 + target_term(th, x_traj, cue, kind, loss, len(x_traj))


def _inputs(window, kind):
    x0, cue = torch.as_tensor(window.x0, dtype=torch.float64), torch.as_tensor(window.cue, dtype=torch.float64)
    h = window.h
    u = torch.zeros(h, 3) if kind == "coast" or window.u is None else torch.as_tensor(window.u, dtype=torch.float64)
    return x0, cue, u


@dataclass
class Window:
    """One approach: the observed state x0 (12,), the cue (3,), the held drive u (h, 3) or None, horizon h at step dt."""

    x0: np.ndarray
    cue: np.ndarray
    u: np.ndarray | None = None
    h: int = 30
    dt: float = 1 / 30


def grad_bptt(theta: Theta, window: Window, kind: str = "coast", loss: Loss = Loss()) -> np.ndarray:
    """dL/dtheta in NAMES order by autodiff through the rolled-out trajectory (all e_k = 0)."""
    th = to_vec(theta).requires_grad_()
    x0, cue, u = _inputs(window, kind)
    x = rollout(th, x0, u, window.dt, window.h)
    target_term(th, x, cue, kind, loss, window.h).backward()
    return th.grad.numpy()


def rollout_loss(theta: Theta, window: Window, kind: str = "coast", loss: Loss = Loss()) -> float:
    """The target term at the forward rollout: the value `grad_bptt` differentiates."""
    th = to_vec(theta)
    x0, cue, u = _inputs(window, kind)
    return float(target_term(th, rollout(th, x0, u, window.dt, window.h), cue, kind, loss, window.h))


def infer_latents(theta: Theta, window: Window, kind: str = "coast", loss: Loss = Loss(), iters: int = 50, method: str = "lbfgs", lr: float = 1e-3):
    """Relax x_1:h by descending E at fixed theta, starting from the forward rollout; returns (x (h, 12), E).

    'lbfgs' converges in tens of iterations; 'gd' is plain gradient descent with step `lr` (slow: E is stiff when q is small).
    """
    th = to_vec(theta)
    x0, cue, u = _inputs(window, kind)
    x = rollout(th, x0, u, window.dt, window.h).detach().clone().requires_grad_()
    if method == "lbfgs":
        opt = torch.optim.LBFGS([x], lr=1.0, max_iter=iters, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            E = energy(th, x, x0, u, cue, window.dt, kind, loss)
            E.backward()
            return E

        opt.step(closure)
    else:
        for _ in range(iters):
            E = energy(th, x, x0, u, cue, window.dt, kind, loss)
            (g,) = torch.autograd.grad(E, x)
            with torch.no_grad():
                x -= lr * g
    return x.detach(), float(energy(th, x.detach(), x0, u, cue, window.dt, kind, loss))


def grad_local(theta: Theta, window: Window, x_traj, kind: str = "coast", loss: Loss = Loss()) -> np.ndarray:
    """dE/dtheta at fixed latents x_1:h: each e_k contributes through its own f(x_{k-1}) only."""
    th = to_vec(theta).requires_grad_()
    x0, cue, u = _inputs(window, kind)
    energy(th, torch.as_tensor(x_traj), x0, u, cue, window.dt, kind, loss).backward()
    return th.grad.numpy()



def kinds_of(window: Window, loss: Loss = Loss()) -> tuple:
    """Branches of a window: the coast branch always (primary), the held branch when a drive is given and w_held > 0."""
    return ("coast",) + (("held",) if window.u is not None and loss.w_held > 0 else ())


def init_latents(theta: Theta, window: Window, loss: Loss = Loss()) -> dict:
    """Latent trajectories x_1:h per branch, started at the forward rollout (all e_k = 0)."""
    th = to_vec(theta)
    out = {}
    for kind in kinds_of(window, loss):
        x0, _, u = _inputs(window, kind)
        out[kind] = rollout(th, x0, u, window.dt, window.h).detach()
    return out


def shift_latents(theta: Theta, xs: dict, window: Window) -> dict:
    """Warm start for the next frame: drop the first latent and append one forward step; `window` holds the new drive."""
    th = to_vec(theta)
    out = {}
    for kind, x in xs.items():
        _, _, u = _inputs(window, kind)
        last = step(x[-1], u[-1], th, window.dt)
        out[kind] = torch.cat([x[1:], last[None]])
    return out


def _update_theta(theta, g, eta, lam, theta0, names, max_rel_step, trust):
    """Log-parameter step -eta * (dL/dlog theta + lam log(theta/theta0)), rate-limited and kept in a trust region about theta0."""
    new, clipped = {}, False
    for n in names:
        i = NAMES.index(n)
        x, x0 = getattr(theta, n), getattr(theta0, n)
        raw = -eta * (g[i] * x + lam * np.log(x / x0))
        d = float(np.clip(raw, -max_rel_step, max_rel_step))
        y = float(np.clip(x * np.exp(d), x0 * (1 - trust), x0 * (1 + trust)))
        clipped |= abs(raw) > max_rel_step or y != x * np.exp(d)
        new[n] = y
    return replace(theta, **new), clipped


def joint_step(
    theta: Theta,
    xs: dict,
    window: Window,
    eta_x: float,
    eta_theta: float,
    lam: float = 0.0,
    theta0: Theta | None = None,
    names=("gamma", "rho", "gamma_s", "k_s"),
    max_rel_step: float = 0.02,
    trust: float = 0.5,
    loss: Loss = Loss(),
):
    """One joint predictive-coding iteration: x <- x - eta_x q^2 dE/dx and theta <- theta - eta_theta dE/dtheta, together.

    Both gradients are taken at the same (x, theta) from the energy, theta's from the local errors only. eta_x is in units of
    q^2 / stiffness, so eta_x below about 0.5 is stable; eta_theta should be much smaller (timescale separation), see the
    WP7.4 page. theta moves in log-parameters, rate-limited per call to `max_rel_step` and kept within `trust` of theta0.
    Returns (new theta, new latents, E, info). Iterations run across frames: warm-start xs with `shift_latents`.
    """
    th = to_vec(theta).requires_grad_()
    new_x, gsum, E = {}, np.zeros(len(NAMES)), 0.0
    for kind, x in xs.items():
        x0, cue, u = _inputs(window, kind)
        x = x.detach().clone().requires_grad_()
        e = energy(th, x, x0, u, cue, window.dt, kind, loss)
        gx, gth = torch.autograd.grad(e, [x, th])
        new_x[kind] = (x - eta_x * loss.q**2 * gx).detach()
        gsum += gth.numpy()
        E += float(e.detach())
    new, clipped = _update_theta(theta, gsum, eta_theta, lam, theta0 or theta, names, max_rel_step, trust)
    return new, new_x, E, {"grad": dict(zip(NAMES, gsum)), "clipped": clipped}


def adapt_step(
    theta: Theta,
    window: Window,
    lr: float,
    lam: float,
    theta0: Theta,
    mode: str = "pc",
    xs: dict | None = None,
    names=("gamma", "rho", "gamma_s", "k_s"),
    max_rel_step: float = 0.02,
    trust: float = 0.5,
    loss: Loss = Loss(),
    eta_x: float = 0.3,
):
    """One online update from a window; returns (new Theta, latents, info). Not wired into the app.

    mode 'bptt': theta moves along the autodiff gradient of the rolled-out loss. mode 'pc': one `joint_step` with
    eta_theta = lr; pass the returned latents back as `xs` (after `shift_latents` for a new frame) so the relaxation runs
    across calls. Parameters outside `names` are untouched. Freeze, reset and window choice belong to the caller.
    """
    if mode == "bptt":
        g = sum(grad_bptt(theta, window, k, loss) for k in kinds_of(window, loss))
        new, clipped = _update_theta(theta, g, lr, lam, theta0, names, max_rel_step, trust)
        return new, xs, {"grad": dict(zip(NAMES, g)), "clipped": clipped}
    if mode != "pc":
        raise ValueError(f"mode must be 'bptt' or 'pc', not {mode!r}")
    xs = init_latents(theta, window, loss) if xs is None else xs
    new, xs, E, info = joint_step(theta, xs, window, eta_x, lr, lam, theta0, names, max_rel_step, trust, loss)
    return new, xs, {**info, "energy": E}
