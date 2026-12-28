"""Predictive Coding Network (PCN) above a frozen vocal-tract / cochlea plant.

Treats the pretrained audio decoder + encoder as a non-differentiable physical plant:
- Predict expected sensory latent (efference copy): z_hat = g_theta(x)
- Emit motor command z_out (from x / active inference) -> plant -> z_heard
- Compute precision-weighted prediction error: eps = pi * (z_heard - z_hat)
- Update internal state x (inference) and local weights theta (learning) without
  backpropagating through the frozen audio codec.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class PCNStepResult:
    """Telemetry from one online predictive-coding sensorimotor settling step."""

    step: int
    z_out: torch.Tensor
    z_hat: torch.Tensor
    z_heard: torch.Tensor
    pred_error_mse: float
    cycle_mse: float
    free_energy: float


class SensorimotorPCN(nn.Module):
    """Two-level predictive coding hierarchy over a D-dimensional audio latent space.

    Level 1 (intent/hidden state): x in R^H
    Level 0 (sensory/motor latent): z in R^D

    Generative prediction:
        z_hat = W_g @ tanh(x) + b_g
    Motor command (active inference with residual motor offset m):
        z_out = z_hat + m

    When the physical plant returns z_heard = Enc(Dec(z_out)):
    - Sensory prediction error: e_s = pi_s * (z_heard - z_hat)
    - Cycle / reafferent error: e_c = z_heard - z_out
    - Prior error on x:         e_p = pi_p * (x - x_prior)
    - Local state update:       x <- x + lr_x * ((W_g^T @ e_s) * (1 - tanh(x)^2) - e_p)
    - Local active-motor nudge: m <- (1 - decay_m) * m + lr_m * (z_heard - z_out)
    - Local Hebbian weight update:
        W_g <- W_g + lr_w * outer(e_s, tanh(x))
        b_g <- b_g + lr_w * e_s
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 16,
        precision_sensory: float = 1.0,
        precision_prior: float = 0.05,
        lr_x: float = 0.25,
        lr_m: float = 0.35,
        lr_w: float = 0.05,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.precision_sensory = precision_sensory
        self.precision_prior = precision_prior
        self.lr_x = lr_x
        self.lr_m = lr_m
        self.lr_w = lr_w

        gen = torch.Generator().manual_seed(seed)
        self.W_g = nn.Parameter(
            torch.randn(latent_dim, hidden_dim, generator=gen) * (0.5 / (hidden_dim**0.5)),
            requires_grad=False,
        )
        self.b_g = nn.Parameter(torch.zeros(latent_dim), requires_grad=False)
        # Temporal dynamics: predicts x_{t+1} from tanh(x_t) via local Hebbian learning
        self.W_trans = nn.Parameter(
            torch.eye(hidden_dim) * 0.5,
            requires_grad=False,
        )
        self.b_trans = nn.Parameter(torch.zeros(hidden_dim), requires_grad=False)
        # Local linear plant Jacobian: z_heard ~= z_out @ J_plant.T + b_plant (identity prior)
        self.J_plant = nn.Parameter(torch.eye(latent_dim), requires_grad=False)
        self.b_plant = nn.Parameter(torch.zeros(latent_dim), requires_grad=False)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Generative prediction z_hat from hidden state x: `(T, H)` -> `(T, D)`."""
        return torch.tanh(x) @ self.W_g.T + self.b_g

    def predict_next_belief(self, x_prev: torch.Tensor) -> torch.Tensor:
        """Temporal prediction of `x_{t+1}` from `x_t`: `(..., H)` -> `(..., H)`."""
        return torch.tanh(x_prev) @ self.W_trans.T + self.b_trans

    @torch.no_grad()
    def calibrate_plant_jacobian(
        self,
        z_in: torch.Tensor,
        z_out_heard: torch.Tensor,
        ridge: float = 1e-2,
    ) -> float:
        """Estimate local plant Jacobian `J_plant` (`z_heard ≈ z_in @ J_plant.T + b_plant`).

        Uses closed-form ridge regression over `(z_in, z_out_heard)` babble pairs — zero
        backprop through the frozen codec. Returns fitted R^2 on the calibration pairs.
        """
        D = self.latent_dim
        X = torch.cat([z_in, torch.ones(z_in.shape[0], 1, dtype=z_in.dtype, device=z_in.device)], dim=1)
        reg = ridge * torch.eye(D + 1, dtype=z_in.dtype, device=z_in.device)
        reg[-1, -1] = 0.0
        W = torch.linalg.solve(X.T @ X + reg, X.T @ z_out_heard)  # (D+1, D)
        self.J_plant.copy_(W[:D].T)
        self.b_plant.copy_(W[D])
        pred = z_in @ self.J_plant.T + self.b_plant
        ss_res = (z_out_heard - pred).pow(2).sum()
        ss_tot = (z_out_heard - z_out_heard.mean(dim=0, keepdim=True)).pow(2).sum().clamp_min(1e-8)
        return float(1.0 - ss_res / ss_tot)

    @torch.no_grad()
    def settle_step(
        self,
        step: int,
        x: torch.Tensor,
        x_prior: torch.Tensor,
        motor_offset: torch.Tensor,
        plant_fn,
        learn_weights: bool = True,
        trim: int = 2,
    ) -> tuple[torch.Tensor, torch.Tensor, PCNStepResult]:
        """Run one local predictive-coding inference + action + learning step.

        Args:
            x: `(T, H)` current internal state trajectory.
            x_prior: `(T, H)` top-down intent prior.
            motor_offset: `(T, D)` active-inference motor adjustment.
            plant_fn: Callable `(T, D) -> (T, D)` mapping emitted `z_out` to heard `z_heard`.
        """
        z_hat = self.predict(x)
        z_out = torch.clamp(z_hat + motor_offset, -2.5, 2.5)
        z_heard = plant_fn(z_out)

        T = min(z_out.shape[0], z_heard.shape[0])
        sl = slice(trim, T - trim) if trim > 0 and T > 2 * trim else slice(0, T)

        e_s = self.precision_sensory * (z_heard[:T] - z_hat[:T])
        e_c = z_heard[:T] - z_out[:T]
        e_p = self.precision_prior * (x[:T] - x_prior[:T])

        # Free energy (precision-weighted squared errors on interior frames)
        pred_mse = float((z_heard[sl] - z_hat[sl]).pow(2).mean())
        cyc_mse = float(e_c[sl].pow(2).mean())
        fe = float(
            0.5 * self.precision_sensory * pred_mse
            + 0.5 * self.precision_prior * (x[sl] - x_prior[sl]).pow(2).mean()
        )

        # 1. Local state inference update (update x to explain sensory input + respect prior)
        h = torch.tanh(x[:T])
        dx = (e_s @ self.W_g) * (1.0 - h * h) - e_p
        x_next = x.clone()
        x_next[:T] = x[:T] + self.lr_x * dx

        # 2. Active-inference motor update: steer z_heard toward predicted z_hat
        # (assuming positive local plant gain, decrease motor command when z_heard > z_hat)
        m_next = motor_offset.clone()
        m_next[:T] = 0.90 * motor_offset[:T] - self.lr_m * (z_heard[:T] - z_hat[:T])

        # 3. Local Hebbian-style generative weight update (no global backprop)
        if learn_weights:
            h_in = h[sl]
            e_in = e_s[sl]
            n = max(h_in.shape[0], 1)
            self.W_g.add_(self.lr_w * (e_in.T @ h_in) / n)
            self.b_g.add_(self.lr_w * e_in.mean(dim=0))

        return (
            x_next,
            m_next,
            PCNStepResult(
                step=step,
                z_out=z_out,
                z_hat=z_hat,
                z_heard=z_heard[:T],
                pred_error_mse=pred_mse,
                cycle_mse=cyc_mse,
                free_energy=fe,
            ),
        )

    @torch.no_grad()
    def perceive(
        self,
        z_target: torch.Tensor,
        n_steps: int = 40,
        learn_weights: bool = True,
        trim: int = 2,
        precision_temporal: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
        """Passive listening (mouth closed): settle internal belief `x` to track `z_target`.

        Args:
            z_target: `(T, D)` external sensory latent stream (e.g. `RAVE.encode(human_wav)`).
            n_steps: Number of local PC inference (+ optional Hebbian weight) iterations.
            precision_temporal: Weight on temporal prediction `x_t ≈ W_trans @ tanh(x_{t-1})`.
        Returns:
            `(x_settled, z_hat, mse_history)` where `x_settled` has shape `(T, H)`.
        """
        T = z_target.shape[0]
        sl = slice(trim, T - trim) if trim > 0 and T > 2 * trim else slice(0, T)
        x = torch.zeros(T, self.hidden_dim, dtype=z_target.dtype, device=z_target.device)
        mse_history: list[float] = []

        for _ in range(n_steps):
            z_hat = self.predict(x)
            e_s = self.precision_sensory * (z_target - z_hat)
            mse_history.append(float((z_target[sl] - z_hat[sl]).pow(2).mean()))

            h = torch.tanh(x)
            dx = (e_s @ self.W_g) * (1.0 - h * h) - self.precision_prior * x

            if precision_temporal > 0.0 and T > 1:
                x_pred_next = self.predict_next_belief(x[:-1])
                e_t = precision_temporal * (x[1:] - x_pred_next)
                dx[1:] -= e_t
                dx[:-1] += (e_t @ self.W_trans) * (1.0 - h[:-1] * h[:-1])

            x = x + self.lr_x * dx

            if learn_weights:
                h_in = h[sl]
                e_in = e_s[sl]
                n = max(h_in.shape[0], 1)
                self.W_g.add_(self.lr_w * (e_in.T @ h_in) / n)
                self.b_g.add_(self.lr_w * e_in.mean(dim=0))
                if precision_temporal > 0.0 and T > 2:
                    h_prev = torch.tanh(x[:-1])
                    e_t_raw = x[1:] - self.predict_next_belief(x[:-1])
                    self.W_trans.add_(self.lr_w * (e_t_raw.T @ h_prev) / max(T - 1, 1))
                    self.b_trans.add_(self.lr_w * e_t_raw.mean(dim=0))

        z_hat = self.predict(x)
        mse_history.append(float((z_target[sl] - z_hat[sl]).pow(2).mean()))
        return x, z_hat, mse_history

    @torch.no_grad()
    def imitate_step(
        self,
        step: int,
        x_intent: torch.Tensor,
        z_target: torch.Tensor,
        motor_offset: torch.Tensor,
        plant_fn,
        trim: int = 2,
        use_jacobian: bool = True,
    ) -> tuple[torch.Tensor, PCNStepResult]:
        """Active-inference vocal imitation (mouth open) against an external sensory target.

        Emits `z_out = predict(x_intent) + motor_offset` through the frozen plant, hears
        `z_heard`, and updates `motor_offset` locally via `J_plant.T` (or identity) to
        reduce `||z_heard - z_target||^2` with zero backprop through the codec.
        """
        z_hat = self.predict(x_intent)
        z_out = torch.clamp(z_hat + motor_offset, -3.5, 3.5)
        z_heard = plant_fn(z_out)

        T = min(z_out.shape[0], z_heard.shape[0], z_target.shape[0])
        sl = slice(trim, T - trim) if trim > 0 and T > 2 * trim else slice(0, T)

        err_target = z_heard[:T] - z_target[:T]
        imit_mse = float(err_target[sl].pow(2).mean())
        cyc_mse = float((z_heard[:T] - z_out[:T])[sl].pow(2).mean())
        fe = float(0.5 * self.precision_sensory * imit_mse)

        # Active inference via local plant Jacobian transpose (handles sign/coupling!)
        grad_m = err_target @ self.J_plant if use_jacobian else err_target
        m_next = motor_offset.clone()
        m_next[:T] = 0.88 * motor_offset[:T] - self.lr_m * grad_m

        return (
            m_next,
            PCNStepResult(
                step=step,
                z_out=z_out[:T],
                z_hat=z_hat[:T],
                z_heard=z_heard[:T],
                pred_error_mse=imit_mse,
                cycle_mse=cyc_mse,
                free_energy=fe,
            ),
        )
