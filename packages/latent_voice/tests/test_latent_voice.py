"""Unit tests for the standalone latent-voice package (no model weights required)."""

from __future__ import annotations

import numpy as np
import torch

from latent_voice.loop import speak_and_hear
from latent_voice.losses import cycle_loss, manifold_metrics, mr_stft_loss
from latent_voice.pcn import SensorimotorPCN


def test_cycle_and_mr_stft_losses_are_differentiable() -> None:
    z_out = torch.randn(1, 8, 16, requires_grad=True)
    z_heard = z_out * 0.8 + 0.1
    loss = cycle_loss(z_out, z_heard, trim=2)
    loss.backward()
    assert loss.item() > 0.0
    assert z_out.grad is not None and z_out.grad.norm().item() > 0.0

    wav = torch.randn(1, 4096, requires_grad=True)
    ref = torch.randn(1, 4096)
    stft_l = mr_stft_loss(wav, ref)
    stft_l.backward()
    assert stft_l.item() > 0.0
    assert wav.grad is not None and wav.grad.norm().item() > 0.0


def test_manifold_metrics_zero_distance_on_manifold() -> None:
    M = torch.randn(32, 16)
    m = manifold_metrics(M[:4], M)
    assert m["d_nn_mean"] < 1e-5
    assert m["cos_nn_mean"] > 0.999


def test_sensorimotor_pcn_settles_without_plant_backprop() -> None:
    """PCN must reduce prediction error & free energy over a non-differentiable plant."""
    pcn = SensorimotorPCN(latent_dim=8, hidden_dim=12, lr_x=0.3, lr_m=0.3, lr_w=0.08, seed=7)
    x_prior = torch.randn(20, 12) * 0.5
    x = x_prior.clone()
    m_off = torch.zeros(20, 8)

    # Non-differentiable mock vocal-tract + cochlea plant: projects toward a smooth subspace
    basis = torch.eye(8)
    basis[4:, 4:] *= 0.3  # higher axes attenuated by plant

    def mock_plant(z_out: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.tanh(z_out @ basis) * 1.2

    errors = []
    for step in range(12):
        x, m_off, res = pcn.settle_step(step, x, x_prior, m_off, mock_plant, trim=1)
        errors.append(res.pred_error_mse)

    assert errors[-1] < errors[0] * 0.25, f"PCN failed to settle: {errors[0]:.4f} -> {errors[-1]:.4f}"


def test_pcn_perceive_and_imitate_on_synthetic_plant() -> None:
    pcn = SensorimotorPCN(latent_dim=8, hidden_dim=12, lr_x=0.3, lr_m=0.35, lr_w=0.1, seed=2)
    t = torch.linspace(0.0, 6.28, 30)
    z_target = torch.stack([torch.sin(t + k * 0.4) * 0.8 for k in range(8)], dim=-1)

    x_settled, _, mse_hist = pcn.perceive(z_target, n_steps=35, learn_weights=True, trim=0)
    assert x_settled.shape == (30, 12)
    assert mse_hist[-1] < mse_hist[0] * 0.25

    bias = torch.linspace(-0.25, 0.25, 8)

    def plant(z_out: torch.Tensor) -> torch.Tensor:
        return 0.8 * z_out + bias

    m = torch.zeros_like(z_target)
    imit_hist = []
    for step in range(10):
        m, res = pcn.imitate_step(step, x_settled, z_target, m, plant, trim=0)
        imit_hist.append(res.pred_error_mse)

    assert imit_hist[-1] < imit_hist[0] * 0.35


def test_speak_and_hear_harness(tmp_path) -> None:
    class _DummyCodec:
        sr = 24000

        def decode(self, z: np.ndarray) -> np.ndarray:
            t = np.linspace(0.0, 0.5, 12000, dtype=np.float32)
            return 0.2 * np.sin(2.0 * np.pi * 220.0 * t)

        def encode(self, wav: np.ndarray) -> np.ndarray:
            return np.zeros((16, 8), dtype=np.float32)

    z = np.ones((16, 8), dtype=np.float32) * 0.5
    rep = speak_and_hear(_DummyCodec(), z, name="dummy", out_wav=tmp_path / "out.wav")
    assert rep.wav_path is not None and rep.wav_path.exists()
    assert abs(rep.cycle_mse - 0.25) < 1e-5
    assert rep.rms > 0.1


def test_pcn_jacobian_calibration_and_temporal_dynamics() -> None:
    """Calibrating J_plant recovers a signed linear plant and W_trans tracks smooth motion."""
    pcn = SensorimotorPCN(latent_dim=4, hidden_dim=8, lr_x=0.25, lr_m=0.25, lr_w=0.05, seed=3)
    # Plant with a sign flip on dim 2 and coupling on dim 0<-1
    J_true = torch.tensor(
        [
            [0.8, 0.2, 0.0, 0.0],
            [0.0, 0.7, 0.0, 0.0],
            [0.0, 0.0, -0.6, 0.0],
            [0.0, 0.0, 0.0, 0.5],
        ]
    )
    gen = torch.Generator().manual_seed(11)
    z_in = torch.randn(120, 4, generator=gen)
    z_heard = z_in @ J_true.T + 0.05
    r2 = pcn.calibrate_plant_jacobian(z_in, z_heard, ridge=1e-4)
    assert r2 > 0.99
    assert float(pcn.J_plant[2, 2]) < -0.5

    # Temporal dynamics: perceive smooth trajectory with precision_temporal > 0
    t = torch.linspace(0, 6.28, 40)
    z_seq = torch.stack([torch.sin(t), torch.cos(t), torch.sin(2 * t), torch.cos(2 * t)], dim=1)
    x_s, z_h, hist = pcn.perceive(z_seq, n_steps=35, learn_weights=True, precision_temporal=0.1)
    assert hist[-1] < hist[0] * 0.25
    assert float((x_s[1:] - pcn.predict_next_belief(x_s[:-1])).pow(2).mean()) < 0.2

