"""Differentiable losses and manifold-distance metrics for latent voice/ear loops."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def cycle_loss(
    z_out: torch.Tensor,
    z_heard: torch.Tensor,
    trim: int = 2,
) -> torch.Tensor:
    """Reafference / cycle-consistency MSE between emitted and heard latents.

    Args:
        z_out: Emitted latent trajectory, shape `(..., D, T)` or `(T, D)`.
        z_heard: Re-encoded latent trajectory from the ear, matching shape.
        trim: Number of boundary frames to ignore on each side (for conv padding).
    """
    t = min(z_out.shape[-1], z_heard.shape[-1])
    if trim > 0 and t > 2 * trim:
        a = z_out[..., trim : t - trim]
        b = z_heard[..., trim : t - trim]
    else:
        a = z_out[..., :t]
        b = z_heard[..., :t]
    return F.mse_loss(b, a)


def mr_stft_loss(
    wav: torch.Tensor,
    wav_ref: torch.Tensor,
    fft_sizes: tuple[int, ...] = (512, 1024, 2048),
) -> torch.Tensor:
    """Multi-resolution log-magnitude STFT L1 loss between decoded and reference audio."""
    n = min(wav.shape[-1], wav_ref.shape[-1])
    x = wav[..., :n].reshape(-1, n)
    y = wav_ref[..., :n].reshape(-1, n)
    total = x.new_tensor(0.0)
    for n_fft in fft_sizes:
        if n < n_fft:
            continue
        hop = n_fft // 4
        win = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
        sx = torch.stft(x, n_fft, hop_length=hop, window=win, return_complex=True).abs()
        sy = torch.stft(y, n_fft, hop_length=hop, window=win, return_complex=True).abs()
        total = total + F.l1_loss(torch.log(sx + 1e-5), torch.log(sy + 1e-5))
    return total / max(len(fft_sizes), 1)


def manifold_metrics(
    z_frames: torch.Tensor,
    manifold: torch.Tensor,
    mu: torch.Tensor | None = None,
    pca_components: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute scalar nearest-neighbor distance & cosine alignment to reference manifold M.

    Args:
        z_frames: `(T, D)` latent trajectory.
        manifold: `(N, D)` reference on-manifold frames.
    """
    Z = z_frames.detach().float()
    M = manifold.detach().float()
    dists = torch.cdist(Z, M, compute_mode="donot_use_mm_for_euclid_dist")
    d_nn = dists.min(dim=1).values
    Z_n = Z / (Z.norm(dim=1, keepdim=True) + 1e-8)
    M_n = M / (M.norm(dim=1, keepdim=True) + 1e-8)
    cos_nn = (Z_n @ M_n.T).max(dim=1).values
    out = {
        "d_nn_mean": float(d_nn.mean()),
        "d_nn_min": float(d_nn.min()),
        "cos_nn_mean": float(cos_nn.mean()),
        "cos_nn_max": float(cos_nn.max()),
        "l2_norm_mean": float(Z.norm(dim=1).mean()),
    }
    if mu is not None and pca_components is not None:
        centered = Z - mu
        proj = (centered @ pca_components.T) @ pca_components
        out["d_orth_mean"] = float((centered - proj).norm(dim=1).mean())
    return out
