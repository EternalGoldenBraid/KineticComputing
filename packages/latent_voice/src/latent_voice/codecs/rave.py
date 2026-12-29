"""Matched RAVE voice (decode) and ear (encode) codec wrapper.

Treats the TorchScript RAVE model (`VCTK.ts`, 48 kHz, 8D Gaussian VAE prior) as a
frozen physical vocal-tract + cochlea plant. Because RAVE v1's `cached_conv` uses
in-place ring buffers, `encode` and `decode` run under `torch.no_grad()`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class RaveCodec:
    """Matched 48 kHz RAVE voice (`decode`) + ear (`encode`) plant."""

    def __init__(self, model_path: str | Path, num_threads: int = 4) -> None:
        self.model_path = Path(model_path)
        torch.set_num_threads(num_threads)
        self.model = torch.jit.load(str(self.model_path), map_location="cpu")
        self.model.eval()
        self.sr = 48000
        self.hop = 2048
        self.latent_dim = 8
        self.roundtrip_lag = 14  # exact causal cached_conv group delay (~597 ms)
        self._z_rest: np.ndarray | None = None

    @torch.no_grad()
    def flush(self, pad_frames: int = 20) -> np.ndarray:
        """Flush causal cached_conv ring buffers with silence and return resting latent `(1, 8)`."""
        z_sil = self.encode(np.zeros(pad_frames * self.hop, dtype=np.float32))
        self.decode(np.zeros((pad_frames, self.latent_dim), dtype=np.float32))
        self._z_rest = z_sil[-1:].copy()
        return self._z_rest

    @torch.no_grad()
    def decode_clean(self, z_frames: np.ndarray | torch.Tensor, pad_frames: int = 20) -> np.ndarray:
        """Flush ring buffers, decode `(T, 8)` with trailing rest pad, and trim silence."""
        z_np = np.asarray(z_frames, dtype=np.float32)
        z_rest = self.flush(pad_frames=pad_frames)
        z_pad = np.concatenate([z_np, np.repeat(z_rest, pad_frames, axis=0)], axis=0)
        wav = self.decode(z_pad)
        nz = np.where(np.abs(wav) > 0.012)[0]
        if len(nz) > 0:
            pad = int(0.12 * self.sr)
            wav = wav[max(0, nz[0] - pad) : min(len(wav), nz[-1] + pad)]
        return np.clip(wav, -1.0, 1.0).astype(np.float32)

    @torch.no_grad()
    def encode_clean(self, wav: np.ndarray | torch.Tensor, pad_frames: int = 20) -> np.ndarray:
        """Flush ring buffers and encode `wav` with trailing silence so full word exits."""
        w = np.asarray(wav, dtype=np.float32).reshape(-1)
        self.flush(pad_frames=pad_frames)
        w_pad = np.concatenate([w, np.zeros(pad_frames * self.hop, dtype=np.float32)])
        return self.encode(w_pad)

    @torch.no_grad()
    def decode(self, z_frames: np.ndarray | torch.Tensor) -> np.ndarray:
        """Speak: decode `(T, 8)` latent trajectory -> 1D float32 48 kHz waveform."""
        z = torch.as_tensor(z_frames, dtype=torch.float32)
        if z.ndim == 2:
            z = z.T.unsqueeze(0)  # (1, 8, T)
        wav = self.model.decode(z)
        return wav[0, 0].cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def encode(self, wav: np.ndarray | torch.Tensor) -> np.ndarray:
        """Hear: encode 1D float32 48 kHz waveform -> `(T, 8)` afferent latent trajectory."""
        w = torch.as_tensor(wav, dtype=torch.float32)
        if w.ndim == 1:
            w = w.view(1, 1, -1)
        elif w.ndim == 2:
            w = w.unsqueeze(1)
        z = self.model.encode(w)  # (1, 8, T)
        return z[0].T.cpu().numpy().astype(np.float32)

    def plant(self, z_frames: torch.Tensor) -> torch.Tensor:
        """Time-aligned vocal-tract + cochlea plant: `(T, 8) -> (T, 8)` reafferent latents."""
        z_np = z_frames.detach().cpu().numpy().astype(np.float32)
        T = z_np.shape[0]
        lag = self.roundtrip_lag
        if lag > 0:
            pad = np.repeat(z_np[-1:], lag, axis=0)
            z_padded = np.concatenate([z_np, pad], axis=0)
        else:
            z_padded = z_np
        wav = self.decode(z_padded)
        z_heard = self.encode(wav)
        aligned = z_heard[lag : lag + T]
        return torch.as_tensor(aligned, dtype=torch.float32)
