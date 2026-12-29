"""Trainable nonlinear Acoustic Cortex warping a frozen LLM's prior x(t) -> RAVE z(t).

Instead of forcing a frozen LLM to guess coordinates in an arbitrary PCN space,
`GlobalAcousticCortex` conditions every output frame t on:
  - local belief x(t)
  - global trajectory summary [mean(x), std(x), x(0), x(T/2), x(T-1)]
  - sinusoidal normalized time basis over t in [0, 1]
so a sparse 4-knot LLM intent trajectory maps directly onto intelligible RAVE
latent trajectories.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


DEFAULT_ACOUSTIC_CORTEX_PATH = Path.home() / ".config" / "latent-voice" / "acoustic_cortex.pt"


def model_checkpoint_path(model_name: str) -> Path:
    """Return per-model Acoustic Cortex checkpoint path (`acoustic_cortex_<slug>.pt`)."""
    slug = "".join(c if c.isalnum() or c in "-_." else "_" for c in model_name.strip().lower()).strip("_")
    if not slug:
        return DEFAULT_ACOUSTIC_CORTEX_PATH
    return DEFAULT_ACOUSTIC_CORTEX_PATH.parent / f"acoustic_cortex_{slug}.pt"


class GlobalAcousticCortex(nn.Module):
    """Nonlinear temporal Acoustic Cortex f_theta: (B, T, x_dim) -> (B, T, z_dim)."""

    def __init__(self, x_dim: int = 8, z_dim: int = 8, hid: int = 160) -> None:
        super().__init__()
        self.x_dim = int(x_dim)
        self.z_dim = int(z_dim)
        self.hid = int(hid)
        self.register_buffer(
            "freqs",
            torch.arange(1, 9, dtype=torch.float32) * float(np.pi),
        )
        in_dim = self.x_dim + 5 * self.x_dim + 16
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, self.hid, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(self.hid, self.hid, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(self.hid, self.hid, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(self.hid, self.z_dim, kernel_size=1),
        )
        self.calibrated_words: list[str] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map `(B, T, x_dim)` belief trajectory to `(B, T, z_dim)` RAVE latents."""
        B, T, _ = x.shape
        x_mean = x.mean(dim=1, keepdim=True)
        x_std = x.std(dim=1, keepdim=True, unbiased=False)
        x_start = x[:, :1, :]
        x_mid = x[:, T // 2 : T // 2 + 1, :]
        x_end = x[:, -1:, :]
        g = torch.cat([x_mean, x_std, x_start, x_mid, x_end], dim=-1).expand(B, T, -1)

        t_pos = torch.linspace(0.0, 1.0, T, device=x.device).view(1, T, 1)
        ang = t_pos * self.freqs.view(1, 1, -1)
        t_emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).expand(B, T, -1)

        inp = torch.cat([x, g, t_emb], dim=-1).transpose(1, 2)
        return self.net(inp).transpose(1, 2)

    @torch.no_grad()
    def predict_z(self, x_traj: np.ndarray | torch.Tensor) -> np.ndarray:
        """Predict `(T, z_dim)` float32 RAVE latents from `(T, x_dim)` belief trajectory."""
        self.eval()
        xt = torch.as_tensor(x_traj, dtype=torch.float32)
        if xt.ndim == 2:
            xt = xt.unsqueeze(0)
        z = self.forward(xt)[0]
        return z.cpu().numpy().astype(np.float32)

    def save(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "arch": "global",
            "x_dim": self.x_dim,
            "z_dim": self.z_dim,
            "hid": self.hid,
            "calibrated_words": list(self.calibrated_words),
            "state_dict": self.state_dict(),
        }
        if metadata:
            payload["metadata"] = metadata
        torch.save(payload, str(p))
        return p

    @classmethod
    def load(cls, path: str | Path) -> "GlobalAcousticCortex":
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        model = cls(
            x_dim=int(ckpt.get("x_dim", 8)),
            z_dim=int(ckpt.get("z_dim", 8)),
            hid=int(ckpt.get("hid", 160)),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.calibrated_words = list(ckpt.get("calibrated_words") or [])
        model.eval()
        return model


class _ResDilatedBlock(nn.Module):
    def __init__(self, ch: int, dilation: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GELU(),
            nn.Conv1d(ch, ch, kernel_size=1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.net(h)


class PathletAcousticCortex(nn.Module):
    """Time-translation-invariant dilated Conv1d Acoustic Cortex for compositional pathlets.

    No global pooling and no global t in [0, 1] clock: shifting a pathlet in time
    produces the identical RAVE latent trajectory, enabling zero-shot multi-word
    compositions by concatenating pathlets with brief zero-vector pauses.
    """

    def __init__(self, x_dim: int = 8, z_dim: int = 8, hid: int = 160) -> None:
        super().__init__()
        self.x_dim = int(x_dim)
        self.z_dim = int(z_dim)
        self.hid = int(hid)
        self.in_proj = nn.Conv1d(self.x_dim, self.hid, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(
            _ResDilatedBlock(self.hid, 1),
            _ResDilatedBlock(self.hid, 2),
            _ResDilatedBlock(self.hid, 4),
            _ResDilatedBlock(self.hid, 8),
        )
        self.out_proj = nn.Conv1d(self.hid, self.z_dim, kernel_size=1)
        # Optional matched ear encoder g_phi: z(t) -> x(t) in the LLM's own manifold
        self.ear_in = nn.Conv1d(self.z_dim, self.hid, kernel_size=3, padding=1)
        self.ear_blocks = nn.Sequential(
            _ResDilatedBlock(self.hid, 1),
            _ResDilatedBlock(self.hid, 2),
            _ResDilatedBlock(self.hid, 4),
        )
        self.ear_out = nn.Conv1d(self.hid, self.x_dim, kernel_size=1)
        self.has_trained_ear: bool = False
        self.model_name: str = ""
        self.calibrated_words: list[str] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.gelu(self.in_proj(x.transpose(1, 2)))
        h = self.blocks(h)
        return self.out_proj(h).transpose(1, 2)

    def encode_ear(self, z: torch.Tensor) -> torch.Tensor:
        """Inverse ear g_phi: (B, T, z_dim) -> (B, T, x_dim) in the LLM's belief manifold."""
        h = torch.nn.functional.gelu(self.ear_in(z.transpose(1, 2)))
        h = self.ear_blocks(h)
        return self.ear_out(h).transpose(1, 2)

    @torch.no_grad()
    def predict_z(self, x_traj: np.ndarray | torch.Tensor) -> np.ndarray:
        self.eval()
        xt = torch.as_tensor(x_traj, dtype=torch.float32)
        if xt.ndim == 2:
            xt = xt.unsqueeze(0)
        z = self.forward(xt)[0]
        return z.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def predict_x(self, z_traj: np.ndarray | torch.Tensor) -> np.ndarray:
        """Map heard RAVE latents `(T, z_dim)` back into the LLM's own `(T, x_dim)` manifold."""
        self.eval()
        zt = torch.as_tensor(z_traj, dtype=torch.float32)
        if zt.ndim == 2:
            zt = zt.unsqueeze(0)
        x = self.encode_ear(zt)[0]
        return x.cpu().numpy().astype(np.float32)

    def save(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "arch": "pathlet",
            "x_dim": self.x_dim,
            "z_dim": self.z_dim,
            "hid": self.hid,
            "model_name": self.model_name,
            "has_trained_ear": bool(self.has_trained_ear),
            "calibrated_words": list(self.calibrated_words),
            "state_dict": self.state_dict(),
        }
        if metadata:
            payload["metadata"] = metadata
        torch.save(payload, str(p))
        return p

    @classmethod
    def load(cls, path: str | Path) -> "PathletAcousticCortex":
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        model = cls(
            x_dim=int(ckpt.get("x_dim", 8)),
            z_dim=int(ckpt.get("z_dim", 8)),
            hid=int(ckpt.get("hid", 160)),
        )
        # strict=False keeps backward compatibility with ear-less v1 pathlet checkpoints
        model.load_state_dict(ckpt["state_dict"], strict=False)
        model.calibrated_words = list(ckpt.get("calibrated_words") or [])
        model.model_name = str(ckpt.get("model_name") or "")
        model.has_trained_ear = bool(ckpt.get("has_trained_ear", False))
        model.eval()
        return model


def load_acoustic_cortex(path: str | Path) -> GlobalAcousticCortex | PathletAcousticCortex:
    """Load either a `GlobalAcousticCortex` or `PathletAcousticCortex` checkpoint."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    arch = str(ckpt.get("arch") or ("pathlet" if "in_proj.weight" in ckpt.get("state_dict", {}) else "global"))
    if arch == "pathlet":
        return PathletAcousticCortex.load(path)
    return GlobalAcousticCortex.load(path)
