"""Standalone Kokoro-82M Decoder + TextEncoder speech manifold wrapper."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..losses import manifold_metrics
from ._kokoro.istftnet import Decoder
from ._kokoro.modules import TextEncoder

DEFAULT_REF_PHRASES = [
    "həˈloʊ, aɪ æm ə lˈæŋɡwɪdʒ mˈɑːdəl.",
    "ðɪs ɪz maɪ fˈɜːst vˈɔɪs ɪn kəkˈɔːɹoʊ.",
    "wˈiː ɑːɹ sˈæmplɪŋ ðə lˈeɪtənt spˈiːtʃ mˈænɪfoʊld.",
    "ˈɑː ˈiː ˈuː ˈeɪ ˈoʊ ˈæ ˈɔː ˈʌ",
    "mˈuːvmənt bɪkˈʌmz sˈaʊnd θɹˈuː pɹɑːbəbɪlˈɪstɪk ˈɪnfəɹəns.",
    "ðə kwˈɪk bɹˈaʊn fˈɑːks dʒˈʌmps ˈoʊvəɹ ðə lˈeɪzi dˈɔːɡ.",
    "sˈɪŋɪŋ vˈaʊəlz ˈoʊpənz ðə vˈoʊkəl tɹˈækt.",
    "bɹˈiːð ˈɪn, spˈiːk slˈoʊli, lˈɪsən tə ðə ɹˈɛzənəns.",
]


def _strip_module(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}


class KokoroCodec:
    """Kokoro-82M 24 kHz `Decoder(asr, F0, N, s)` + reference speech manifold M."""

    def __init__(
        self,
        model_dir: str | Path,
        voice_file: str = "af_heart.pt",
        voice_len_index: int = 100,
        num_threads: int = 8,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.sr = 24000
        torch.set_num_threads(num_threads)
        self.cfg = json.loads((self.model_dir / "config.json").read_text())
        ckpt = torch.load(
            self.model_dir / "kokoro-v1_0.pth", map_location="cpu", weights_only=True
        )
        self.te = TextEncoder(
            channels=self.cfg["hidden_dim"],
            kernel_size=self.cfg["text_encoder_kernel_size"],
            depth=self.cfg["n_layer"],
            n_symbols=self.cfg["n_token"],
        )
        self.te.load_state_dict(_strip_module(ckpt["text_encoder"]), strict=False)
        self.te.eval()

        self.dec = Decoder(
            dim_in=self.cfg["hidden_dim"],
            style_dim=self.cfg["style_dim"],
            dim_out=self.cfg["n_mels"],
            **self.cfg["istftnet"],
        )
        self.dec.load_state_dict(_strip_module(ckpt["decoder"]), strict=False)
        self.dec.eval()

        voice = torch.load(self.model_dir / voice_file, map_location="cpu", weights_only=True)
        self.style = voice[voice_len_index, :, :128].clone()

        # Build reference speech manifold M (N, 512) + PCA basis
        vocab = self.cfg["vocab"]
        frames = []
        with torch.no_grad():
            for p in DEFAULT_REF_PHRASES:
                ids = [0] + [vocab[c] for c in p if c in vocab] + [0]
                x = torch.LongTensor([ids])
                L = torch.LongTensor([len(ids)])
                mask = torch.zeros(1, len(ids), dtype=torch.bool)
                frames.append(self.te(x, L, mask)[0].T)
        self.M = torch.cat(frames, dim=0)
        self.mu = self.M.mean(dim=0)
        _, S, Vh = torch.linalg.svd(self.M - self.mu, full_matrices=False)
        self.pca_components = Vh[:16]
        self.pca_std = S[:16] / np.sqrt(max(len(self.M) - 1, 1))

    @torch.no_grad()
    def decode(
        self,
        asr_frames: np.ndarray | torch.Tensor,
        f0_hz: np.ndarray | torch.Tensor,
        n_curve: np.ndarray | torch.Tensor,
    ) -> np.ndarray:
        asr_t = torch.as_tensor(asr_frames, dtype=torch.float32).T.unsqueeze(0)
        f0_t = torch.as_tensor(f0_hz, dtype=torch.float32).unsqueeze(0)
        n_t = torch.as_tensor(n_curve, dtype=torch.float32).unsqueeze(0)
        wav = self.dec(asr_t, f0_t, n_t, self.style)
        return wav[0, 0].cpu().numpy().astype(np.float32)

    def pca_to_asr(self, coords: np.ndarray | torch.Tensor) -> np.ndarray:
        C = torch.as_tensor(coords, dtype=torch.float32)
        K = C.shape[1]
        Z = self.mu[None, :] + (C * self.pca_std[:K][None, :]) @ self.pca_components[:K]
        return Z.numpy().astype(np.float32)

    def metrics(self, asr_frames: np.ndarray | torch.Tensor) -> dict[str, float]:
        return manifold_metrics(
            torch.as_tensor(asr_frames, dtype=torch.float32),
            self.M,
            mu=self.mu,
            pca_components=self.pca_components,
        )
