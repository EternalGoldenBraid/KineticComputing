"""Sensorimotor reafference loop utilities: speak, hear, measure, save WAV."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .losses import cycle_loss


@dataclass
class ReafferenceReport:
    """Result of one speak -> waveform -> hear cycle."""

    name: str
    wav_path: Path | None
    z_out: np.ndarray
    z_heard: np.ndarray
    cycle_mse: float
    cycle_cos: float
    rms: float
    flatness: float
    centroid_hz: float
    duration_s: float


def save_wav(path: str | Path, wav: np.ndarray, sr: int) -> Path:
    """Write mono float32 audio to 16-bit PCM WAV, soft-limiting only if > 0.98."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    w = np.asarray(wav, dtype=np.float32)
    peak = float(np.max(np.abs(w))) if w.size else 0.0
    if peak > 0.98:
        w = w * (0.95 / peak)
    pcm = np.clip(w * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return p


def acoustic_telemetry(wav: np.ndarray, sr: int) -> dict[str, float]:
    """Compute RMS, mean spectral flatness, spectral centroid (Hz), and duration."""
    w = np.asarray(wav, dtype=np.float64)
    rms = float(np.sqrt(np.mean(w**2))) if w.size else 0.0
    win = 1024
    hop = 512
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    flats, cents = [], []
    for i in range(0, max(1, len(w) - win), hop):
        seg = w[i : i + win]
        if len(seg) < win or np.sqrt(np.mean(seg**2)) < 1e-3:
            continue
        mag = np.abs(np.fft.rfft(seg * hann)) + 1e-10
        p = mag**2
        flats.append(float(np.exp(np.mean(np.log(p))) / np.mean(p)))
        cents.append(float(np.sum(freqs * mag) / np.sum(mag)))
    return {
        "rms": rms,
        "flatness": float(np.mean(flats)) if flats else 1.0,
        "centroid_hz": float(np.mean(cents)) if cents else 0.0,
        "duration_s": float(len(w) / sr),
    }


def speak_and_hear(
    codec,
    z_out: np.ndarray,
    name: str = "utterance",
    out_wav: str | Path | None = None,
    trim: int = 2,
) -> ReafferenceReport:
    """Speak `z_out` through `codec.decode`, hear it back via `codec.encode`, measure error."""
    z_out = np.asarray(z_out, dtype=np.float32)
    T_orig = len(z_out)
    lag = int(getattr(codec, "roundtrip_lag", 0))
    if lag > 0:
        z_padded = np.concatenate([z_out, np.repeat(z_out[-1:], lag, axis=0)], axis=0)
    else:
        z_padded = z_out
    wav_full = codec.decode(z_padded)
    z_heard_full = codec.encode(wav_full)
    z_heard = z_heard_full[lag : lag + T_orig]
    # Trim the trailing pad samples from the saved waveform so duration matches z_out
    hop = int(getattr(codec, "hop", 0))
    wav = wav_full[: T_orig * hop] if (lag > 0 and hop > 0) else wav_full

    T = min(T_orig, len(z_heard))
    za = torch.as_tensor(z_out[:T].T)  # (D, T)
    zb = torch.as_tensor(z_heard[:T].T)
    c_mse = float(cycle_loss(za, zb, trim=trim))
    sl = slice(trim, T - trim) if trim > 0 and T > 2 * trim else slice(0, T)
    c_cos = float(
        torch.nn.functional.cosine_similarity(za[:, sl], zb[:, sl], dim=0).mean()
    )
    ac = acoustic_telemetry(wav, codec.sr)
    saved = save_wav(out_wav, wav, codec.sr) if out_wav is not None else None
    return ReafferenceReport(
        name=name,
        wav_path=saved,
        z_out=z_out[:T],
        z_heard=z_heard[:T],
        cycle_mse=c_mse,
        cycle_cos=c_cos,
        rms=ac["rms"],
        flatness=ac["flatness"],
        centroid_hz=ac["centroid_hz"],
        duration_s=ac["duration_s"],
    )
