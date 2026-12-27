"""Milestone 2: dataset, pose-part subsets, metrics, and trivial baselines for
learned pose-voice sonification on BEAT 50 Hz extracted clips.

Pure NumPy/SciPy module (no PyTorch dependency) so data loading, trivial
baselines, metrics, and unit tests run anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile

from kineticcomputing.sonify.beat_m1 import (
    HOP_SAMPLES,
    N_FFT,
    N_MELS,
    TARGET_HZ,
    WIN_SAMPLES,
    mel_filterbank,
)

# BEAT 75-joint BVH index groups (verified against 1_wayne_0_100_100.bvh)
# 0..7: Hips, Spine, Spine1, Spine2, Spine3, Neck, Neck1, Head (8: HeadEnd)
# 9..12: RightShoulder, RightArm, RightForeArm, RightHand; 13..35: right fingers
# 36..39: LeftShoulder, LeftArm, LeftForeArm, LeftHand; 40..62: left fingers
# 63..74: legs/feet
BODY_JOINT_IDX = np.array(
    [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 36, 37, 38, 39], dtype=np.int64
)
BODY_HANDS_JOINT_IDX = np.array(
    list(range(0, 8)) + list(range(9, 63)), dtype=np.int64
)
POSE_PARTS = ("body", "body_hands", "face", "all")


@dataclass
class ClipData:
    stem: str
    logmel: np.ndarray  # (T, 80) float32
    rms: np.ndarray     # (T,) float32
    pose: np.ndarray    # (T, D_pose) float32
    pos3d_dim: int      # number of leading position dims (3 * n_joints, or 0 for face)


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, arrays: list[np.ndarray], eps: float = 1e-5) -> "Standardizer":
        cat = np.concatenate(arrays, axis=0).astype(np.float64)
        mean = cat.mean(axis=0)
        std = np.maximum(cat.std(axis=0), eps)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return (z * self.std + self.mean).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Standardizer":
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float32),
            std=np.asarray(d["std"], dtype=np.float32),
        )


def _causal_diff(x: np.ndarray, hz: float = TARGET_HZ) -> np.ndarray:
    """Strictly causal backward finite-difference velocity (T, D)."""
    v = np.zeros_like(x, dtype=np.float32)
    if len(x) > 1:
        v[1:] = (x[1:] - x[:-1]) * np.float32(hz)
    return v


def build_pose_features(
    pos_3d: np.ndarray,
    face: np.ndarray,
    part: str = "all",
    face_shift_frames: int = 0,
) -> tuple[np.ndarray, int]:
    """Build causal pose feature vector (T, D) and return (features, pos3d_dim).

    Joint positions are expressed relative to Hips (joint 0) so room translation
    does not confound posture. Velocities use strictly causal backward diffs.
    """
    if part not in POSE_PARTS:
        raise ValueError(f"Unknown pose part {part!r}; expected one of {POSE_PARTS}")

    f_arr = face.astype(np.float32, copy=True)
    if face_shift_frames != 0:
        # Positive shift advances face earlier in time to compensate stream lag.
        shifted = np.empty_like(f_arr)
        s = face_shift_frames
        if s > 0:
            shifted[:-s] = f_arr[s:]
            shifted[-s:] = f_arr[-1]
        else:
            k = -s
            shifted[k:] = f_arr[:-k]
            shifted[:k] = f_arr[0]
        f_arr = shifted

    if part == "face":
        vel = _causal_diff(f_arr)
        return np.concatenate([f_arr, vel], axis=-1).astype(np.float32), 0

    idx = BODY_JOINT_IDX if part == "body" else BODY_HANDS_JOINT_IDX
    root = pos_3d[:, 0:1, :]
    rel = (pos_3d[:, idx, :] - root).reshape(len(pos_3d), -1).astype(np.float32)
    rel_vel = _causal_diff(rel)
    pos3d_dim = rel.shape[1]

    if part in ("body", "body_hands"):
        return np.concatenate([rel, rel_vel], axis=-1).astype(np.float32), pos3d_dim

    # part == "all"
    f_vel = _causal_diff(f_arr)
    feat = np.concatenate([rel, rel_vel, f_arr, f_vel], axis=-1).astype(np.float32)
    return feat, pos3d_dim


def split_clip_paths(data_dir: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """Deterministic clip-level split: ~80% train, ~10% val, ~10% test."""
    files = sorted(data_dir.glob("*.npz"))
    if len(files) < 3:
        raise ValueError(f"Need at least 3 .npz clips in {data_dir}, found {len(files)}")
    train, val, test = [], [], []
    for i, p in enumerate(files):
        r = i % 10
        if r == 2:
            val.append(p)
        elif r == 7:
            test.append(p)
        else:
            train.append(p)
    if not val:
        val.append(train.pop())
    if not test:
        test.append(train.pop())
    return train, val, test


def load_clips(
    paths: list[Path],
    part: str = "all",
    face_shift_frames: int = 0,
) -> list[ClipData]:
    clips: list[ClipData] = []
    for p in paths:
        d = np.load(p)
        pose, pos3d_dim = build_pose_features(
            d["pos_3d"], d["face"], part=part, face_shift_frames=face_shift_frames
        )
        clips.append(
            ClipData(
                stem=p.stem,
                logmel=d["logmel"].astype(np.float32),
                rms=d["rms"].astype(np.float32),
                pose=pose,
                pos3d_dim=pos3d_dim,
            )
        )
    return clips


def mel_log_energy(logmel: np.ndarray) -> np.ndarray:
    """Framewise log-energy proxy from natural-log mel frames (T, 80) -> (T,)."""
    m = np.max(logmel, axis=-1, keepdims=True)
    return (m[:, 0] + np.log(np.sum(np.exp(logmel - m), axis=-1) + 1e-12)).astype(
        np.float32
    )


def fit_voicing_threshold(train_clips: list[ClipData]) -> tuple[float, float, float]:
    """Fit a linear map from mel_log_energy -> log(rms) and a speech/silence
    threshold on train_clips so every model is judged on the same voicing rule.

    Returns (slope, intercept, log_rms_threshold).
    """
    e_mel = np.concatenate([mel_log_energy(c.logmel) for c in train_clips]).astype(np.float64)
    log_rms = np.log(
        np.concatenate([c.rms for c in train_clips]).astype(np.float64) + 1e-6
    )
    # 1D linear regression: log_rms ≈ a * e_mel + b
    var_e = float(np.var(e_mel)) + 1e-12
    a = float(np.cov(e_mel, log_rms, ddof=0)[0, 1] / var_e)
    b = float(np.mean(log_rms) - a * np.mean(e_mel))

    # Bimodal Otsu-like threshold on log_rms (clamped between 10th and 90th pct)
    lo, hi = np.percentile(log_rms, [5, 95])
    hist, edges = np.histogram(log_rms, bins=64, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    w = hist.astype(np.float64)
    w_tot = w.sum() + 1e-12
    w1 = np.cumsum(w)
    w2 = w_tot - w1
    m1 = np.cumsum(w * centers) / np.maximum(w1, 1e-12)
    m2 = (np.sum(w * centers) - np.cumsum(w * centers)) / np.maximum(w2, 1e-12)
    between = w1 * w2 * (m1 - m2) ** 2
    thr = float(centers[int(np.argmax(between))])
    return a, b, thr


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def eval_pose_to_audio(
    true_clips: list[ClipData],
    pred_mels: list[np.ndarray],
    voicing_cal: tuple[float, float, float],
) -> dict[str, float]:
    """Evaluate predicted log-mel sequences against ground truth."""
    a, b, thr = voicing_cal
    y_true = np.concatenate([c.logmel for c in true_clips], axis=0).astype(np.float64)
    y_pred = np.concatenate(pred_mels, axis=0).astype(np.float64)
    true_log_rms = np.log(
        np.concatenate([c.rms for c in true_clips], axis=0).astype(np.float64) + 1e-6
    )

    diff = y_pred - y_true
    mel_l1 = float(np.mean(np.abs(diff)))
    mel_rmse = float(np.sqrt(np.mean(diff * diff)))

    pred_e = mel_log_energy(y_pred)
    pred_log_rms = a * pred_e + b
    rms_r = _pearson_r(pred_log_rms, true_log_rms)

    v_true = true_log_rms >= thr
    v_pred = pred_log_rms >= thr
    tp = float(np.sum(v_true & v_pred))
    fp = float(np.sum((~v_true) & v_pred))
    fn = float(np.sum(v_true & (~v_pred)))
    voicing_f1 = float(2.0 * tp / max(2.0 * tp + fp + fn, 1e-12))

    # Anti-mush check: ratio of predicted to true framewise spectral variance
    true_var = float(np.mean(np.var(y_true, axis=0))) + 1e-12
    pred_var = float(np.mean(np.var(y_pred, axis=0)))
    var_ratio = float(pred_var / true_var)

    return {
        "mel_l1": mel_l1,
        "mel_rmse": mel_rmse,
        "rms_r": rms_r,
        "voicing_f1": voicing_f1,
        "var_ratio": var_ratio,
    }


def eval_audio_to_pose(
    true_clips: list[ClipData],
    pred_poses: list[np.ndarray],
    pose_std: Standardizer,
) -> dict[str, float]:
    """Diagnostic audio -> pose evaluation."""
    p_true = np.concatenate([c.pose for c in true_clips], axis=0).astype(np.float64)
    p_pred = np.concatenate(pred_poses, axis=0).astype(np.float64)

    z_true = pose_std.transform(p_true)
    z_pred = pose_std.transform(p_pred)
    z_rmse = float(np.sqrt(np.mean((z_pred - z_true) ** 2)))

    pos3d_dim = true_clips[0].pos3d_dim
    mpjpe_mm = float("nan")
    if pos3d_dim > 0 and pos3d_dim % 3 == 0:
        n_j = pos3d_dim // 3
        pt = p_true[:, :pos3d_dim].reshape(-1, n_j, 3)
        pp = p_pred[:, :pos3d_dim].reshape(-1, n_j, 3)
        mpjpe_mm = float(np.mean(np.linalg.norm(pp - pt, axis=-1)) * 1000.0)

    # Framewise speed correlation (uses velocity half of feature vector)
    half = p_true.shape[1] // 2
    spd_true = np.linalg.norm(p_true[:, half:], axis=-1)
    spd_pred = np.linalg.norm(p_pred[:, half:], axis=-1)
    vel_r = _pearson_r(spd_pred, spd_true)

    return {
        "pose_z_rmse": z_rmse,
        "mpjpe_mm": mpjpe_mm,
        "vel_r": vel_r,
    }


def _causal_ema(x: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    acc = float(x[0]) if len(x) else 0.0
    for i in range(len(x)):
        acc = alpha * float(x[i]) + (1.0 - alpha) * acc
        out[i] = acc
    return out


def _energy_features(pose: np.ndarray) -> np.ndarray:
    """Strictly causal scalar kinetic-energy features (T, 5)."""
    half = pose.shape[1] // 2
    vel = pose[:, half:].astype(np.float64)
    spd = np.sqrt(np.mean(vel * vel, axis=-1) + 1e-12)
    log_spd = np.log(spd + 1e-4)
    # Causal EMAs at ~0.1s (5 frames), ~0.3s (15 frames), ~0.8s (40 frames)
    e1 = _causal_ema(log_spd, 1.0 / 5.0)
    e2 = _causal_ema(log_spd, 1.0 / 15.0)
    e3 = _causal_ema(log_spd, 1.0 / 40.0)
    ones = np.ones_like(spd)
    return np.stack([ones, spd, log_spd, e1, e2, e3], axis=-1)


def run_trivial_baselines(
    train_clips: list[ClipData],
    test_clips: list[ClipData],
    pose_std: Standardizer,
    voicing_cal: tuple[float, float, float],
    nn_stride: int = 5,
    nn_chunk: int = 512,
) -> dict[str, dict[str, float]]:
    """Run mean_prior, energy_only, and static_nn baselines on test_clips."""
    results: dict[str, dict[str, float]] = {}

    # 1. Mean prior
    train_mel_mean = np.concatenate([c.logmel for c in train_clips], axis=0).mean(axis=0)
    mean_preds = [
        np.broadcast_to(train_mel_mean, c.logmel.shape).copy() for c in test_clips
    ]
    results["mean_prior"] = eval_pose_to_audio(test_clips, mean_preds, voicing_cal)

    # 2. Energy-only causal ridge regressor
    X_tr = np.concatenate([_energy_features(c.pose) for c in train_clips], axis=0)
    Y_tr = np.concatenate([c.logmel for c in train_clips], axis=0).astype(np.float64)
    reg = 1e-2 * np.eye(X_tr.shape[1])
    reg[0, 0] = 0.0
    W = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ Y_tr)
    energy_preds = [(_energy_features(c.pose) @ W).astype(np.float32) for c in test_clips]
    results["energy_only"] = eval_pose_to_audio(test_clips, energy_preds, voicing_cal)

    # 3. Static nearest neighbour (exact L2 in standardized pose space on subsampled bank)
    bank_p = np.concatenate([pose_std.transform(c.pose) for c in train_clips], axis=0)[
        ::nn_stride
    ].astype(np.float32)
    bank_m = np.concatenate([c.logmel for c in train_clips], axis=0)[::nn_stride].astype(
        np.float32
    )
    bank_norm2 = np.sum(bank_p * bank_p, axis=1)  # (N_bank,)

    nn_preds: list[np.ndarray] = []
    for c in test_clips:
        q = pose_std.transform(c.pose)
        out = np.empty_like(c.logmel)
        for s in range(0, len(q), nn_chunk):
            qc = q[s : s + nn_chunk]
            # ||q - b||^2 = ||q||^2 + ||b||^2 - 2 q @ b^T
            d2 = bank_norm2[None, :] - 2.0 * (qc @ bank_p.T)
            idx = np.argmin(d2, axis=1)
            out[s : s + nn_chunk] = bank_m[idx]
        nn_preds.append(out)
    results["static_nn"] = eval_pose_to_audio(test_clips, nn_preds, voicing_cal)

    return results


def logmel_to_wav_griffin_lim(
    logmel: np.ndarray,
    sr: int = 16000,
    n_iter: int = 32,
    seed: int = 0,
) -> np.ndarray:
    """Invert beat_m1 50 Hz log-mel (T, 80) to 16 kHz waveform via Griffin-Lim."""
    fb = mel_filterbank(sr=sr, n_fft=N_FFT, n_mels=N_MELS)
    mel_pow = np.exp(np.clip(logmel.astype(np.float64), -25.0, 10.0))
    # Non-negative least-squares-like Moore-Penrose inversion back to linear magnitude
    fb_pinv = np.linalg.pinv(fb, rcond=1e-3)
    lin_pow = np.maximum(mel_pow @ fb_pinv.T, 1e-10) * WIN_SAMPLES
    mag = np.sqrt(lin_pow)  # (T, N_FFT//2 + 1)

    T = mag.shape[0]
    n_samples = (T - 1) * HOP_SAMPLES + WIN_SAMPLES
    win = np.hanning(WIN_SAMPLES)
    rng = np.random.default_rng(seed)
    phase = rng.uniform(-np.pi, np.pi, size=mag.shape)
    spec = mag * np.exp(1j * phase)

    def _istft(S: np.ndarray) -> np.ndarray:
        frames = np.fft.irfft(S, n=N_FFT, axis=1)[:, :WIN_SAMPLES]
        y = np.zeros(n_samples, dtype=np.float64)
        wsum = np.zeros(n_samples, dtype=np.float64)
        for t in range(T):
            s0 = t * HOP_SAMPLES
            y[s0 : s0 + WIN_SAMPLES] += frames[t] * win
            wsum[s0 : s0 + WIN_SAMPLES] += win * win
        return y / np.maximum(wsum, 1e-8)

    def _stft(y: np.ndarray) -> np.ndarray:
        starts = np.arange(T, dtype=np.int64) * HOP_SAMPLES
        idx = starts[:, None] + np.arange(WIN_SAMPLES, dtype=np.int64)[None, :]
        frames = y[idx] * win[None, :]
        return np.fft.rfft(frames, n=N_FFT, axis=1)

    y = _istft(spec)
    for _ in range(n_iter):
        S = _stft(y)
        angle = np.angle(S)
        y = _istft(mag * np.exp(1j * angle))

    peak = float(np.max(np.abs(y))) + 1e-9
    return (0.9 * y / peak).astype(np.float32)


def save_wav(path: Path, wav: np.ndarray, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(path, sr, pcm)
