"""Milestone 2: Masked two-stream Transformer (BERT-style & causal live mode)
for learned pose-voice sonification on BEAT 50 Hz clips.

Run on GPU (or CPU for quick tests):
    python -m kineticcomputing.sonify.pose_voice_train \
        --data-dir data/beat_m1/extracted_50hz \
        --out-dir data/beat_m2 \
        --fig-dir docs/public/sonify
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kineticcomputing.sonify.beat_m1 import N_MELS, TARGET_HZ
from kineticcomputing.sonify.pose_voice import (
    ClipData,
    Standardizer,
    eval_audio_to_pose,
    eval_pose_to_audio,
    fit_voicing_threshold,
    load_clips,
    logmel_to_wav_griffin_lim,
    mel_log_energy,
    run_trivial_baselines,
    save_wav,
    split_clip_paths,
)


@dataclass
class ModelConfig:
    pose_dim: int
    mel_dim: int = N_MELS
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 4
    ffn_dim: int = 512
    dropout: float = 0.1
    max_len: int = 512
    causal: bool = False


def _sinusoidal_pe(max_len: int, d_model: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(max_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class MaskedPoseVoiceTransformer(nn.Module):
    """Two-stream masked Transformer over aligned 50 Hz pose and log-mel streams."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.pose_in = nn.Linear(cfg.pose_dim, cfg.d_model)
        self.mel_in = nn.Linear(cfg.mel_dim, cfg.d_model)
        self.pose_mask_tok = nn.Parameter(torch.randn(cfg.d_model) * 0.02)
        self.mel_mask_tok = nn.Parameter(torch.randn(cfg.d_model) * 0.02)
        self.stream_emb = nn.Embedding(2, cfg.d_model)
        self.register_buffer("pe", _sinusoidal_pe(cfg.max_len, cfg.d_model), persistent=False)

        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.ffn_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.pose_out = nn.Linear(cfg.d_model, cfg.pose_dim)
        self.mel_out = nn.Linear(cfg.d_model, cfg.mel_dim)

    def _causal_mask(self, T: int, device: torch.device) -> torch.Tensor:
        t = torch.cat([torch.arange(T, device=device), torch.arange(T, device=device)])
        # True = masked out (cannot attend to future time steps t_j > t_i)
        return t[:, None] < t[None, :]

    def forward(
        self,
        pose: torch.Tensor,
        mel: torch.Tensor,
        pose_mask: torch.Tensor,
        mel_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            pose: (B, T, D_pose) standardized pose
            mel:  (B, T, D_mel) standardized log-mel
            pose_mask: (B, T) bool, True where pose token is masked
            mel_mask:  (B, T) bool, True where mel token is masked
        Returns:
            (pred_pose (B, T, D_pose), pred_mel (B, T, D_mel))
        """
        B, T, _ = pose.shape
        device = pose.device
        pe = self.pe[:T].unsqueeze(0)  # (1, T, d_model)

        p_tok = self.pose_in(pose)
        p_tok = torch.where(pose_mask.unsqueeze(-1), self.pose_mask_tok, p_tok)
        p_tok = p_tok + pe + self.stream_emb.weight[0]

        m_tok = self.mel_in(mel)
        m_tok = torch.where(mel_mask.unsqueeze(-1), self.mel_mask_tok, m_tok)
        m_tok = m_tok + pe + self.stream_emb.weight[1]

        x = torch.cat([p_tok, m_tok], dim=1)  # (B, 2T, d_model)
        attn_mask = self._causal_mask(T, device) if self.cfg.causal else None
        h = self.norm(self.encoder(x, mask=attn_mask))
        pred_pose = self.pose_out(h[:, :T])
        pred_mel = self.mel_out(h[:, T:])
        return pred_pose, pred_mel


def _sample_masks(
    B: int, T: int, device: torch.device, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample mixed-mode BERT-style masks:
      45% pose -> audio (all audio masked)
      20% audio -> pose (all pose masked)
      35% random contiguous spans in either/both streams
    """
    p_mask = np.zeros((B, T), dtype=bool)
    m_mask = np.zeros((B, T), dtype=bool)
    modes = rng.random(B)
    for i in range(B):
        u = modes[i]
        if u < 0.45:
            m_mask[i, :] = True
        elif u < 0.65:
            p_mask[i, :] = True
        else:
            for arr in (p_mask, m_mask):
                if rng.random() < 0.7:
                    n_spans = int(rng.integers(1, 4))
                    for _ in range(n_spans):
                        span = int(rng.integers(10, max(11, T // 3)))
                        s0 = int(rng.integers(0, max(1, T - span + 1)))
                        arr[i, s0 : s0 + span] = True
            if not p_mask[i].any() and not m_mask[i].any():
                m_mask[i, :] = True
    return (
        torch.from_numpy(p_mask).to(device),
        torch.from_numpy(m_mask).to(device),
    )


def _sample_batch(
    clips_z: list[tuple[np.ndarray, np.ndarray]],
    batch_size: int,
    win_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_clips = len(clips_z)
    p_dim = clips_z[0][0].shape[1]
    m_dim = clips_z[0][1].shape[1]
    p_batch = np.empty((batch_size, win_len, p_dim), dtype=np.float32)
    m_batch = np.empty((batch_size, win_len, m_dim), dtype=np.float32)
    for i in range(batch_size):
        p, m = clips_z[int(rng.integers(0, n_clips))]
        s0 = int(rng.integers(0, max(1, len(p) - win_len)))
        p_batch[i] = p[s0 : s0 + win_len]
        m_batch[i] = m[s0 : s0 + win_len]
    return torch.from_numpy(p_batch).to(device), torch.from_numpy(m_batch).to(device)


@torch.no_grad()
def predict_clip_pose_to_audio(
    model: MaskedPoseVoiceTransformer,
    pose_z: np.ndarray,
    mel_std: Standardizer,
    win_len: int,
    device: torch.device,
) -> np.ndarray:
    """Predict full clip log-mel from standardized pose using overlapping windows."""
    model.eval()
    T = len(pose_z)
    mel_dim = model.cfg.mel_dim
    out = np.zeros((T, mel_dim), dtype=np.float64)
    wt = np.zeros((T, 1), dtype=np.float64)

    stride = max(1, win_len // 2)
    starts = list(range(0, max(1, T - win_len + 1), stride))
    if starts[-1] + win_len < T:
        starts.append(max(0, T - win_len))

    for s0 in starts:
        s1 = min(T, s0 + win_len)
        seg = pose_z[s0:s1]
        L = len(seg)
        p_t = torch.from_numpy(seg).unsqueeze(0).to(device)
        m_t = torch.zeros((1, L, mel_dim), dtype=torch.float32, device=device)
        p_mask = torch.zeros((1, L), dtype=torch.bool, device=device)
        m_mask = torch.ones((1, L), dtype=torch.bool, device=device)
        _, pred_m = model(p_t, m_t, p_mask, m_mask)
        pred_np = pred_m[0].cpu().numpy()

        if model.cfg.causal and s0 > 0:
            # For causal mode, keep the warmed-up second half of each window
            keep = L // 2
            out[s0 + keep : s1] += pred_np[keep:]
            wt[s0 + keep : s1] += 1.0
        else:
            w = np.hanning(L)[:, None] + 1e-3 if L > 4 else np.ones((L, 1))
            out[s0:s1] += pred_np * w
            wt[s0:s1] += w

    pred_z = (out / np.maximum(wt, 1e-8)).astype(np.float32)
    return mel_std.inverse(pred_z)


@torch.no_grad()
def predict_clip_audio_to_pose(
    model: MaskedPoseVoiceTransformer,
    mel_z: np.ndarray,
    pose_std: Standardizer,
    win_len: int,
    device: torch.device,
) -> np.ndarray:
    """Diagnostic audio -> pose prediction on full clip."""
    model.eval()
    T = len(mel_z)
    D = model.cfg.pose_dim
    out = np.zeros((T, D), dtype=np.float64)
    wt = np.zeros((T, 1), dtype=np.float64)

    stride = max(1, win_len // 2)
    starts = list(range(0, max(1, T - win_len + 1), stride))
    if starts[-1] + win_len < T:
        starts.append(max(0, T - win_len))

    for s0 in starts:
        s1 = min(T, s0 + win_len)
        seg = mel_z[s0:s1]
        L = len(seg)
        p_t = torch.zeros((1, L, D), dtype=torch.float32, device=device)
        m_t = torch.from_numpy(seg).unsqueeze(0).to(device)
        p_mask = torch.ones((1, L), dtype=torch.bool, device=device)
        m_mask = torch.zeros((1, L), dtype=torch.bool, device=device)
        pred_p, _ = model(p_t, m_t, p_mask, m_mask)
        pred_np = pred_p[0].cpu().numpy()

        w = np.hanning(L)[:, None] + 1e-3 if L > 4 else np.ones((L, 1))
        out[s0:s1] += pred_np * w
        wt[s0:s1] += w

    pred_z = (out / np.maximum(wt, 1e-8)).astype(np.float32)
    return pose_std.inverse(pred_z)


def _match_length(arr: np.ndarray, target_len: int) -> np.ndarray:
    if len(arr) >= target_len:
        return arr[:target_len]
    reps = int(math.ceil(target_len / len(arr)))
    return np.tile(arr, (reps, 1))[:target_len]


def train_one_experiment(
    name: str,
    train_clips: list[ClipData],
    val_clips: list[ClipData],
    test_clips: list[ClipData],
    causal: bool = False,
    epochs: int = 30,
    steps_per_epoch: int = 80,
    batch_size: int = 64,
    win_len: int = 150,
    lr: float = 1e-3,
    seed: int = 42,
    device: torch.device | None = None,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    pose_std = Standardizer.fit([c.pose for c in train_clips])
    mel_std = Standardizer.fit([c.logmel for c in train_clips])
    voicing_cal = fit_voicing_threshold(train_clips)

    train_z = [(pose_std.transform(c.pose), mel_std.transform(c.logmel)) for c in train_clips]
    val_z = [(pose_std.transform(c.pose), mel_std.transform(c.logmel)) for c in val_clips]
    test_z = [(pose_std.transform(c.pose), mel_std.transform(c.logmel)) for c in test_clips]

    cfg = ModelConfig(pose_dim=train_clips[0].pose.shape[1], causal=causal)
    model = MaskedPoseVoiceTransformer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * steps_per_epoch, eta_min=lr * 0.05
    )

    best_val_l1 = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for _ in range(steps_per_epoch):
            pose_b, mel_b = _sample_batch(train_z, batch_size, win_len, rng, device)
            p_mask, m_mask = _sample_masks(batch_size, win_len, device, rng)
            pred_p, pred_m = model(pose_b, mel_b, p_mask, m_mask)

            loss = torch.tensor(0.0, device=device)
            if m_mask.any():
                l1_m = F.l1_loss(pred_m[m_mask], mel_b[m_mask])
                mse_m = F.mse_loss(pred_m[m_mask], mel_b[m_mask])
                # Temporal delta L1 preserves spectral dynamics (anti-mush)
                dm_pred = pred_m[:, 1:] - pred_m[:, :-1]
                dm_true = mel_b[:, 1:] - mel_b[:, :-1]
                m_pair = m_mask[:, 1:] & m_mask[:, :-1]
                dl1 = F.l1_loss(dm_pred[m_pair], dm_true[m_pair]) if m_pair.any() else 0.0
                loss = loss + l1_m + 0.5 * mse_m + 0.25 * dl1
            if p_mask.any():
                l1_p = F.l1_loss(pred_p[p_mask], pose_b[p_mask])
                mse_p = F.mse_loss(pred_p[p_mask], pose_b[p_mask])
                loss = loss + 0.5 * (l1_p + 0.5 * mse_p)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())

        if ep % 5 == 0 or ep == epochs:
            val_preds = [
                predict_clip_pose_to_audio(model, pz, mel_std, win_len, device)
                for pz, _ in val_z
            ]
            val_m = eval_pose_to_audio(val_clips, val_preds, voicing_cal)
            if val_m["mel_l1"] < best_val_l1:
                best_val_l1 = val_m["mel_l1"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[{name}] ep {ep:02d}/{epochs} loss={ep_loss/steps_per_epoch:.4f} "
                f"val_mel_l1={val_m['mel_l1']:.4f} val_rms_r={val_m['rms_r']:.3f} "
                f"val_vf1={val_m['voicing_f1']:.3f} var_ratio={val_m['var_ratio']:.3f}",
                flush=True,
            )

    train_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(cfg),
                "state_dict": model.state_dict(),
                "pose_std": pose_std.to_dict(),
                "mel_std": mel_std.to_dict(),
                "voicing_cal": list(voicing_cal),
                "win_len": win_len,
            },
            ckpt_path,
        )

    # Test evaluation: real pose -> audio
    test_mel_preds = [
        predict_clip_pose_to_audio(model, pz, mel_std, win_len, device)
        for pz, _ in test_z
    ]
    p2a_metrics = eval_pose_to_audio(test_clips, test_mel_preds, voicing_cal)

    # Shuffled-pose control: feed pose from clip (i+1)%N
    n_test = len(test_z)
    shuf_mel_preds = [
        predict_clip_pose_to_audio(
            model, _match_length(test_z[(i + 1) % n_test][0], len(test_z[i][0])),
            mel_std, win_len, device,
        )
        for i in range(n_test)
    ]
    shuf_p2a_metrics = eval_pose_to_audio(test_clips, shuf_mel_preds, voicing_cal)

    # Diagnostic audio -> pose (real vs mean vs shuffled audio)
    test_pose_preds = [
        predict_clip_audio_to_pose(model, mz, pose_std, win_len, device)
        for _, mz in test_z
    ]
    a2p_metrics = eval_audio_to_pose(test_clips, test_pose_preds, pose_std)

    shuf_pose_preds = [
        predict_clip_audio_to_pose(
            model, _match_length(test_z[(i + 1) % n_test][1], len(test_z[i][1])),
            pose_std, win_len, device,
        )
        for i in range(n_test)
    ]
    a2p_shuf_metrics = eval_audio_to_pose(test_clips, shuf_pose_preds, pose_std)

    mean_pose = np.concatenate([c.pose for c in train_clips], axis=0).mean(axis=0)
    a2p_mean_metrics = eval_audio_to_pose(
        test_clips, [np.broadcast_to(mean_pose, c.pose.shape).copy() for c in test_clips], pose_std
    )

    return {
        "name": name,
        "causal": causal,
        "n_params": n_params,
        "train_seconds": round(train_s, 1),
        "best_val_mel_l1": round(best_val_l1, 5),
        "pose_to_audio": p2a_metrics,
        "shuffled_pose_control": shuf_p2a_metrics,
        "audio_to_pose": a2p_metrics,
        "audio_to_pose_mean": a2p_mean_metrics,
        "audio_to_pose_shuffled": a2p_shuf_metrics,
        "_test_mel_preds": test_mel_preds,
        "_shuf_mel_preds": shuf_mel_preds,
    }


def benchmark_cpu_latency(ckpt_path: Path, ctx_frames: int = 100, n_iters: int = 50) -> dict[str, float]:
    """Measure single-step causal inference latency on CPU (ms per 20 ms frame)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = MaskedPoseVoiceTransformer(cfg).eval()
    model.load_state_dict(ckpt["state_dict"])

    pose = torch.randn(1, ctx_frames, cfg.pose_dim)
    mel = torch.zeros(1, ctx_frames, cfg.mel_dim)
    p_mask = torch.zeros(1, ctx_frames, dtype=torch.bool)
    m_mask = torch.ones(1, ctx_frames, dtype=torch.bool)

    with torch.no_grad():
        for _ in range(5):
            model(pose, mel, p_mask, m_mask)
        times = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            model(pose, mel, p_mask, m_mask)
            times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times)
    return {
        "ctx_frames": ctx_frames,
        "ctx_seconds": ctx_frames / TARGET_HZ,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "rtf_at_50hz": float(np.median(arr) / 20.0),
    }


def _plot_results(
    results: dict[str, Any],
    test_clip: ClipData,
    pred_bidir: np.ndarray,
    pred_causal: np.ndarray,
    pred_shuf: np.ndarray,
    fig_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Baseline & ablation comparison bar chart
    rows = [
        ("Mean prior", results["trivial_all"]["mean_prior"]),
        ("Energy-only", results["trivial_all"]["energy_only"]),
        ("Static NN", results["trivial_all"]["static_nn"]),
        ("Shuffled pose", results["models"]["all_bidir"]["shuffled_pose_control"]),
        ("Body only", results["models"]["body_bidir"]["pose_to_audio"]),
        ("Body+hands", results["models"]["body_hands_bidir"]["pose_to_audio"]),
        ("Face (raw)", results["models"]["face_bidir"]["pose_to_audio"]),
        ("Face (+140ms)", results["models"]["face_aligned_bidir"]["pose_to_audio"]),
        ("All (bidir)", results["models"]["all_bidir"]["pose_to_audio"]),
        ("All (causal)", results["models"]["all_causal"]["pose_to_audio"]),
        ("Body+hands (causal)", results["models"]["body_hands_causal"]["pose_to_audio"]),
    ]
    labels = [r[0] for r in rows]
    mel_l1 = [r[1]["mel_l1"] for r in rows]
    rms_r = [r[1]["rms_r"] for r in rows]
    vf1 = [r[1]["voicing_f1"] for r in rows]
    vrat = [r[1]["var_ratio"] for r in rows]

    fig, axes = plt.subplots(1, 4, figsize=(15, 5.2), sharey=True)
    y = np.arange(len(labels))
    colors = ["#888888"] * 4 + ["#4c78a8", "#4c78a8", "#f58518", "#f58518", "#54a24b", "#2ca02c", "#72b7b2"]

    for ax, vals, title, xlim in [
        (axes[0], mel_l1, "Log-mel L1 (↓ better)", None),
        (axes[1], rms_r, "Prosodic RMS r (↑ better)", (-0.05, max(0.8, max(rms_r) + 0.1))),
        (axes[2], vf1, "Voicing F1 (↑ better)", (0.0, 1.0)),
        (axes[3], vrat, "Spectral var ratio (anti-mush)", (0.0, max(1.15, max(vrat) + 0.1))),
    ]:
        ax.barh(y, vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_title(title, fontsize=10, fontweight="bold")
        if xlim is not None:
            ax.set_xlim(*xlim)
        ax.grid(axis="x", alpha=0.3)
        for i, v in enumerate(vals):
            ax.text(v + (0.01 if v >= 0 else -0.01), i, f"{v:.2f}", va="center", fontsize=8)
    axes[3].axvline(1.0, color="red", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle("BEAT Milestone 2: Pose → Audio Baselines & Ablations (speaker 1_wayne, held-out clips)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "beat-m2-baselines.png", dpi=150)
    plt.close(fig)

    # 2. Spectrogram & prosody excerpt (10 s from held-out test clip)
    n_show = min(500, len(test_clip.logmel))  # 10 s at 50 Hz
    t = np.arange(n_show) / TARGET_HZ
    vmin, vmax = np.percentile(test_clip.logmel[:n_show], [2, 99])

    fig, axes = plt.subplots(5, 1, figsize=(13, 9.5), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1, 1, 0.9]})
    panels = [
        ("Ground truth log-mel", test_clip.logmel[:n_show]),
        ("Predicted: All (bidirectional)", pred_bidir[:n_show]),
        ("Predicted: All (causal, 0 ms lookahead)", pred_causal[:n_show]),
        ("Control: Shuffled pose", pred_shuf[:n_show]),
    ]
    for ax, (title, spec) in zip(axes[:4], panels):
        ax.imshow(spec.T, origin="lower", aspect="auto", extent=[0, t[-1], 0, N_MELS], vmin=vmin, vmax=vmax, cmap="magma")
        ax.set_ylabel("Mel bin", fontsize=9)
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold")

    # Bottom panel: normalized energy envelopes
    def _norm(x: np.ndarray) -> np.ndarray:
        return (x - x.mean()) / (x.std() + 1e-8)

    ax = axes[4]
    ax.plot(t, _norm(np.log(test_clip.rms[:n_show] + 1e-6)), label="True log-RMS", color="black", linewidth=1.3)
    ax.plot(t, _norm(mel_log_energy(pred_bidir[:n_show])), label="All (bidir)", color="#54a24b", linewidth=1.2)
    ax.plot(t, _norm(mel_log_energy(pred_causal[:n_show])), label="All (causal)", color="#2ca02c", linestyle="--", linewidth=1.1)
    ax.plot(t, _norm(mel_log_energy(pred_shuf[:n_show])), label="Shuffled pose", color="#999999", alpha=0.8, linewidth=1.0)
    ax.set_ylabel("z-energy", fontsize=9)
    ax.set_xlabel("Time (s)", fontsize=10)
    ax.legend(loc="upper right", ncol=4, fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle(f"Held-out clip {test_clip.stem} — first {t[-1]:.1f} s (50 Hz)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "beat-m2-spectrograms.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train BEAT Milestone 2 pose-voice baselines")
    ap.add_argument("--data-dir", type=Path, default=Path("data/beat_m1/extracted_50hz"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/beat_m2"))
    ap.add_argument("--fig-dir", type=Path, default=Path("docs/public/sonify"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps-per-epoch", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--win-len", type=int, default=150)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    train_p, val_p, test_p = split_clip_paths(args.data_dir)
    print(f"Split: {len(train_p)} train, {len(val_p)} val, {len(test_p)} test clips", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "device": str(device),
        "n_train": len(train_p),
        "n_val": len(val_p),
        "n_test": len(test_p),
        "test_stems": [p.stem for p in test_p],
        "models": {},
    }

    # Trivial baselines on `all`
    tr_all = load_clips(train_p, part="all")
    va_all = load_clips(val_p, part="all")
    te_all = load_clips(test_p, part="all")
    pose_std_all = Standardizer.fit([c.pose for c in tr_all])
    vcal = fit_voicing_threshold(tr_all)
    summary["trivial_all"] = run_trivial_baselines(tr_all, te_all, pose_std_all, vcal)
    print("Trivial baselines (all):", json.dumps(summary["trivial_all"], indent=2), flush=True)

    # Experiment suite
    runs = [
        ("body_bidir", "body", 0, False),
        ("body_hands_bidir", "body_hands", 0, False),
        ("face_bidir", "face", 0, False),
        ("face_aligned_bidir", "face", 7, False),
        ("all_bidir", "all", 0, False),
        ("all_causal", "all", 0, True),
        ("body_hands_causal", "body_hands", 0, True),
    ]

    kept_preds: dict[str, list[np.ndarray]] = {}
    for run_name, part, fshift, causal in runs:
        if part == "all" and fshift == 0:
            tr, va, te = tr_all, va_all, te_all
        else:
            tr = load_clips(train_p, part=part, face_shift_frames=fshift)
            va = load_clips(val_p, part=part, face_shift_frames=fshift)
            te = load_clips(test_p, part=part, face_shift_frames=fshift)
        ckpt = args.out_dir / f"{run_name}.pt" if run_name in ("all_bidir", "all_causal", "body_hands_causal") else None
        res = train_one_experiment(
            run_name,
            tr,
            va,
            te,
            causal=causal,
            epochs=args.epochs,
            steps_per_epoch=args.steps_per_epoch,
            batch_size=args.batch_size,
            win_len=args.win_len,
            device=device,
            ckpt_path=ckpt,
        )
        if run_name in ("all_bidir", "all_causal"):
            kept_preds[run_name] = res.pop("_test_mel_preds")
            if run_name == "all_bidir":
                kept_preds["shuffled"] = res.pop("_shuf_mel_preds")
            else:
                res.pop("_shuf_mel_preds")
        else:
            res.pop("_test_mel_preds")
            res.pop("_shuf_mel_preds")
        summary["models"][run_name] = res

    # Export Griffin-Lim sample WAVs (first 12 s of test clip 0) for listening
    sample_dir = args.out_dir / "samples"
    n_wav = min(600, len(te_all[0].logmel))
    save_wav(sample_dir / f"{te_all[0].stem}_true_gl.wav", logmel_to_wav_griffin_lim(te_all[0].logmel[:n_wav]))
    save_wav(sample_dir / f"{te_all[0].stem}_all_bidir_gl.wav", logmel_to_wav_griffin_lim(kept_preds["all_bidir"][0][:n_wav]))
    save_wav(sample_dir / f"{te_all[0].stem}_all_causal_gl.wav", logmel_to_wav_griffin_lim(kept_preds["all_causal"][0][:n_wav]))
    save_wav(sample_dir / f"{te_all[0].stem}_shuffled_gl.wav", logmel_to_wav_griffin_lim(kept_preds["shuffled"][0][:n_wav]))

    # Plot figures
    _plot_results(
        summary,
        te_all[0],
        kept_preds["all_bidir"][0],
        kept_preds["all_causal"][0],
        kept_preds["shuffled"][0],
        args.fig_dir,
    )

    # CPU benchmark on this machine for causal checkpoint
    summary["gpu_host_cpu_latency"] = benchmark_cpu_latency(args.out_dir / "all_causal.pt")

    out_json = args.out_dir / "results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
