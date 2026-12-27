"""Milestone 3: Pretrained Vocos (charactr/vocos-mel-24khz) pose -> voice pipeline.

Extracts exact 100-bin 93.75 Hz Vocos mel spectrograms from BEAT raw WAVs,
aligns 3D pose + ARKit face onto the exact Vocos frame grid, trains compact
bidirectional and strictly causal (0 ms lookahead) MaskedPoseVoiceTransformers,
evaluates multi-resolution STFT distance after Vocos decoding, and exports
24 kHz listening-test WAVs plus a streaming CPU latency benchmark.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import wavfile
from scipy.signal import resample_poly
from vocos import Vocos

from kineticcomputing.sonify.beat_m1 import resample_linear
from kineticcomputing.sonify.pose_voice import (
    ClipData,
    Standardizer,
    build_pose_features,
    eval_pose_to_audio,
    fit_voicing_threshold,
    mel_log_energy,
    save_wav,
    split_clip_paths,
)
from kineticcomputing.sonify.pose_voice_train import (
    MaskedPoseVoiceTransformer,
    ModelConfig,
    _match_length,
    _sample_batch,
    _sample_masks,
    predict_clip_pose_to_audio,
)

VOCOS_SR = 24000
VOCOS_HOP = 256
VOCOS_HZ = VOCOS_SR / VOCOS_HOP  # 93.75 Hz (10.67 ms per frame)
VOCOS_MELS = 100


def _load_wav_24k(path: Path) -> np.ndarray:
    sr, wav = wavfile.read(path)
    x = wav.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if wav.dtype == np.int16:
        x /= 32768.0
    elif wav.dtype == np.int32:
        x /= 2147483648.0
    if sr == 16000:
        x = resample_poly(x, 3, 2)
    elif sr != VOCOS_SR:
        raise ValueError(f"Unexpected sample rate {sr} in {path}")
    return x.astype(np.float32)


@torch.no_grad()
def build_vocos_dataset(
    npz_paths: list[Path],
    wav_dir: Path,
    vocos: Vocos,
    part: str,
    face_shift_frames: int,
    device: torch.device,
) -> tuple[list[ClipData], dict[str, np.ndarray]]:
    """Build Vocos-aligned ClipData list and return raw 24 kHz wavs by stem."""
    clips: list[ClipData] = []
    wavs_24k: dict[str, np.ndarray] = {}
    for p in npz_paths:
        stem = p.stem
        wav_24k = _load_wav_24k(wav_dir / f"{stem}.wav")
        wav_t = torch.from_numpy(wav_24k).unsqueeze(0).to(device)
        mel = vocos.feature_extractor(wav_t)[0].transpose(0, 1).cpu().numpy().astype(np.float32)  # (T_v, 100)

        d = np.load(p)
        t_50 = d["t"].astype(np.float64)
        t_v = np.arange(len(mel), dtype=np.float64) / VOCOS_HZ
        valid = int(np.searchsorted(t_v, t_50[-1], side="right"))
        valid = min(valid, len(mel))
        t_v = t_v[:valid]
        mel = mel[:valid]

        pos_v = resample_linear(t_50, d["pos_3d"], t_v)
        face_v = resample_linear(t_50, d["face"], t_v)
        rms_v = resample_linear(t_50, d["rms"][:, None], t_v)[:, 0]

        pose, pos3d_dim = build_pose_features(
            pos_v, face_v, part=part, face_shift_frames=face_shift_frames
        )
        # Scale velocity from 50 Hz diff to 93.75 Hz diff ratio cleanly
        clips.append(
            ClipData(stem=stem, logmel=mel, rms=rms_v, pose=pose, pos3d_dim=pos3d_dim)
        )
        wavs_24k[stem] = wav_24k[: valid * VOCOS_HOP]
    return clips, wavs_24k


@torch.no_grad()
def vocos_decode(vocos: Vocos, mel_tf: np.ndarray, device: torch.device) -> np.ndarray:
    """Decode (T, 100) Vocos log-mel to 1D float32 24 kHz waveform."""
    m = torch.from_numpy(mel_tf.T.astype(np.float32)).unsqueeze(0).to(device)
    y = vocos.decode(m)[0].cpu().numpy()
    return y.astype(np.float32)


def multi_res_stft_distance(ref: np.ndarray, est: np.ndarray) -> float:
    """Multi-resolution log-magnitude STFT L1 distance (lower is better)."""
    n = min(len(ref), len(est))
    r_t = torch.from_numpy(ref[:n].astype(np.float32))
    e_t = torch.from_numpy(est[:n].astype(np.float32))
    total = 0.0
    for n_fft, hop in ((512, 128), (1024, 256), (2048, 512)):
        win = torch.hann_window(n_fft)
        sr = torch.stft(r_t, n_fft, hop_length=hop, window=win, return_complex=True).abs()
        se = torch.stft(e_t, n_fft, hop_length=hop, window=win, return_complex=True).abs()
        total += float(F.l1_loss(torch.log(se + 1e-5), torch.log(sr + 1e-5)).item())
    return total / 3.0


def train_vocos_model(
    name: str,
    train_clips: list[ClipData],
    val_clips: list[ClipData],
    test_clips: list[ClipData],
    test_wavs: dict[str, np.ndarray],
    vocos: Vocos,
    causal: bool,
    epochs: int,
    steps_per_epoch: int,
    batch_size: int,
    win_len: int,
    device: torch.device,
    ckpt_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    pose_std = Standardizer.fit([c.pose for c in train_clips])
    mel_std = Standardizer.fit([c.logmel for c in train_clips])
    vcal = fit_voicing_threshold(train_clips)

    train_z = [(pose_std.transform(c.pose), mel_std.transform(c.logmel)) for c in train_clips]
    val_z = [(pose_std.transform(c.pose), mel_std.transform(c.logmel)) for c in val_clips]
    test_z = [(pose_std.transform(c.pose), mel_std.transform(c.logmel)) for c in test_clips]

    cfg = ModelConfig(
        pose_dim=train_clips[0].pose.shape[1],
        mel_dim=VOCOS_MELS,
        d_model=192,
        n_heads=6,
        n_layers=4,
        ffn_dim=512,
        dropout=0.1,
        max_len=512,
        causal=causal,
    )
    model = MaskedPoseVoiceTransformer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * steps_per_epoch, eta_min=5e-5
    )

    best_val_l1 = float("inf")
    best_state = None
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
            val_m = eval_pose_to_audio(val_clips, val_preds, vcal)
            if val_m["mel_l1"] < best_val_l1:
                best_val_l1 = val_m["mel_l1"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[vocos:{name}] ep {ep:02d}/{epochs} loss={ep_loss/steps_per_epoch:.4f} "
                f"val_l1={val_m['mel_l1']:.4f} val_rms_r={val_m['rms_r']:.3f} "
                f"val_vf1={val_m['voicing_f1']:.3f} var_ratio={val_m['var_ratio']:.3f}",
                flush=True,
            )

    train_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(cfg),
            "state_dict": model.state_dict(),
            "pose_std": pose_std.to_dict(),
            "mel_std": mel_std.to_dict(),
            "voicing_cal": list(vcal),
            "win_len": win_len,
            "vocos_hz": VOCOS_HZ,
        },
        ckpt_path,
    )

    test_preds = [
        predict_clip_pose_to_audio(model, pz, mel_std, win_len, device)
        for pz, _ in test_z
    ]
    p2a = eval_pose_to_audio(test_clips, test_preds, vcal)

    n_test = len(test_z)
    shuf_preds = [
        predict_clip_pose_to_audio(
            model, _match_length(test_z[(i + 1) % n_test][0], len(test_z[i][0])),
            mel_std, win_len, device,
        )
        for i in range(n_test)
    ]
    shuf_m = eval_pose_to_audio(test_clips, shuf_preds, vcal)

    # Vocode test clips with pretrained Vocos and compute multi-res STFT distance
    mr_stft_vals = []
    mr_stft_shuf = []
    for c, pm, sm in zip(test_clips, test_preds, shuf_preds):
        ref = test_wavs[c.stem]
        est = vocos_decode(vocos, pm, device)
        est_s = vocos_decode(vocos, sm, device)
        mr_stft_vals.append(multi_res_stft_distance(ref, est))
        mr_stft_shuf.append(multi_res_stft_distance(ref, est_s))
    p2a["mr_stft"] = float(np.mean(mr_stft_vals))
    shuf_m["mr_stft"] = float(np.mean(mr_stft_shuf))

    return {
        "name": name,
        "causal": causal,
        "n_params": n_params,
        "train_seconds": round(train_s, 1),
        "pose_to_audio": p2a,
        "shuffled_pose_control": shuf_m,
        "_test_preds": test_preds,
        "_shuf_preds": shuf_preds,
    }


def benchmark_live_cpu_pipeline(
    ckpt_path: Path,
    ctx_frames: int = 140,   # ~1.5 s at 93.75 Hz
    chunk_frames: int = 4,   # 42.7 ms audio chunk
    vocos_ctx: int = 16,     # ConvNeXt lookback context frames for streaming chunk
    n_iters: int = 40,
) -> dict[str, float]:
    """Benchmark end-to-end causal Transformer + Vocos chunk decode on CPU."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = MaskedPoseVoiceTransformer(cfg).eval()
    model.load_state_dict(ckpt["state_dict"])
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").cpu().eval()

    pose = torch.randn(1, ctx_frames, cfg.pose_dim)
    mel_z = torch.zeros(1, ctx_frames, cfg.mel_dim)
    p_mask = torch.zeros(1, ctx_frames, dtype=torch.bool)
    m_mask = torch.ones(1, ctx_frames, dtype=torch.bool)
    mel_chunk = torch.randn(1, VOCOS_MELS, vocos_ctx + chunk_frames)

    with torch.no_grad():
        for _ in range(5):
            model(pose, mel_z, p_mask, m_mask)
            vocos.decode(mel_chunk)

        t_tr, t_voc = [], []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            model(pose, mel_z, p_mask, m_mask)
            t1 = time.perf_counter()
            vocos.decode(mel_chunk)
            t2 = time.perf_counter()
            t_tr.append((t1 - t0) * 1000.0)
            t_voc.append((t2 - t1) * 1000.0)

    tr_med = float(np.median(t_tr))
    voc_med = float(np.median(t_voc))
    chunk_ms = chunk_frames * (1000.0 / VOCOS_HZ)  # 42.67 ms for 4 frames
    total_ms = tr_med + voc_med
    return {
        "ctx_frames": ctx_frames,
        "chunk_frames": chunk_frames,
        "chunk_audio_ms": round(chunk_ms, 2),
        "transformer_median_ms": round(tr_med, 2),
        "transformer_p95_ms": round(float(np.percentile(t_tr, 95)), 2),
        "vocos_median_ms": round(voc_med, 2),
        "vocos_p95_ms": round(float(np.percentile(t_voc, 95)), 2),
        "total_compute_ms": round(total_ms, 2),
        "end_to_end_latency_ms": round(chunk_ms + total_ms, 2),
        "rtf": round(total_ms / chunk_ms, 3),
    }


def _plot_vocos_spectrograms(
    clip: ClipData,
    pred_bidir: np.ndarray,
    pred_causal: np.ndarray,
    pred_body: np.ndarray,
    pred_shuf: np.ndarray,
    fig_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_show = min(int(10.0 * VOCOS_HZ), len(clip.logmel))
    t = np.arange(n_show) / VOCOS_HZ
    vmin, vmax = np.percentile(clip.logmel[:n_show], [2, 99])

    fig, axes = plt.subplots(5, 1, figsize=(13, 9.5), sharex=True)
    panels = [
        ("Ground truth Vocos log-mel (100 bins, 24 kHz)", clip.logmel[:n_show]),
        ("All (bidirectional, +140 ms face aligned) → Vocos", pred_bidir[:n_show]),
        ("All (causal, 0 ms lookahead, +140 ms face aligned) → Vocos", pred_causal[:n_show]),
        ("Body only (16 upper-body joints, causal 0 ms) → Vocos", pred_body[:n_show]),
        ("Control: Shuffled pose → Vocos", pred_shuf[:n_show]),
    ]
    for ax, (title, spec) in zip(axes, panels):
        ax.imshow(spec.T, origin="lower", aspect="auto", extent=[0, t[-1], 0, VOCOS_MELS], vmin=vmin, vmax=vmax, cmap="magma")
        ax.set_ylabel("Mel bin", fontsize=9)
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
    axes[-1].set_xlabel("Time (s)", fontsize=10)
    fig.suptitle(f"BEAT Milestone 3 (Vocos 24 kHz): Held-out clip {clip.stem} — first 10 s", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="BEAT Milestone 3 Vocos pipeline")
    ap.add_argument("--data-dir", type=Path, default=Path("data/beat_m1/extracted_50hz"))
    ap.add_argument("--wav-dir", type=Path, default=Path("data/beat_m1/raw/1"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/beat_m3"))
    ap.add_argument("--fig-dir", type=Path, default=Path("docs/public/sonify"))
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--steps-per-epoch", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--win-len", type=int, default=280)  # ~3.0 s at 93.75 Hz
    ap.add_argument("--bench-only", type=Path, default=None, help="Only run CPU benchmark on given checkpoint")
    args = ap.parse_args()

    if args.bench_only is not None:
        b = benchmark_live_cpu_pipeline(args.bench_only)
        print(json.dumps(b, indent=2))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device).eval()

    train_p, val_p, test_p = split_clip_paths(args.data_dir)
    # +140 ms face alignment at 93.75 Hz = 13 frames
    face_shift = 13

    print("Extracting Vocos 100-bin 93.75 Hz mel datasets...", flush=True)
    tr_all, _ = build_vocos_dataset(train_p, args.wav_dir, vocos, "all", face_shift, device)
    va_all, _ = build_vocos_dataset(val_p, args.wav_dir, vocos, "all", face_shift, device)
    te_all, test_wavs = build_vocos_dataset(test_p, args.wav_dir, vocos, "all", face_shift, device)

    # Vocos roundtrip oracle & mean prior MR-STFT on test clips
    oracle_stft = [
        multi_res_stft_distance(test_wavs[c.stem], vocos_decode(vocos, c.logmel, device))
        for c in te_all
    ]
    mean_mel = np.concatenate([c.logmel for c in tr_all], axis=0).mean(axis=0)
    vcal = fit_voicing_threshold(tr_all)
    mean_preds = [np.broadcast_to(mean_mel, c.logmel.shape).copy() for c in te_all]
    mean_m = eval_pose_to_audio(te_all, mean_preds, vcal)
    mean_m["mr_stft"] = float(np.mean([
        multi_res_stft_distance(test_wavs[c.stem], vocos_decode(vocos, pm, device))
        for c, pm in zip(te_all, mean_preds)
    ]))

    summary: dict[str, Any] = {
        "vocos_model": "charactr/vocos-mel-24khz",
        "vocos_hz": VOCOS_HZ,
        "face_shift_frames": face_shift,
        "oracle_mr_stft": float(np.mean(oracle_stft)),
        "mean_prior": mean_m,
        "models": {},
    }

    runs = [
        ("all_bidir", "all", face_shift, False),
        ("all_causal", "all", face_shift, True),
        ("body_causal", "body", 0, True),
        ("face_causal", "face", face_shift, True),
    ]
    preds_keep: dict[str, list[np.ndarray]] = {}
    for run_name, part, fshift, causal in runs:
        if part == "all":
            tr, va, te = tr_all, va_all, te_all
        else:
            tr, _ = build_vocos_dataset(train_p, args.wav_dir, vocos, part, fshift, device)
            va, _ = build_vocos_dataset(val_p, args.wav_dir, vocos, part, fshift, device)
            te, _ = build_vocos_dataset(test_p, args.wav_dir, vocos, part, fshift, device)

        res = train_vocos_model(
            run_name,
            tr, va, te, test_wavs, vocos,
            causal=causal,
            epochs=args.epochs,
            steps_per_epoch=args.steps_per_epoch,
            batch_size=args.batch_size,
            win_len=args.win_len,
            device=device,
            ckpt_path=args.out_dir / f"{run_name}_vocos.pt",
        )
        preds_keep[run_name] = res.pop("_test_preds")
        if run_name == "all_bidir":
            preds_keep["shuffled"] = res.pop("_shuf_preds")
        else:
            res.pop("_shuf_preds")
        summary["models"][run_name] = res

    # Export 15 s listening-test 24 kHz WAVs for 2 held-out test clips
    sample_dir = args.out_dir / "samples"
    n_s = int(15.0 * VOCOS_HZ)
    for idx in (0, 2):
        c = te_all[idx]
        stem = c.stem
        save_wav(sample_dir / f"{stem}_0_orig.wav", test_wavs[stem][: n_s * VOCOS_HOP], sr=VOCOS_SR)
        save_wav(sample_dir / f"{stem}_1_vocos_oracle.wav", vocos_decode(vocos, c.logmel[:n_s], device), sr=VOCOS_SR)
        save_wav(sample_dir / f"{stem}_2_all_bidir.wav", vocos_decode(vocos, preds_keep["all_bidir"][idx][:n_s], device), sr=VOCOS_SR)
        save_wav(sample_dir / f"{stem}_3_all_causal.wav", vocos_decode(vocos, preds_keep["all_causal"][idx][:n_s], device), sr=VOCOS_SR)
        save_wav(sample_dir / f"{stem}_4_body_causal.wav", vocos_decode(vocos, preds_keep["body_causal"][idx][:n_s], device), sr=VOCOS_SR)
        save_wav(sample_dir / f"{stem}_5_face_causal.wav", vocos_decode(vocos, preds_keep["face_causal"][idx][:n_s], device), sr=VOCOS_SR)
        save_wav(sample_dir / f"{stem}_6_shuffled.wav", vocos_decode(vocos, preds_keep["shuffled"][idx][:n_s], device), sr=VOCOS_SR)

    _plot_vocos_spectrograms(
        te_all[0],
        preds_keep["all_bidir"][0],
        preds_keep["all_causal"][0],
        preds_keep["body_causal"][0],
        preds_keep["shuffled"][0],
        args.fig_dir / "beat-m3-vocos-spectrograms.png",
    )

    out_json = args.out_dir / "results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Milestone 3 Vocos results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
