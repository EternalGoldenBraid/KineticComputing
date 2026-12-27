"""Milestone 1 data-check extractor for BEAT (haiyangliu0/BEAT, Apache-2.0).

Pure NumPy/SciPy extraction of paired 50 Hz (20 ms) streams from BEAT clips:
  - Audio (.wav, 16 kHz mono) -> 80-band log-mel spectrogram + RMS loudness
  - Body/hands (.bvh, 120 Hz, 75 joints) -> 3D joint positions via FK
  - Face (.json, 60 Hz, 51 ARKit blendshapes) -> resampled blendshape weights

Also runs sync-quality cross-correlation checks (speech loudness vs. jaw/mouth,
hand speed, and upper-body speed) and writes sanity plots for visual inspection.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile


TARGET_HZ = 50.0
N_MELS = 80
MEL_FMIN = 50.0
MEL_FMAX = 7600.0
WIN_SAMPLES = 800   # 50 ms at 16 kHz
HOP_SAMPLES = 320   # 20 ms at 16 kHz (= 50 Hz)
N_FFT = 1024

UPPER_BODY_JOINTS = (
    "Hips", "Spine", "Spine1", "Spine2", "Spine3", "Neck", "Neck1", "Head",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
)
HAND_JOINTS = ("RightHand", "LeftHand")


@dataclass
class BvhSkeleton:
    names: list[str]
    parents: list[int]
    offsets: np.ndarray        # (J, 3) float64
    ch_slice: list[tuple[int, int]]  # (start_col, n_ch) per joint
    frame_time: float


def parse_bvh_header(lines: list[str]) -> tuple[BvhSkeleton, int]:
    """Parse BVH hierarchy and MOTION header; return (skeleton, first_frame_idx)."""
    names: list[str] = []
    parents: list[int] = []
    offsets: list[list[float]] = []
    ch_slice: list[tuple[int, int]] = []
    stack: list[int] = []
    col = 0
    in_end_site = False
    motion_idx = -1

    for idx, raw in enumerate(lines):
        s = raw.strip()
        if not s:
            continue
        if s.startswith("MOTION"):
            motion_idx = idx
            break
        if s.startswith(("ROOT ", "JOINT ")):
            j = len(names)
            names.append(s.split()[1])
            parents.append(stack[-1] if stack else -1)
            offsets.append([0.0, 0.0, 0.0])
            ch_slice.append((col, 0))
            stack.append(j)
            in_end_site = False
        elif s.startswith("End Site"):
            in_end_site = True
            stack.append(-2)
        elif s.startswith("OFFSET ") and not in_end_site and stack:
            parts = s.split()
            offsets[stack[-1]] = [float(parts[1]), float(parts[2]), float(parts[3])]
        elif s.startswith("CHANNELS ") and not in_end_site and stack:
            n_ch = int(s.split()[1])
            ch_slice[stack[-1]] = (col, n_ch)
            col += n_ch
        elif s == "}":
            popped = stack.pop()
            if popped == -2:
                in_end_site = False

    if motion_idx < 0:
        raise ValueError("BVH missing MOTION section")

    frame_time = 1.0 / 120.0
    data_start = motion_idx + 1
    for i in range(motion_idx + 1, min(motion_idx + 6, len(lines))):
        s = lines[i].strip()
        if s.startswith("Frame Time:"):
            frame_time = float(s.split(":")[1].strip())
            data_start = i + 1
            break

    skel = BvhSkeleton(
        names=names,
        parents=parents,
        offsets=np.asarray(offsets, dtype=np.float64),
        ch_slice=ch_slice,
        frame_time=frame_time,
    )
    return skel, data_start


def _rot_xyz(rx_deg: np.ndarray, ry_deg: np.ndarray, rz_deg: np.ndarray) -> np.ndarray:
    """Vectorised intrinsic XYZ rotation matrices R = Rx @ Ry @ Rz, shape (T, 3, 3)."""
    rx = np.deg2rad(rx_deg)
    ry = np.deg2rad(ry_deg)
    rz = np.deg2rad(rz_deg)
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    R = np.empty((len(rx), 3, 3), dtype=np.float64)
    R[:, 0, 0] = cy * cz
    R[:, 0, 1] = -cy * sz
    R[:, 0, 2] = sy
    R[:, 1, 0] = cx * sz + sx * sy * cz
    R[:, 1, 1] = cx * cz - sx * sy * sz
    R[:, 1, 2] = -sx * cy
    R[:, 2, 0] = sx * sz - cx * sy * cz
    R[:, 2, 1] = sx * cz + cx * sy * sz
    R[:, 2, 2] = cx * cy
    return R


def load_bvh_positions(path: Path) -> tuple[BvhSkeleton, np.ndarray, np.ndarray]:
    """Load BVH and run FK; return (skeleton, timestamps_s, positions_m (T, J, 3)).

    BEAT BVH offsets/positions are in centimetres; converted to metres (×0.01).
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    skel, data_start = parse_bvh_header(lines)
    motion_text = "\n".join(lines[data_start:])
    raw = np.fromstring(motion_text, sep=" ", dtype=np.float64)
    n_cols = sum(n for _, n in skel.ch_slice)
    n_frames = raw.size // n_cols
    data = raw[: n_frames * n_cols].reshape(n_frames, n_cols)

    J = len(skel.names)
    pos = np.zeros((n_frames, J, 3), dtype=np.float64)
    rot = np.zeros((n_frames, J, 3, 3), dtype=np.float64)

    for j in range(J):
        c0, nc = skel.ch_slice[j]
        if nc == 6:
            trans = data[:, c0 : c0 + 3]
            R_loc = _rot_xyz(data[:, c0 + 3], data[:, c0 + 4], data[:, c0 + 5])
        elif nc == 3:
            trans = None
            R_loc = _rot_xyz(data[:, c0], data[:, c0 + 1], data[:, c0 + 2])
        else:
            trans = None
            R_loc = np.broadcast_to(np.eye(3), (n_frames, 3, 3)).copy()

        p = skel.parents[j]
        if p < 0:
            pos[:, j, :] = (trans if trans is not None else 0.0) + skel.offsets[j]
            rot[:, j, :, :] = R_loc
        else:
            # pos_j = pos_p + R_p @ offset_j
            pos[:, j, :] = pos[:, p, :] + np.einsum("tij,j->ti", rot[:, p], skel.offsets[j])
            rot[:, j, :, :] = np.einsum("tij,tjk->tik", rot[:, p], R_loc)

    # BEAT BVH uses centimetres; convert to metres.
    pos_m = (pos * 0.01).astype(np.float32)
    t_s = np.arange(n_frames, dtype=np.float64) * skel.frame_time
    return skel, t_s, pos_m


def load_face_json(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load BEAT ARKit facial blendshapes JSON -> (names, t_s, weights (T, 51))."""
    obj = json.loads(path.read_text(encoding="utf-8"))
    names = list(obj["names"])
    frames = obj["frames"]
    t_s = np.array([fr["time"] for fr in frames], dtype=np.float64)
    w = np.array([fr["weights"] for fr in frames], dtype=np.float32)
    return names, t_s, w


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def mel_filterbank(
    sr: int = 16000,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = MEL_FMIN,
    fmax: float = MEL_FMAX,
) -> np.ndarray:
    """Triangular mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fb = np.zeros((n_mels, fft_freqs.size), dtype=np.float64)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - f_l) / max(f_c - f_l, 1e-9)
        dn = (f_r - fft_freqs) / max(f_r - f_c, 1e-9)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))
        # Slaney-style area normalisation
        enorm = 2.0 / max(f_r - f_l, 1e-9)
        fb[m] *= enorm
    return fb


def compute_logmel_50hz(
    wav: np.ndarray,
    sr: int,
    n_frames: int,
    fb: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute centered 50 Hz log-mel (n_frames, N_MELS) and RMS loudness (n_frames,).

    Frame k is centred at sample round(k * sr / TARGET_HZ) = k * 320 for 16 kHz.
    """
    if sr != 16000:
        raise ValueError(f"Expected 16 kHz wav, got {sr} Hz")
    if fb is None:
        fb = mel_filterbank(sr=sr)

    x = wav.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if wav.dtype == np.int16:
        x /= 32768.0
    elif wav.dtype == np.int32:
        x /= 2147483648.0

    half = WIN_SAMPLES // 2
    padded = np.pad(x, (half, half + WIN_SAMPLES), mode="reflect")
    win = np.hanning(WIN_SAMPLES)
    # Build strided frame view centred at t_k = k * HOP_SAMPLES
    starts = np.arange(n_frames, dtype=np.int64) * HOP_SAMPLES
    idx = starts[:, None] + np.arange(WIN_SAMPLES, dtype=np.int64)[None, :]
    frames = padded[idx]  # (n_frames, WIN_SAMPLES)

    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12).astype(np.float32)
    spec = np.fft.rfft(frames * win[None, :], n=N_FFT, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2) / WIN_SAMPLES
    mel = np.maximum(power @ fb.T, 1e-10)
    logmel = np.log(mel).astype(np.float32)
    return logmel, rms


def resample_linear(t_src: np.ndarray, y_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Linearly interpolate (T_src, ...) onto 1D monotonic t_dst."""
    flat = y_src.reshape(y_src.shape[0], -1)
    out = np.empty((t_dst.size, flat.shape[1]), dtype=np.float32)
    for c in range(flat.shape[1]):
        out[:, c] = np.interp(t_dst, t_src, flat[:, c])
    return out.reshape((t_dst.size,) + y_src.shape[1:])


def lagged_xcorr(a: np.ndarray, b: np.ndarray, max_lag: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Normalised Pearson cross-correlation r(lag) for lag in [-max_lag, +max_lag].

    Convention: lag > 0 correlates a[t] with b[t + lag], so if a=motion and
    b=audio_loudness, positive lag means **motion leads audio** by lag frames.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    sa = float(np.std(a))
    sb = float(np.std(b))
    lags = np.arange(-max_lag, max_lag + 1, dtype=np.int32)
    if sa < 1e-12 or sb < 1e-12:
        return lags, np.zeros_like(lags, dtype=np.float64)
    a /= sa
    b /= sb
    n = len(a)
    r = np.empty(lags.size, dtype=np.float64)
    for i, lag in enumerate(lags):
        if lag >= 0:
            r[i] = float(np.mean(a[: n - lag] * b[lag:]))
        else:
            k = -lag
            r[i] = float(np.mean(a[k:] * b[: n - k]))
    return lags, r


def extract_clip(raw_dir: Path, stem: str, out_dir: Path, fb: np.ndarray) -> dict[str, Any]:
    """Extract one BEAT clip to 50 Hz .npz and return audit metrics."""
    sr, wav = wavfile.read(raw_dir / f"{stem}.wav")
    dur_wav = len(wav) / float(sr)

    skel, t_bvh, pos_bvh = load_bvh_positions(raw_dir / f"{stem}.bvh")
    dur_bvh = len(t_bvh) * skel.frame_time

    face_names, t_face, w_face = load_face_json(raw_dir / f"{stem}.json")
    dur_face = (len(t_face) / 60.0) if len(t_face) else 0.0

    dur_common = min(dur_wav, dur_bvh, dur_face)
    n_frames = int(math.floor(dur_common * TARGET_HZ))
    t_50 = np.arange(n_frames, dtype=np.float64) / TARGET_HZ

    logmel, rms = compute_logmel_50hz(wav, sr, n_frames, fb=fb)
    pos_50 = resample_linear(t_bvh, pos_bvh, t_50)
    face_50 = resample_linear(t_face, w_face, t_50)

    # Joint subsets and speeds (m/s)
    name_to_idx = {n: i for i, n in enumerate(skel.names)}
    hand_idx = [name_to_idx[n] for n in HAND_JOINTS if n in name_to_idx]
    body_idx = [name_to_idx[n] for n in UPPER_BODY_JOINTS if n in name_to_idx]
    jaw_idx = face_names.index("jawOpen")
    mouth_idx = [i for i, n in enumerate(face_names) if n.startswith(("mouth", "jaw"))]

    # Root-relative upper-body positions so global translation doesn't swamp gesture speed
    hips_idx = name_to_idx["Hips"]
    rel_pos = pos_50 - pos_50[:, hips_idx : hips_idx + 1, :]
    vel = np.diff(rel_pos, axis=0, prepend=rel_pos[:1]) * TARGET_HZ  # (T, J, 3) m/s
    speed = np.linalg.norm(vel, axis=2)  # (T, J)

    hand_speed = speed[:, hand_idx].mean(axis=1)
    body_speed = speed[:, body_idx].mean(axis=1)
    jaw_open = face_50[:, jaw_idx]
    mouth_speed = np.linalg.norm(
        np.diff(face_50[:, mouth_idx], axis=0, prepend=face_50[:1, mouth_idx]) * TARGET_HZ,
        axis=1,
    )

    # Log-RMS loudness (dB, floor at -60 dB below clip peak)
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    rms_db = np.maximum(rms_db, rms_db.max() - 60.0)

    # Lagged cross-correlations (positive lag = motion leads speech loudness)
    lags, r_jaw = lagged_xcorr(jaw_open, rms_db, max_lag=50)
    _, r_mouth = lagged_xcorr(mouth_speed, rms_db, max_lag=50)
    _, r_hand = lagged_xcorr(hand_speed, rms_db, max_lag=50)
    _, r_body = lagged_xcorr(body_speed, rms_db, max_lag=50)

    # Also check skeleton height sanity (Head - Hips Y in metres)
    head_idx = name_to_idx["Head"]
    head_above_hips_m = float(np.median(pos_50[:, head_idx, 1] - pos_50[:, hips_idx, 1]))

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"{stem}.npz",
        t=t_50.astype(np.float32),
        logmel=logmel,
        rms=rms,
        pos_3d=pos_50,
        face=face_50,
    )

    def _peak(r: np.ndarray) -> tuple[float, int]:
        k = int(np.argmax(r))
        return float(r[k]), int(lags[k] * (1000 / TARGET_HZ))

    nonfinite = int(
        (~np.isfinite(logmel)).sum()
        + (~np.isfinite(pos_50)).sum()
        + (~np.isfinite(face_50)).sum()
    )
    return {
        "stem": stem,
        "sr": int(sr),
        "n_frames_50hz": n_frames,
        "dur_wav_s": round(dur_wav, 4),
        "dur_bvh_s": round(dur_bvh, 4),
        "dur_face_s": round(dur_face, 4),
        "max_dur_diff_ms": round(
            max(abs(dur_wav - dur_bvh), abs(dur_wav - dur_face)) * 1000.0, 2
        ),
        "nonfinite_values": nonfinite,
        "head_above_hips_m": round(head_above_hips_m, 3),
        "hand_speed_median_mps": round(float(np.median(hand_speed)), 4),
        "jaw_peak_r": round(_peak(r_jaw)[0], 4),
        "jaw_peak_lag_ms": _peak(r_jaw)[1],
        "mouth_peak_r": round(_peak(r_mouth)[0], 4),
        "mouth_peak_lag_ms": _peak(r_mouth)[1],
        "hand_peak_r": round(_peak(r_hand)[0], 4),
        "hand_peak_lag_ms": _peak(r_hand)[1],
        "body_peak_r": round(_peak(r_body)[0], 4),
        "body_peak_lag_ms": _peak(r_body)[1],
        "_curves": {
            "lags_ms": (lags * (1000.0 / TARGET_HZ)).tolist(),
            "jaw": r_jaw.tolist(),
            "mouth": r_mouth.tolist(),
            "hand": r_hand.tolist(),
            "body": r_body.tolist(),
        },
    }


def run_milestone1(
    raw_dir: Path = Path("data/beat_m1/raw/1"),
    out_dir: Path = Path("data/beat_m1/extracted_50hz"),
    fig_dir: Path = Path("docs/public/sonify"),
) -> dict[str, Any]:
    """Run full Milestone 1 extraction, audit, and sanity plot generation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stems = sorted(p.stem for p in raw_dir.glob("*.wav"))
    if not stems:
        raise FileNotFoundError(f"No .wav clips found in {raw_dir}")

    fb = mel_filterbank()
    clips: list[dict[str, Any]] = []
    curves = {"jaw": [], "mouth": [], "hand": [], "body": []}
    lags_ms: np.ndarray | None = None

    for i, stem in enumerate(stems, 1):
        rec = extract_clip(raw_dir, stem, out_dir, fb)
        c = rec.pop("_curves")
        if lags_ms is None:
            lags_ms = np.asarray(c["lags_ms"], dtype=np.float64)
        for k in curves:
            curves[k].append(c[k])
        clips.append(rec)
        if i % 15 == 0 or i == len(stems):
            print(f"  extracted {i}/{len(stems)} clips ({stem})")

    assert lags_ms is not None
    arr = {k: np.asarray(v, dtype=np.float64) for k, v in curves.items()}

    total_frames = sum(c["n_frames_50hz"] for c in clips)
    total_s = total_frames / TARGET_HZ
    max_diff_ms = max(c["max_dur_diff_ms"] for c in clips)
    total_nonfinite = sum(c["nonfinite_values"] for c in clips)

    def _agg(name: str) -> dict[str, Any]:
        med_curve = np.median(arr[name], axis=0)
        q25 = np.percentile(arr[name], 25, axis=0)
        q75 = np.percentile(arr[name], 75, axis=0)
        k = int(np.argmax(med_curve))
        r_zero = float(med_curve[len(lags_ms) // 2])
        clip_peaks = [c[f"{name}_peak_r"] for c in clips]
        clip_lags = [c[f"{name}_peak_lag_ms"] for c in clips]
        return {
            "median_curve_peak_r": round(float(med_curve[k]), 4),
            "median_curve_peak_lag_ms": int(lags_ms[k]),
            "median_curve_r_at_0ms": round(r_zero, 4),
            "clip_peak_r_median": round(float(np.median(clip_peaks)), 4),
            "clip_peak_r_iqr": [
                round(float(np.percentile(clip_peaks, 25)), 4),
                round(float(np.percentile(clip_peaks, 75)), 4),
            ],
            "clip_peak_lag_ms_median": round(float(np.median(clip_lags)), 1),
            "clip_peak_lag_ms_iqr": [
                round(float(np.percentile(clip_lags, 25)), 1),
                round(float(np.percentile(clip_lags, 75)), 1),
            ],
            "_med": med_curve,
            "_q25": q25,
            "_q75": q75,
        }

    agg = {k: _agg(k) for k in ("jaw", "mouth", "hand", "body")}

    # --- Figure 1: 15-second aligned clip excerpt ---
    fig_dir.mkdir(parents=True, exist_ok=True)
    # Pick a representative clip near median jaw correlation
    med_jaw = np.median([c["jaw_peak_r"] for c in clips])
    rep = min(clips, key=lambda c: abs(c["jaw_peak_r"] - med_jaw))
    rep_stem = rep["stem"]
    npz = np.load(out_dir / f"{rep_stem}.npz")
    skel, _, _ = load_bvh_positions(raw_dir / f"{rep_stem}.bvh")
    face_names, _, _ = load_face_json(raw_dir / f"{rep_stem}.json")

    t = npz["t"]
    t0, t1 = 10.0, 25.0
    m = (t >= t0) & (t <= t1)
    ts = t[m] - t0
    lm = npz["logmel"][m]
    rms = npz["rms"][m]
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    rms_db = np.maximum(rms_db, rms_db.max() - 55.0)
    pos = npz["pos_3d"][m]
    face = npz["face"][m]

    n2i = {n: i for i, n in enumerate(skel.names)}
    hips = n2i["Hips"]
    rel = pos - pos[:, hips : hips + 1, :]
    spd = np.linalg.norm(np.diff(rel, axis=0, prepend=rel[:1]) * TARGET_HZ, axis=2)
    h_spd = spd[:, [n2i[n] for n in HAND_JOINTS]].mean(axis=1)
    b_spd = spd[:, [n2i[n] for n in UPPER_BODY_JOINTS]].mean(axis=1)
    jaw = face[:, face_names.index("jawOpen")]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(4, 1, figsize=(10.5, 6.8), sharex=True,
                             gridspec_kw={"height_ratios": [1.8, 1.0, 1.0, 1.1]})
    fig.patch.set_facecolor("#ffffff")

    im = axes[0].imshow(
        lm.T, origin="lower", aspect="auto", cmap="magma",
        extent=[ts[0], ts[-1], 0, N_MELS],
        vmin=np.percentile(lm, 5), vmax=np.percentile(lm, 99.5),
    )
    axes[0].set_ylabel("Mel bin\n(50–7600 Hz)")
    axes[0].set_title(
        f"BEAT Speaker 1 ({rep_stem}, 10–25 s): paired 50 Hz log-mel, face, and 3D mocap",
        fontsize=11, fontweight="bold", pad=8,
    )

    axes[1].plot(ts, rms_db, color="#1f4e79", lw=1.2)
    axes[1].fill_between(ts, rms_db.min(), rms_db, color="#1f4e79", alpha=0.14)
    axes[1].set_ylabel("Speech RMS\n(dB)")
    axes[1].grid(axis="x", alpha=0.25)

    axes[2].plot(ts, jaw, color="#c0392b", lw=1.2, label="jawOpen (ARKit)")
    axes[2].fill_between(ts, 0, jaw, color="#c0392b", alpha=0.14)
    axes[2].set_ylabel("Face\njawOpen")
    axes[2].set_ylim(-0.02, max(0.55, float(jaw.max()) * 1.15))
    axes[2].grid(axis="x", alpha=0.25)

    axes[3].plot(ts, h_spd, color="#2e7d32", lw=1.2, label="Hands (L/R wrist speed)")
    axes[3].plot(ts, b_spd, color="#8e44ad", lw=1.1, alpha=0.85, label="Upper body (16 joints)")
    axes[3].set_ylabel("3D speed\n(m/s)")
    axes[3].set_xlabel("Time within excerpt (s)  [50 Hz shared grid, 20 ms hop]")
    axes[3].set_ylim(-0.03, float(h_spd.max()) * 1.18)
    axes[3].legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.5)
    axes[3].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig1_path = fig_dir / "beat-m1-clip-excerpt.png"
    fig.savefig(fig1_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Sync cross-correlation across all clips ---
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.2, 4.5), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor("#ffffff")

    styles = [
        ("mouth", "Face: mouth speed", "#e67e22"),
        ("jaw", "Face: jawOpen", "#c0392b"),
        ("hand", "Hands: L/R wrist speed", "#2e7d32"),
        ("body", "Upper body: 16-joint speed", "#8e44ad"),
    ]
    for key, label, col in styles:
        med = agg[key]["_med"]
        q25 = agg[key]["_q25"]
        q75 = agg[key]["_q75"]
        pk_r = agg[key]["median_curve_peak_r"]
        pk_lag = agg[key]["median_curve_peak_lag_ms"]
        axL.plot(lags_ms, med, color=col, lw=2.0, label=f"{label} (peak r={pk_r:.2f} @ {pk_lag:+d} ms)")
        axL.fill_between(lags_ms, q25, q75, color=col, alpha=0.14)

    axL.axvline(0, color="#444444", ls="--", lw=1.0, alpha=0.7)
    axL.axhline(0, color="#888888", ls=":", lw=0.9, alpha=0.7)
    axL.set_xlim(-1000, 1000)
    axL.set_ylim(-0.18, 0.43)
    axL.set_xlabel("Lag Δt (ms)   [+ = motion leads speech loudness]")
    axL.set_ylabel("Pearson r with speech RMS (dB)")
    axL.set_title(
        f"Sync check across n={len(clips)} clips ({total_s/60:.1f} min): median & IQR",
        fontsize=10.5, fontweight="bold",
    )
    axL.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.94)
    axL.grid(alpha=0.22)

    # Right panel: clip-level peak r vs peak lag for all four streams
    for key, label, col, marker in [
        ("mouth", "Mouth speed", "#e67e22", "D"),
        ("jaw", "jawOpen", "#c0392b", "o"),
        ("hand", "Hand speed", "#2e7d32", "^"),
        ("body", "Body speed", "#8e44ad", "s"),
    ]:
        xs = [c[f"{key}_peak_lag_ms"] for c in clips]
        ys = [c[f"{key}_peak_r"] for c in clips]
        axR.scatter(xs, ys, s=22, alpha=0.68, color=col, marker=marker, label=label, edgecolors="none")

    axR.axvline(0, color="#444444", ls="--", lw=1.0, alpha=0.7)
    axR.set_xlim(-1050, 1050)
    axR.set_ylim(0.0, 0.48)
    axR.set_xlabel("Per-clip peak lag Δt (ms)")
    axR.set_ylabel("Per-clip peak Pearson r")
    axR.set_title("Per-clip peak correlation & lag", fontsize=10.5, fontweight="bold")
    axR.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.94)
    axR.grid(alpha=0.22)

    fig.tight_layout()
    fig2_path = fig_dir / "beat-m1-sync-xcorr.png"
    fig.savefig(fig2_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Strip numpy arrays before JSON serialisation
    agg_json = {
        k: {kk: vv for kk, vv in d.items() if not kk.startswith("_")}
        for k, d in agg.items()
    }
    summary = {
        "dataset": "haiyangliu0/BEAT (beat_english_v0.2.1, speaker 1_wayne)",
        "licence": "Apache-2.0",
        "target_hz": TARGET_HZ,
        "n_clips": len(clips),
        "total_frames_50hz": total_frames,
        "total_duration_s": round(total_s, 2),
        "total_duration_min": round(total_s / 60.0, 2),
        "max_stream_dur_diff_ms": max_diff_ms,
        "total_nonfinite_values": total_nonfinite,
        "head_above_hips_median_m": round(float(np.median([c["head_above_hips_m"] for c in clips])), 3),
        "n_bvh_joints": len(skel.names),
        "n_face_blendshapes": len(face_names),
        "n_mels": N_MELS,
        "representative_clip": rep_stem,
        "sync_summary": agg_json,
        "clips": clips,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_milestone1()
    print(json.dumps({k: v for k, v in s.items() if k != "clips"}, indent=2))
