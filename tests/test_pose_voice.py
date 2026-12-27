"""Unit tests for Milestone 2 pose-voice data, baselines, and metrics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kineticcomputing.sonify.beat_m1 import N_MELS
from kineticcomputing.sonify.pose_voice import (
    ClipData,
    Standardizer,
    build_pose_features,
    eval_audio_to_pose,
    eval_pose_to_audio,
    fit_voicing_threshold,
    logmel_to_wav_griffin_lim,
    run_trivial_baselines,
)


def _make_synthetic_clip(stem: str, T: int = 200, seed: int = 0) -> ClipData:
    rng = np.random.default_rng(seed)
    pos = np.cumsum(rng.normal(0, 0.01, size=(T, 75, 3)), axis=0).astype(np.float32)
    face = np.clip(rng.normal(0.2, 0.1, size=(T, 51)), 0.0, 1.0).astype(np.float32)
    pose, pos3d_dim = build_pose_features(pos, face, part="body")
    # Make log-mel correlate with pose speed so energy_only beats mean_prior
    half = pose.shape[1] // 2
    spd = np.linalg.norm(pose[:, half:], axis=-1, keepdims=True)
    logmel = (-6.0 + 2.5 * spd + rng.normal(0, 0.3, size=(T, N_MELS))).astype(np.float32)
    rms = np.exp(0.3 * (-6.0 + 2.5 * spd[:, 0])).astype(np.float32)
    return ClipData(stem=stem, logmel=logmel, rms=rms, pose=pose, pos3d_dim=pos3d_dim)


def test_build_pose_features_shapes_and_causality() -> None:
    rng = np.random.default_rng(1)
    pos = rng.normal(size=(50, 75, 3)).astype(np.float32)
    face = rng.uniform(0, 1, size=(50, 51)).astype(np.float32)

    f_body, d_body = build_pose_features(pos, face, part="body")
    f_bh, d_bh = build_pose_features(pos, face, part="body_hands")
    f_face, d_face = build_pose_features(pos, face, part="face")
    f_all, d_all = build_pose_features(pos, face, part="all")

    assert d_body == 16 * 3 and f_body.shape == (50, 16 * 6)
    assert d_bh == 62 * 3 and f_bh.shape == (50, 62 * 6)
    assert d_face == 0 and f_face.shape == (50, 51 * 2)
    assert d_all == 62 * 3 and f_all.shape == (50, 62 * 6 + 51 * 2)

    # Strict causality: mutating future frames t >= 25 must not change features at t < 25
    pos2 = pos.copy()
    face2 = face.copy()
    pos2[25:] += 10.0
    face2[25:] += 1.0
    f_all2, _ = build_pose_features(pos2, face2, part="all")
    np.testing.assert_array_equal(f_all[:25], f_all2[:25])


def test_trivial_baselines_and_metrics() -> None:
    train = [_make_synthetic_clip(f"tr_{i}", T=250, seed=i) for i in range(4)]
    test = [_make_synthetic_clip(f"te_{i}", T=200, seed=100 + i) for i in range(2)]
    p_std = Standardizer.fit([c.pose for c in train])
    vcal = fit_voicing_threshold(train)

    res = run_trivial_baselines(train, test, p_std, vcal, nn_stride=2)
    assert set(res.keys()) == {"mean_prior", "energy_only", "static_nn"}
    # Mean prior has zero temporal variance (mush!)
    assert res["mean_prior"]["var_ratio"] == pytest.approx(0.0, abs=1e-6)
    # Energy-only should beat mean prior on this speed-coupled synthetic signal
    assert res["energy_only"]["mel_l1"] < res["mean_prior"]["mel_l1"]
    assert res["energy_only"]["rms_r"] > 0.5

    # Audio->pose diagnostic
    a2p = eval_audio_to_pose(test, [c.pose for c in test], p_std)
    assert a2p["mpjpe_mm"] == pytest.approx(0.0, abs=1e-5)
    assert a2p["vel_r"] == pytest.approx(1.0, abs=1e-5)


def test_griffin_lim_roundtrip_shape_and_finite() -> None:
    mel = np.full((60, N_MELS), -5.0, dtype=np.float32)
    wav = logmel_to_wav_griffin_lim(mel, n_iter=8)
    assert wav.ndim == 1
    assert len(wav) > 16000  # > 1 s for 60 frames at 50 Hz
    assert np.isfinite(wav).all()
    assert np.max(np.abs(wav)) <= 0.91
