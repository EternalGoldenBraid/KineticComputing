"""Unit tests for BEAT Milestone 1 50 Hz extractor helpers (no raw data required)."""
from __future__ import annotations

import numpy as np

from kineticcomputing.sonify.beat_m1 import (
    N_MELS,
    compute_logmel_50hz,
    lagged_xcorr,
    parse_bvh_header,
    resample_linear,
)


def test_parse_bvh_header_minimal() -> None:
    lines = [
        "HIERARCHY",
        "ROOT Hips",
        "{",
        "  OFFSET 0.0 0.0 0.0",
        "  CHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation",
        "  JOINT Head",
        "  {",
        "    OFFSET 0.0 65.0 0.0",
        "    CHANNELS 3 Xrotation Yrotation Zrotation",
        "    End Site",
        "    {",
        "      OFFSET 0.0 10.0 0.0",
        "    }",
        "  }",
        "}",
        "MOTION",
        "Frames: 2",
        "Frame Time: 0.008333",
        "0 0 0 0 0 0 0 0 0",
    ]
    skel, data_start = parse_bvh_header(lines)
    assert skel.names == ["Hips", "Head"]
    assert skel.parents == [-1, 0]
    assert skel.ch_slice == [(0, 6), (6, 3)]
    assert np.allclose(skel.offsets[1], [0.0, 65.0, 0.0])
    assert abs(skel.frame_time - 0.008333) < 1e-9
    assert lines[data_start].startswith("0 0 0")


def test_logmel_50hz_shape_and_finite() -> None:
    sr = 16000
    t = np.arange(sr, dtype=np.float64) / sr
    wav = (0.5 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    logmel, rms = compute_logmel_50hz(wav, sr, n_frames=50)
    assert logmel.shape == (50, N_MELS)
    assert rms.shape == (50,)
    assert np.all(np.isfinite(logmel))
    assert np.all(rms > 0.2)


def test_lagged_xcorr_sign_convention() -> None:
    rng = np.random.default_rng(0)
    motion = rng.standard_normal(500)
    # Audio follows motion by 5 frames (+100 ms at 50 Hz)
    audio = np.roll(motion, 5)
    lags, r = lagged_xcorr(motion, audio, max_lag=20)
    peak_lag = int(lags[int(np.argmax(r))])
    assert peak_lag == 5


def test_resample_linear_endpoints() -> None:
    t_src = np.linspace(0.0, 1.0, 61)
    y_src = np.stack([t_src, 2.0 * t_src], axis=-1).astype(np.float32)
    t_dst = np.linspace(0.0, 1.0, 51)
    y_dst = resample_linear(t_src, y_src, t_dst)
    assert y_dst.shape == (51, 2)
    assert np.allclose(y_dst[:, 0], t_dst, atol=1e-5)
    assert np.allclose(y_dst[:, 1], 2.0 * t_dst, atol=1e-5)
