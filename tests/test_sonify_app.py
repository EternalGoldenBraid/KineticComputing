"""Focused tests for `kineticcomputing.sonify.app`."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from kineticcomputing.interface.graph import MP_POSE33
from kineticcomputing.sonify.app import (
    SonifyController,
    SyntheticPoseSource,
    main,
    normalise_pose2d,
)
from kineticcomputing.sonify.kinematics import VOICE_PRESETS


def test_synthetic_pose_source_shapes_stillness_and_motion():
    src = SyntheticPoseSource()
    X0, ok0 = src.sample(0.2)
    X1, ok1 = src.sample(0.8)

    assert X0.shape == (MP_POSE33.n, 3)
    assert ok0.shape == (MP_POSE33.n,)
    assert ok0.dtype == bool
    assert bool(np.all(ok0))
    # Stillness hold produces identical frames
    assert src.phase_name(0.5) == "still"
    np.testing.assert_allclose(X0, X1, atol=1e-12)

    # Motion phase raises wrists significantly from rest to overhead hold
    assert src.phase_name(1.5) == "raise"
    assert src.phase_name(3.5) == "hold"
    X_mid, _ = src.sample(1.5)
    X_top, _ = src.sample(3.5)
    assert float(X_mid[15, 1]) > float(X0[15, 1])
    assert float(X_top[15, 1]) > float(X_mid[15, 1])
    # Coordinates stay within expected body-relative envelope
    assert float(np.max(np.abs(X_top[:, 0]))) < 1.0
    assert float(np.max(np.abs(X_top[:, 1]))) < 1.1


def test_normalise_pose2d_maps_and_masks():
    pts = np.full((MP_POSE33.n, 2), 0.5)
    pts[15] = [0.25, 0.25]  # upper-left in image
    ok = np.ones(MP_POSE33.n, dtype=bool)
    ok[0] = False

    X, ok_out = normalise_pose2d(pts, ok, aspect=4 / 3, mirror=True)
    assert X.shape == (MP_POSE33.n, 3)
    assert not ok_out[0]
    assert np.allclose(X[0], 0.0)
    # Mirrored x > 0 and y up > 0 for image point (0.25, 0.25)
    assert X[15, 0] > 0.0
    assert X[15, 1] > 0.0
    assert X[15, 2] == 0.0


def test_sonify_controller_controls_and_step():
    ctrl = SonifyController()
    assert ctrl.pitch_cfg.mode == "continuous"
    assert ctrl.cycle_mode() == "edo"
    assert ctrl.cycle_mode() == "harmonic"
    assert ctrl.cycle_mode() == "continuous"

    assert ctrl.step_edo(50) == 36
    assert ctrl.step_edo(-100) == 2

    assert ctrl.step_quant(0.5) == 0.5
    assert ctrl.step_quant(1.0) == 1.0
    assert ctrl.step_quant(-2.0) == 0.0

    assert ctrl.voice_preset == "major13"
    assert ctrl.cycle_voices() == "upper7"
    assert ctrl.cycle_voices() == "all33"
    assert ctrl.cycle_voices() == "major13"

    assert ctrl.step_reverb_decay(5.0) == 0.9
    assert ctrl.step_reverb_decay(-5.0) == 0.0

    src = SyntheticPoseSource()
    dt = 1.0 / 30.0
    # Step into the active raise phase (t = 1.5s)
    state, freqs, gains = None, None, None
    for k in range(45):
        X, ok = src.sample(k * dt)
        state, freqs, gains = ctrl.step(k * dt, X, ok)

    assert state is not None
    assert freqs.shape == (MP_POSE33.n,)
    assert gains.shape == (MP_POSE33.n,)
    active = set(VOICE_PRESETS["major13"])
    inactive = [i for i in range(MP_POSE33.n) if i not in active]
    assert np.allclose(gains[inactive], 0.0)
    assert float(np.max(gains)) > 0.0

    # Mute zeroes output gains
    assert ctrl.toggle_mute() is True
    X, ok = src.sample(45 * dt)
    _, _, muted_gains = ctrl.step(45 * dt, X, ok)
    assert np.allclose(muted_gains, 0.0)
    assert ctrl.toggle_mute() is False


def test_sonify_controller_keyboard_bindings():
    import pygame as pg

    ctrl = SonifyController()
    assert ctrl.handle_key(pg.K_m, "m", 0) is True
    assert ctrl.pitch_cfg.mode == "edo"
    assert ctrl.handle_key(pg.K_RIGHTBRACKET, "]", 0) is True
    assert ctrl.pitch_cfg.edo_steps == 13
    assert ctrl.handle_key(pg.K_LEFTBRACKET, "[", 0) is True
    assert ctrl.pitch_cfg.edo_steps == 12
    assert ctrl.handle_key(pg.K_q, "Q", pg.KMOD_SHIFT) is True
    assert ctrl.pitch_cfg.quant_strength == 0.1
    assert ctrl.handle_key(pg.K_q, "q", 0) is True
    assert ctrl.pitch_cfg.quant_strength == 0.0
    assert ctrl.handle_key(pg.K_v, "v", 0) is True
    assert ctrl.voice_preset == "upper7"
    assert ctrl.handle_key(pg.K_b, "b", 0) is True
    assert ctrl.spectral_preset == "bass"
    assert ctrl.handle_key(pg.K_b, "b", 0) is True
    assert ctrl.spectral_preset == "sub-wide"
    assert ctrl.pitch_cfg.f_min == 5.0
    decay0 = ctrl.bank.reverb_decay
    assert ctrl.handle_key(pg.K_r, "R", pg.KMOD_SHIFT) is True
    assert ctrl.bank.reverb_decay == round(min(0.9, decay0 + 0.05), 2)
    assert ctrl.handle_key(pg.K_r, "r", 0) is True
    assert ctrl.bank.reverb_decay == round(decay0, 2)
    diff0 = ctrl.diffuser.diffusivity
    assert ctrl.handle_key(pg.K_l, "L", pg.KMOD_SHIFT) is True
    assert ctrl.diffuser.diffusivity == round(diff0 + 0.1, 2)
    assert ctrl.handle_key(pg.K_l, "l", 0) is True
    assert ctrl.diffuser.diffusivity == round(diff0, 2)
    assert ctrl.handle_key(pg.K_p, "p", 0) is True
    assert ctrl.diffuser.paused is True
    assert ctrl.handle_key(pg.K_p, "p", 0) is True
    assert ctrl.diffuser.paused is False
    assert ctrl.handle_key(pg.K_SPACE, " ", 0) is True
    assert ctrl.muted is True
    assert ctrl.handle_key(pg.K_x, "x", 0) is False


def test_headless_screenshot_cli_produces_valid_png(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    out_png = tmp_path / "sonify_frame.png"
    rc = main(["--synthetic", "--no-audio", "--screenshot", str(out_png), "--frames", "45"])
    assert rc == 0
    assert out_png.exists()
    data = out_png.read_bytes()
    assert len(data) > 1000
    # Valid PNG magic header
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_list_devices_cli_exits_zero(capsys):
    rc = main(["--list-devices"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "RGB cameras:" in out
    assert "Audio output devices:" in out


def test_normalise_pose2d_masks_out_of_frame_landmarks():
    from kineticcomputing.sonify.app import normalise_pose2d

    pts = np.full((MP_POSE33.n, 2), 0.5, dtype=float)
    ok = np.ones(MP_POSE33.n, dtype=bool)
    # Put lower-body knees/ankles outside the bottom edge of the camera frame
    pts[25] = [0.5, 1.15]
    pts[26] = [0.5, 1.25]
    pts[27] = [0.01, 0.5]  # within 2% edge margin

    X_clip, ok_clip = normalise_pose2d(pts, ok, clip_to_frame=True, frame_margin=0.02)
    assert not ok_clip[25] and not ok_clip[26] and not ok_clip[27]
    assert ok_clip[11] and ok_clip[12]  # shoulders inside frame stay valid
    assert np.all(X_clip[25] == 0.0)

    _, ok_raw = normalise_pose2d(pts, ok, clip_to_frame=False)
    assert ok_raw[25] and ok_raw[26] and ok_raw[27]


def test_multi_graph_modes_and_timbre_switching(tmp_path: Path, monkeypatch):
    import pygame as pg

    ctrl = SonifyController()
    assert ctrl.graph == "mp_pose33"
    assert ctrl.handle_key(pg.K_t, "t", 0) is True
    assert ctrl.bank.timbre == "cello-string"
    assert ctrl.handle_key(pg.K_t, "t", 0) is True
    assert ctrl.bank.timbre == "cello-modal"

    for graph, expected_n in (("hand21", 21), ("face10", 10), ("mp_pose33", 33)):
        ctrl.set_graph(graph)
        src = SyntheticPoseSource(graph=graph)
        X, ok = src.sample(2.0)
        assert X.shape == (expected_n, 3)
        state, freqs, gains = ctrl.step(2.0, X, ok)
        assert state.x.shape == (expected_n, 3)
        assert freqs.shape == (expected_n,)
        assert gains.shape == (expected_n,)

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    out_png = tmp_path / "hand_cello.png"
    rc = main(["--synthetic", "--graph", "hand21", "--timbre", "cello-modal", "--no-audio", "--screenshot", str(out_png), "--frames", "60"])
    assert rc == 0
    assert out_png.exists() and out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"



