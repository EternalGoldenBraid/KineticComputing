"""Unit tests for kineticcomputing.sonify.synth."""

from __future__ import annotations

import sys
import threading
import types

import numpy as np
import pytest

from kineticcomputing.sonify.synth import AudioEngine, SimpleReverb, VoiceBank


def test_zero_targets_exact_silence() -> None:
    bank = VoiceBank(n_voices=8, sr=48000, reverb_mix=0.35, reverb_decay=0.55)
    out = bank.render(2048)
    assert out.dtype == np.float32
    assert out.shape == (2048,)
    assert np.all(out == 0.0)


def test_single_voice_440hz_spectrum_and_bounds() -> None:
    sr = 48000
    bank = VoiceBank(n_voices=4, sr=sr, slew_ms=5.0, reverb_mix=0.0, reverb_decay=0.0)
    freqs = np.array([440.0, 220.0, 330.0, 550.0])
    gains = np.array([1.0, 0.0, 0.0, 0.0])
    bank.set_targets(freqs, gains)

    # Warm past slew, then capture steady-state blocks to verify phase continuity too.
    bank.render(1024)
    blocks = [bank.render(512) for _ in range(32)]
    signal = np.concatenate(blocks)

    assert signal.dtype == np.float32
    assert np.all(np.isfinite(signal))
    assert np.max(np.abs(signal)) <= 1.0
    assert np.max(np.abs(signal)) > 0.1

    window = np.hanning(len(signal))
    spectrum = np.abs(np.fft.rfft(signal * window))
    bin_freqs = np.fft.rfftfreq(len(signal), d=1.0 / sr)
    peak_hz = float(bin_freqs[int(np.argmax(spectrum))])
    assert abs(peak_hz - 440.0) < 5.0


def test_transition_to_silence_reverb_tail_decays() -> None:
    sr = 48000
    # Short slew so dry drops out quickly once targets go to zero.
    bank = VoiceBank(n_voices=1, sr=sr, slew_ms=2.0, reverb_mix=0.5, reverb_decay=0.6)
    bank.set_targets(np.array([330.0]), np.array([1.0]))
    for _ in range(16):
        bank.render(512)

    # Release to silence.
    bank.set_targets(np.array([330.0]), np.array([0.0]))
    # Clear the 2ms dry slew (~96 samples).
    bank.render(512)

    # Compare against dry-only bank to verify dry has stopped while wet tail rings.
    dry_bank = VoiceBank(n_voices=1, sr=sr, slew_ms=2.0, reverb_mix=0.0, reverb_decay=0.0)
    dry_bank.set_targets(np.array([330.0]), np.array([1.0]))
    for _ in range(16):
        dry_bank.render(512)
    dry_bank.set_targets(np.array([330.0]), np.array([0.0]))
    dry_bank.render(512)
    dry_after = dry_bank.render(512)
    assert np.max(np.abs(dry_after)) == 0.0

    # Measure RMS across successive windows of the reverb tail.
    early = np.concatenate([bank.render(512) for _ in range(12)])
    mid = np.concatenate([bank.render(512) for _ in range(32)])
    late = np.concatenate([bank.render(512) for _ in range(64)])

    rms_early = float(np.sqrt(np.mean(early**2)))
    rms_mid = float(np.sqrt(np.mean(mid**2)))
    rms_late = float(np.sqrt(np.mean(late**2)))

    assert rms_early > 1e-3
    assert rms_early > rms_mid > rms_late
    assert rms_late < rms_early * 0.2


def test_33_voices_full_gain_bounded_and_finite() -> None:
    sr = 48000
    bank = VoiceBank(n_voices=33, sr=sr, slew_ms=15.0, reverb_mix=0.5, reverb_decay=0.85)
    freqs = np.linspace(80.0, 2400.0, 33)
    gains = np.ones(33)
    bank.set_targets(freqs, gains)

    chunks = [bank.render(512) for _ in range(25)]
    out = np.concatenate(chunks)

    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    assert np.all(out >= -1.0) and np.all(out <= 1.0)
    assert np.max(np.abs(out)) > 0.5


def test_thread_safe_set_targets_zero_reverb() -> None:
    bank = VoiceBank(n_voices=12, sr=48000, slew_ms=10.0, reverb_mix=0.0, reverb_decay=0.0)
    assert bank.reverb_mix == 0.0
    assert bank.reverb_decay == 0.0

    stop = threading.Event()
    errors: list[Exception] = []

    def writer() -> None:
        rng = np.random.default_rng(42)
        try:
            while not stop.is_set():
                freqs = rng.uniform(50.0, 4000.0, size=12)
                gains = rng.uniform(0.0, 1.0, size=12)
                bank.set_targets(freqs, gains)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        for _ in range(60):
            block = bank.render(512)
            assert block.shape == (512,)
            assert np.all(np.isfinite(block))
            assert np.max(np.abs(block)) <= 1.0
    finally:
        stop.set()
        thread.join(timeout=2.0)

    assert not errors

    # Verify stillness returns to exact silence when reverb is off.
    bank.set_targets(np.full(12, 220.0), np.zeros(12))
    for _ in range(5):
        bank.render(512)
    silent = bank.render(512)
    assert np.all(silent == 0.0)


def test_simple_reverb_large_block_matches_chunked() -> None:
    sr = 48000
    rng = np.random.default_rng(7)
    x = rng.standard_normal(10000).astype(np.float32) * 0.2

    rev_big = SimpleReverb(sr=sr, mix=0.4, decay=0.6)
    rev_small = SimpleReverb(sr=sr, mix=0.4, decay=0.6)

    out_big = rev_big.process(x)
    out_small = np.concatenate([rev_small.process(x[i : i + 512]) for i in range(0, len(x), 512)])

    np.testing.assert_allclose(out_big, out_small, rtol=1e-5, atol=1e-6)


def test_property_clamping_and_audio_engine_error_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    bank = VoiceBank(n_voices=2, sr=48000)
    bank.reverb_mix = 2.5
    assert bank.reverb_mix == 1.0
    bank.reverb_mix = -1.0
    assert bank.reverb_mix == 0.0

    bank.reverb_decay = 1.5
    assert bank.reverb_decay == pytest.approx(0.92)
    bank.reverb_decay = -0.5
    assert bank.reverb_decay == 0.0

    fake_sd = types.ModuleType("sounddevice")

    def _fail_stream(*_args, **_kwargs):
        raise RuntimeError("no audio device")

    fake_sd.OutputStream = _fail_stream  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    engine = AudioEngine(bank)
    assert engine.start() is False
    assert engine.error is not None
    assert "no audio device" in engine.error
    engine.stop()


def test_cello_string_and_modal_render_and_decay() -> None:
    for timbre in ("cello-string", "cello-modal"):
        bank = VoiceBank(n_voices=4, sr=48000, reverb_mix=0.0, reverb_decay=0.0, timbre=timbre)
        bank.set_targets(np.array([130.0, 220.0, 330.0, 440.0]), np.array([0.8, 0.5, 0.0, 0.0]))
        excited = np.concatenate([bank.render(512) for _ in range(12)])
        assert np.all(np.isfinite(excited))
        assert np.max(np.abs(excited)) <= 1.0
        assert float(np.sqrt(np.mean(excited**2))) > 0.05

        col = bank.compute_spectrum(n_fft=2048, f_min=30.0, f_max=4000.0, n_bins=48)
        assert col.shape == (48,)
        assert float(np.max(col)) > 0.2

        bank.set_targets(np.array([130.0, 220.0, 330.0, 440.0]), np.zeros(4))
        tail = np.concatenate([bank.render(512) for _ in range(250)])
        assert float(np.sqrt(np.mean(tail[-1024:] ** 2))) < 0.02


def test_extract_modal_basis_recovers_ir_peaks() -> None:
    from kineticcomputing.sonify.synth import extract_modal_basis

    sr = 48000
    t = np.arange(sr // 2, dtype=np.float64) / sr
    target_modes = (130.0, 248.0, 485.0)
    ir = sum(np.exp(-4.0 * t) * np.sin(2.0 * np.pi * f * t) for f in target_modes)
    basis = extract_modal_basis(ir, sr=sr, n_modes=8)
    for f0 in target_modes:
        assert np.min(np.abs(basis.freqs_hz - f0)) < 5.0

