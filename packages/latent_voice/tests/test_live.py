"""Tests for `latent_voice.live` (knots, engine state machine, HTTP + WebSocket API)."""

from __future__ import annotations

from pathlib import Path
import threading
import time

import numpy as np
import pytest
import torch

from latent_voice.live.audio import AudioConfig, DuplexAudioStream
from latent_voice.live.runtime import (
    LiveLatentEngine,
    compress_knots,
    interpolate_knots,
    load_pcn_checkpoint,
)
from latent_voice.pcn import SensorimotorPCN


class _MockCodec:
    """Deterministic fast codec with exact 14-frame causal roundtrip lag."""

    def __init__(self, sr: int = 48000, hop: int = 2048, latent_dim: int = 8, lag: int = 14):
        self.sr = sr
        self.hop = hop
        self.latent_dim = latent_dim
        self.roundtrip_lag = lag

    def encode(self, wav: np.ndarray | torch.Tensor) -> np.ndarray:
        w = np.asarray(wav, dtype=np.float32).reshape(-1)
        n = max(1, w.size // self.hop)
        out = np.zeros((n, self.latent_dim), dtype=np.float32)
        for i in range(n):
            blk = w[i * self.hop : (i + 1) * self.hop]
            out[i, 0] = float(np.mean(blk)) * 4.0
            out[i, 1] = float(np.sqrt(np.mean(blk * blk))) * 4.0
        return out

    def decode(self, z_frames: np.ndarray | torch.Tensor) -> np.ndarray:
        z = np.asarray(z_frames, dtype=np.float32)
        T = z.shape[0]
        wav = np.zeros(T * self.hop, dtype=np.float32)
        for i in range(T):
            # Shift signal by roundtrip_lag inside decoded buffer
            dst = i + self.roundtrip_lag
            if dst < T:
                wav[dst * self.hop : (dst + 1) * self.hop] = np.clip(z[i, 0] * 0.25, -0.9, 0.9)
        return wav

    def plant(self, z_frames: torch.Tensor) -> torch.Tensor:
        z_np = z_frames.detach().cpu().numpy().astype(np.float32)
        T = len(z_np)
        pad = np.repeat(z_np[-1:], self.roundtrip_lag, axis=0)
        wav = self.decode(np.concatenate([z_np, pad], axis=0))
        z_h = self.encode(wav)[self.roundtrip_lag : self.roundtrip_lag + T]
        return torch.as_tensor(z_h, dtype=torch.float32)


def test_knots_roundtrip_and_validation() -> None:
    hz = 48000 / 2048
    T = 40
    t = np.linspace(0.0, 1.0, T, dtype=np.float32)
    traj = np.stack([t, 1.0 - t, np.zeros_like(t)], axis=1)
    knots = compress_knots(traj, hz=hz, target_hz=5.0, max_knots=10)
    assert 2 <= len(knots) <= 10
    assert knots[0]["t"] == 0.0
    recon = interpolate_knots(knots, duration_s=(T - 1) / hz, hz=hz, dim=3)
    assert recon.shape[1] == 3
    assert np.allclose(recon[0], traj[0], atol=1e-3)
    assert np.allclose(recon[-1], traj[-1], atol=1e-3)

    with pytest.raises(ValueError):
        interpolate_knots([{"t": 0.0, "v": [1.0, 2.0]}], duration_s=0.5, hz=hz, dim=3)


def test_engine_ptt_imitate_and_speak() -> None:
    codec = _MockCodec()
    pcn = SensorimotorPCN(latent_dim=8, hidden_dim=16, seed=7)
    audio = DuplexAudioStream(AudioConfig(sr=48000, hop=2048, dummy=True))
    engine = LiveLatentEngine(codec=codec, pcn=pcn, audio=audio, perceive_steps=6)

    # Simulate PTT capture of 6 mic frames
    engine.set_ptt(True)
    for k in range(6):
        blk = np.full(2048, 0.08 * (k + 1) / 6.0, dtype=np.float32)
        frame = engine.process_mic_block(blk)
        assert frame["mode"] == "LISTENING"
        assert len(frame["spec"]) == 32
        assert len(frame["wave"]) == 32
    engine.set_ptt(False)

    utts = engine.recent_utterances()
    assert len(utts) == 1
    assert utts[0]["kind"] == "human"
    assert utts[0]["n_frames"] == 6
    assert len(utts[0]["x_knots"]) >= 2

    # Imitate last human utterance
    imit = engine.imitate_last(steps=2)
    assert imit.kind == "imitation"
    assert imit.n_frames == 6
    assert audio.queued_out_blocks == 6

    # Speak from belief knots
    audio.clear_playback()
    knots = [
        {"t": 0.0, "v": [0.0] * 16},
        {"t": 0.5, "v": [0.4] * 16},
    ]
    spoken = engine.speak_knots(knots, duration_s=0.5, settle_steps=1)
    assert spoken.kind == "agent"
    assert spoken.n_frames >= 10
    assert len(spoken.z_heard_knots) >= 2
    assert audio.queued_out_blocks == spoken.n_frames


def test_starlette_http_and_ws_contract() -> None:
    starlette_tc = pytest.importorskip("starlette.testclient")
    from latent_voice.live.server import create_app

    codec = _MockCodec()
    pcn = SensorimotorPCN(latent_dim=8, hidden_dim=16, seed=3)
    audio = DuplexAudioStream(AudioConfig(sr=48000, hop=2048, dummy=True))
    engine = LiveLatentEngine(codec=codec, pcn=pcn, audio=audio, perceive_steps=4)
    app = create_app(engine, manage_lifecycle=False)

    with starlette_tc.TestClient(app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "Latent Voice" in r_html.text

        st = client.get("/api/state").json()
        assert st["mode"] == "IDLE"
        assert st["codec"]["roundtrip_lag"] == 14
        assert st["pcn"]["hidden_dim"] == 16

        # Imitate before any human utterance -> 400
        assert client.post("/api/imitate", json={"steps": 2}).status_code == 400

        # Record a human utterance via PTT + wait_for_utterance in background
        def _record():
            time.sleep(0.05)
            engine.set_ptt(True)
            for _ in range(4):
                engine.process_mic_block(np.full(2048, 0.1, dtype=np.float32))
            engine.set_ptt(False)

        t = threading.Thread(target=_record, daemon=True)
        t.start()
        r_listen = client.post("/api/listen", json={"timeout_s": 2.0, "after_id": 0})
        t.join(timeout=2.0)
        assert r_listen.status_code == 200
        data = r_listen.json()
        assert data["timeout"] is False
        assert data["utterance"]["kind"] == "human"

        # Now imitate & speak succeed
        r_imit = client.post("/api/imitate", json={"steps": 2})
        assert r_imit.status_code == 200
        assert r_imit.json()["utterance"]["kind"] == "imitation"

        r_spk = client.post(
            "/api/speak",
            json={
                "duration_s": 0.4,
                "x_knots": [{"t": 0.0, "v": [0.0] * 16}, {"t": 0.4, "v": [0.2] * 16}],
            },
        )
        assert r_spk.status_code == 200
        assert r_spk.json()["utterance"]["kind"] == "agent"

        # WebSocket initial handshake
        with client.websocket_connect("/ws") as ws:
            init_msg = ws.receive_json()
            assert init_msg["kind"] == "init"
            assert len(init_msg["utterances"]) == 3


def test_load_act_v_checkpoint() -> None:
    ckpt = Path(__file__).resolve().parents[1] / "checkpoints" / "pcn_beat_m1.pt"
    if not ckpt.exists():
        pytest.skip("Act V checkpoint not present")
    pcn = load_pcn_checkpoint(ckpt)
    assert pcn.latent_dim == 8
    assert pcn.hidden_dim == 16
    assert float(pcn.W_g.norm()) > 0.1
