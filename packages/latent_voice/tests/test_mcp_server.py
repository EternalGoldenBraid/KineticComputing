"""Tests for the thin MCP bridge (`latent_voice.live.mcp_server`)."""

from __future__ import annotations

import socket
import threading
import time

import numpy as np
import pytest
import uvicorn

from latent_voice.live.audio import AudioConfig, DuplexAudioStream
from latent_voice.live.mcp_server import DaemonClient, create_mcp_server
from latent_voice.live.runtime import LiveLatentEngine
from latent_voice.live.server import create_app
from latent_voice.pcn import SensorimotorPCN


class _StubCodec:
    """Fast deterministic codec stub for headless MCP integration testing."""

    sr = 48000
    hop = 2048
    latent_dim = 8
    roundtrip_lag = 2

    def decode(self, z: np.ndarray) -> np.ndarray:
        n = int(z.shape[0]) * self.hop
        t = np.linspace(0.0, 2 * np.pi * 4, n, dtype=np.float32)
        return (0.1 * np.sin(t)).astype(np.float32)

    def encode(self, wav: np.ndarray) -> np.ndarray:
        frames = max(1, len(wav) // self.hop)
        return np.zeros((frames, self.latent_dim), dtype=np.float32)

    def plant(self, z_out):
        return 0.8 * z_out


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_mcp_server_and_daemon_client_end_to_end() -> None:
    """DaemonClient & create_mcp_server round-trip get_state, speak, list_utterances, listen."""
    port = _free_port()
    pcn = SensorimotorPCN(latent_dim=8, hidden_dim=16, seed=0)
    audio = DuplexAudioStream(AudioConfig(sr=48000, hop=2048, dummy=True))
    engine = LiveLatentEngine(codec=_StubCodec(), pcn=pcn, audio=audio, perceive_steps=4)
    app = create_app(engine, manage_lifecycle=False)

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    client = DaemonClient(base_url=base_url, timeout_s=5.0)
    try:
        # Wait for uvicorn startup
        for _ in range(50):
            try:
                state = client.get_state()
                break
            except RuntimeError:
                time.sleep(0.05)
        else:
            pytest.fail("uvicorn test daemon did not start in time")

        assert state["mode"] in ("IDLE", "LISTENING", "SPEAKING")
        assert state["utterance_count"] == 0

        # Speak 2 belief knots
        knots = [
            {"t": 0.0, "x": [0.2] * 16},
            {"t": 0.4, "x": [-0.2] * 16},
        ]
        spoke = client.speak(x_knots=knots, duration_s=0.4, settle_steps=1, learn_weights=False)
        assert "utterance" in spoke
        assert spoke["utterance"]["kind"] == "agent"
        assert len(spoke["utterance"]["z_heard_knots"]) > 0

        # List utterances should now contain 1
        listed = client.list_utterances(limit=5)
        assert len(listed["utterances"]) == 1

        # Listen with short timeout returns cleanly with timeout=True when nobody speaks
        heard = client.listen(timeout_s=0.15)
        assert heard["timeout"] is True
        assert heard["utterance"] is None

        # Verify MCP server registers all 5 tools cleanly
        mcp = create_mcp_server(base_url=base_url)
        tool_names = set(mcp._tool_manager._tools.keys())
        assert {"get_state", "list_utterances", "listen", "speak", "imitate_last"}.issubset(tool_names)
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)
