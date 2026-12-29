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


def test_auto_reply_cortex_reflex_and_llm_parser() -> None:
    """Reflex cortex responds automatically on human utterance; LLM parser handles fenced JSON."""
    from latent_voice.live.cortex import AutoReplyCortex, parse_llm_knots

    dur, knots = parse_llm_knots(
        '```json\n{"duration_s": 1.2, "x_knots": [{"t": 0.0, "x": [0.5, -0.5]}, {"t": 1.2, "x": [0.0, 0.2]}]}\n```',
        hidden_dim=16,
    )
    assert abs(dur - 1.2) < 1e-6
    assert len(knots) == 2 and len(knots[0]["x"]) == 16

    pcn = SensorimotorPCN(latent_dim=8, hidden_dim=16, seed=1)
    audio = DuplexAudioStream(AudioConfig(sr=48000, hop=2048, dummy=True))
    engine = LiveLatentEngine(codec=_StubCodec(), pcn=pcn, audio=audio, perceive_steps=2)
    cortex = AutoReplyCortex(engine, mode="reflex")
    engine.subscribe(cortex.on_event)

    # Simulate a human PTT utterance -> reflex cortex should auto-speak an agent turn!
    engine.set_ptt(True)
    for _ in range(4):
        engine.process_mic_block(np.full(2048, 0.1, dtype=np.float32))
    engine.set_ptt(False)

    for _ in range(60):
        utts = engine.recent_utterances(limit=5)
        if any(u["kind"] == "agent" for u in utts):
            break
        time.sleep(0.05)

    utts = engine.recent_utterances(limit=5)
    assert any(u["kind"] == "human" for u in utts)
    assert any(u["kind"] == "agent" for u in utts)
    assert cortex.get_status()["last_latency_ms"] is not None


def test_cortex_sse_streaming_and_token_cmd_secret_hygiene() -> None:
    """SSE parser early-stops on complete JSON; token_cmd resolves without leaking in status."""
    from latent_voice.live.cortex import AutoReplyCortex, parse_llm_knots, parse_sse_content

    sse_lines = [
        b'data: {"choices":[{"delta":{"content":"{\\"duration_s\\": 1.0, "}}]}\n',
        b'data: {"choices":[{"delta":{"content":"\\"x_knots\\": [{\\"t\\":0,\\"x\\":[0.1]},{\\"t\\":1,\\"x\\":[-0.1]}]}"}}]}\n',
        b'data: {"choices":[{"delta":{"content":" trailing commentary ignored"}}]}\n',
        b"data: [DONE]\n",
    ]
    assembled = parse_sse_content(sse_lines)
    assert "trailing commentary" not in assembled
    dur, knots = parse_llm_knots(assembled, hidden_dim=16)
    assert abs(dur - 1.0) < 1e-6 and len(knots) == 2

    pcn = SensorimotorPCN(latent_dim=8, hidden_dim=16, seed=2)
    audio = DuplexAudioStream(AudioConfig(sr=48000, hop=2048, dummy=True))
    engine = LiveLatentEngine(codec=_StubCodec(), pcn=pcn, audio=audio, perceive_steps=2)
    cortex = AutoReplyCortex(engine, mode="llm", token_cmd="python3 -c \"print('super-secret-tok')\"")
    assert cortex._resolve_bearer_token() == "super-secret-tok"
    status = cortex.get_status()
    assert status["auth_configured"] is True
    assert "super-secret-tok" not in str(status)


def test_tui_mounts_cleanly_headless() -> None:
    """LatentVoiceTUI composes and mounts cleanly in Textual's headless pilot."""
    import asyncio
    from latent_voice.live.tui import LatentVoiceTUI

    async def _run() -> None:
        app = LatentVoiceTUI(daemon_url="http://127.0.0.1:1", config_path=None)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            assert app.query_one("#statusBar") is not None
            assert app.query_one("#turnLog") is not None
            assert app.query_one("#chatInput") is not None

    asyncio.run(_run())


def test_cortex_chat_endpoint_speaks_and_records_history() -> None:
    """POST /api/chat calls the LLM, vocalizes x_knots, and appends to chat_log."""
    import json
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from starlette.testclient import TestClient

    from latent_voice.live.audio import AudioConfig, DuplexAudioStream
    from latent_voice.live.cortex import AutoReplyCortex
    from latent_voice.live.runtime import LiveLatentEngine
    from latent_voice.live.server import create_app
    from latent_voice.pcn import SensorimotorPCN

    class _MockLLM(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            reply_json = json.dumps({
                "say": "Hey there, I can hear you.",
                "duration_s": 0.6,
                "x_knots": [{"t": 0.0, "x": [0.2] * 16}, {"t": 0.6, "x": [-0.2] * 16}],
            })
            body = json.dumps({"choices": [{"message": {"content": reply_json}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _MockLLM)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        audio = DuplexAudioStream(AudioConfig(sr=48000, hop=2048, dummy=True))
        engine = LiveLatentEngine(
            codec=_StubCodec(),
            pcn=SensorimotorPCN(latent_dim=8, hidden_dim=16),
            audio=audio,
            perceive_steps=2,
        )
        cortex = AutoReplyCortex(
            engine=engine,
            mode="llm",
            llm_url=f"http://127.0.0.1:{port}/chat/completions",
            llm_model="mock-model",
            stream=False,
            voice_brief_path=None,
        )
        app = create_app(engine, cortex=cortex, manage_lifecycle=False)
        with TestClient(app) as client:
            r = client.post("/api/chat", json={"text": "Hello!"})
            assert r.status_code == 200
            data = r.json()
            assert data["reply"]["text"] == "Hey there, I can hear you."
            assert "self_heard" in data["reply"] and "surprise_mse" in data["reply"]["self_heard"]
            assert any("[self_heard]" in m["content"] for m in cortex._history)
            assert len(data["cortex"]["chat_log"]) == 2
            assert len(engine.recent_utterances(limit=5)) == 1
    finally:
        srv.shutdown()


def test_mesh_bridge_register_send_and_poll(tmp_path) -> None:
    """MeshBridge registers in SQLite, lists peers, sends messages, and polls inbox."""
    import sqlite3
    from latent_voice.live.mesh import MeshBridge

    db = tmp_path / "agent-mesh.db"
    with sqlite3.connect(str(db)) as conn:
        conn.executescript(
            """
            CREATE TABLE agent_sessions (
                session_id TEXT PRIMARY KEY,
                cwd TEXT NOT NULL,
                repo TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                last_heartbeat TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'agent'
            );
            CREATE TABLE agent_messages (
                message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                sender_session_id TEXT NOT NULL,
                recipient_session_id TEXT NOT NULL,
                content TEXT NOT NULL,
                original_message_id INTEGER,
                priority TEXT NOT NULL DEFAULT 'normal',
                created_at TEXT NOT NULL,
                read INTEGER NOT NULL DEFAULT 0,
                read_at TEXT
            );
            """
        )

    received: list[dict] = []
    a = MeshBridge(name="latent-voice", db_path=db, poll_interval_s=60.0)
    b = MeshBridge(name="peer-agent", db_path=db, poll_interval_s=60.0, on_message=received.append)
    assert a.start() and b.start()
    try:
        peers = a.list_agents("active")
        assert len(peers) == 2
        res = a.send(to="peer-agent", content="ping from voice")
        assert "message_id" in res and res["recipient_repo"] == "peer-agent"
        got = b.poll_inbox()
        assert len(got) == 1 and got[0]["content"] == "ping from voice"
        assert len(received) == 1
    finally:
        a.stop()
        b.stop()


def test_build_system_prompt_loads_editable_brief(tmp_path) -> None:
    """build_system_prompt injects live PCN spec + strips comment lines from brief file."""
    from latent_voice.live.cortex import build_system_prompt
    from latent_voice.pcn import SensorimotorPCN

    brief = tmp_path / "voice_brief.md"
    brief.write_text("# comment\n- Remember Nicklas prefers gentle rising pitch.\n", encoding="utf-8")
    prompt = build_system_prompt(SensorimotorPCN(latent_dim=8, hidden_dim=16), brief_path=brief)
    assert "16-dim belief x(t)" in prompt
    assert "8-dim frozen RAVE" in prompt
    assert "gentle rising pitch" in prompt
    assert "# comment" not in prompt


def test_global_acoustic_cortex_save_load_and_engine_wiring(tmp_path) -> None:
    """GlobalAcousticCortex round-trips on disk and wires cleanly into LiveLatentEngine."""
    from latent_voice.acoustic_cortex import GlobalAcousticCortex
    from latent_voice.live.audio import AudioConfig, DuplexAudioStream
    from latent_voice.live.cortex import build_system_prompt
    from latent_voice.live.runtime import LiveLatentEngine
    from latent_voice.pcn import SensorimotorPCN

    ac = GlobalAcousticCortex(x_dim=8, z_dim=8, hid=32)
    ac.calibrated_words = ["hello", "yes"]
    ckpt = tmp_path / "ac.pt"
    ac.save(ckpt)
    loaded = GlobalAcousticCortex.load(ckpt)
    assert loaded.calibrated_words == ["hello", "yes"]

    x = np.random.default_rng(0).standard_normal((24, 8)).astype(np.float32)
    np.testing.assert_allclose(ac.predict_z(x), loaded.predict_z(x), atol=1e-5)

    audio = DuplexAudioStream(AudioConfig(sr=48000, hop=2048, dummy=True))
    engine = LiveLatentEngine(
        codec=_StubCodec(),
        pcn=SensorimotorPCN(latent_dim=8, hidden_dim=16),
        audio=audio,
        acoustic_cortex=loaded,
        acoustic_cortex_path=ckpt,
    )
    state = engine.get_state()
    assert state["acoustic_cortex"]["loaded"] is True
    assert state["acoustic_cortex"]["words"] == ["hello", "yes"]

    rec = engine.speak_knots(
        [{"t": 0.0, "x": [0.1] * 8}, {"t": 0.5, "x": [0.8] * 8}, {"t": 1.0, "x": [0.1] * 8}],
        duration_s=1.0,
    )
    assert rec.rms_db > -120.0
    prompt = build_system_prompt(engine.pcn, brief_path=None, acoustic_cortex=loaded)
    assert "CALIBRATED ACOUSTIC CORTEX ACTIVE" in prompt
    assert "hello, yes" in prompt

    from latent_voice.live.cortex import parse_mesh_send

    mesh_prompt = build_system_prompt(
        engine.pcn,
        brief_path=None,
        mesh_peers=[{"repo": "KineticComputing", "session_id": "fba4198b-0000", "is_self": False}],
    )
    assert "AGENT MESH CONNECTED" in mesh_prompt
    assert "KineticComputing(fba4198b)" in mesh_prompt
    assert parse_mesh_send('{"say":"hi","mesh_send":{"to":"KineticComputing","content":"help"}}') == {
        "to": "KineticComputing",
        "content": "help",
    }
    assert parse_mesh_send('{"say":"hi"}') is None

    from latent_voice.acoustic_cortex import PathletAcousticCortex, load_acoustic_cortex, model_checkpoint_path
    from latent_voice.calibrate import load_corpus

    pac = PathletAcousticCortex(x_dim=8, z_dim=8, hid=32)
    pac.calibrated_words = ["hello", "wait"]
    pac.model_name = "claude-haiku-5.5"
    pac.has_trained_ear = True
    pckpt = tmp_path / "pac.pt"
    pac.save(pckpt)
    loaded_p = load_acoustic_cortex(pckpt)
    assert isinstance(loaded_p, PathletAcousticCortex)
    assert loaded_p.calibrated_words == ["hello", "wait"]
    assert loaded_p.has_trained_ear is True
    assert loaded_p.model_name == "claude-haiku-5.5"
    np.testing.assert_allclose(pac.predict_z(x), loaded_p.predict_z(x), atol=1e-5)
    assert loaded_p.predict_x(pac.predict_z(x)).shape == x.shape
    assert model_checkpoint_path("claude-haiku-5.5").name == "acoustic_cortex_claude-haiku-5.5.pt"
    assert len(load_corpus(None)) >= 50

    eng_ear = LiveLatentEngine(
        codec=_StubCodec(),
        pcn=SensorimotorPCN(latent_dim=8, hidden_dim=16),
        audio=audio,
        acoustic_cortex=loaded_p,
        acoustic_cortex_path=pckpt,
    )
    assert eng_ear.get_state()["acoustic_cortex"]["has_trained_ear"] is True
    rec_ear = eng_ear.speak_knots(
        [{"t": 0.0, "x": [0.1] * 8}, {"t": 0.5, "x": [0.8] * 8}, {"t": 1.0, "x": [0.1] * 8}],
        duration_s=1.0,
    )
    assert rec_ear.pred_error_mse >= 0.0


def test_tui_restores_saved_config_without_wipe(tmp_path) -> None:
    """Saved host/URLs persist cleanly and /login modal preserves them on mount."""
    import asyncio
    import json
    from textual.widgets import Input
    from latent_voice.live.tui import LatentVoiceTUI

    cfg = tmp_path / "tui.json"
    cfg.write_text(
        json.dumps({
            "provider": "ghe",
            "host": "example.ghe.com",
            "chat_url": "https://copilot-api.example.ghe.com/chat/completions",
            "models_url": "https://copilot-api.example.ghe.com/models",
            "token_cmd": "gh auth token -h example.ghe.com",
            "mode": "llm",
            "llm_model": "gemini-4-neon",
        }),
        encoding="utf-8",
    )

    async def _run() -> None:
        app = LatentVoiceTUI(daemon_url="http://127.0.0.1:1", config_path=cfg)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.2)
            assert app.cfg["host"] == "example.ghe.com"
            assert app.cfg["chat_url"] == "https://copilot-api.example.ghe.com/chat/completions"
            app.action_open_login()
            await pilot.pause(0.2)
            assert app.screen.query_one("#modalHost", Input).value == "example.ghe.com"
            assert app.screen.query_one("#modalChatUrl", Input).value == "https://copilot-api.example.ghe.com/chat/completions"

    asyncio.run(_run())






