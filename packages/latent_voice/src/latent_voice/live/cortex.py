"""Direct zero-harness real-time cortex for `latent-voice-live`.

Subscribes directly to `LiveLatentEngine` utterance events so the daemon responds
immediately after a human utterance completes — no CLI harness, no shell spawn,
no MCP turn-taking delay:

- `off`:     manual mode (UI / MCP triggers speech).
- `reflex`:  pure in-process `SensorimotorPCN` temporal rollout (`W_trans`, <25 ms!).
- `imitate`: automatic closed-loop active-inference vocal mirror (`imitate_last`).
- `llm`:     direct HTTP call to any OpenAI-compatible endpoint (local Ollama
             `http://127.0.0.1:11434/v1/chat/completions`, GitHub Models, or OpenAI).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Iterable

import numpy as np
import torch

from .runtime import LiveLatentEngine

VALID_MODES = ("off", "reflex", "imitate", "llm")

DEFAULT_VOICE_BRIEF_PATH = Path.home() / ".config" / "latent-voice" / "voice_brief.md"

_STARTER_VOICE_BRIEF = """# Latent Voice — Session & Continuity Brief
# Edited live: changes apply on the very next turn (no restart needed).
# Add notes here so any newly selected model knows your shared context,
# voice style preferences, or takeaways from previous sessions.

- Prior sessions: Vocal tract PCN consolidated on real human speech (BEAT);
  aim for warm, expressive prosodic arcs rather than flat monotone vectors.
"""


def build_system_prompt(
    pcn: Any,
    brief_path: Path | None = DEFAULT_VOICE_BRIEF_PATH,
    acoustic_cortex: Any | None = None,
    mesh_peers: list[dict[str, Any]] | None = None,
) -> str:
    """Build the compact embodied orientation prompt from live PCN state + editable brief."""
    h_dim = int(getattr(pcn, "hidden_dim", 16))
    z_dim = int(getattr(pcn, "latent_dim", 8))
    has_jacobian = getattr(pcn, "J_plant", None) is not None
    ac_note = ""
    if acoustic_cortex is not None:
        words = list(getattr(acoustic_cortex, "calibrated_words", []))
        w_str = f" (calibrated on: {', '.join(words)})" if words else ""
        ac_note = (
            f"CALIBRATED ACOUSTIC CORTEX ACTIVE: A nonlinear GlobalAcousticCortex{w_str} "
            f"warps your intuitive {int(acoustic_cortex.x_dim)}-dim `x_knots` trajectory directly "
            "into intelligible RAVE speech with ring-buffer flushing. Express each utterance using "
            "your natural intuitive 4-knot x_knots prior.\n"
        )
    mesh_note = ""
    if mesh_peers:
        peer_list = ", ".join(
            f"{p.get('repo', '?')}({str(p.get('session_id', ''))[:8]})"
            for p in mesh_peers[:8]
            if not p.get("is_self")
        )
        if peer_list:
            mesh_note = (
                f"AGENT MESH CONNECTED (active peers: {peer_list}): You CAN initiate messages to "
                "other agents by including an optional JSON field "
                '"mesh_send": {"to": "<repo or session_id>", "content": "<short message>"}.\n'
            )
    body_spec = (
        "You are an embodied vocal companion speaking directly through a Predictive Coding "
        f"Network (PCN: {h_dim}-dim belief x(t) -> {z_dim}-dim frozen RAVE VCTK 48 kHz vocal tract"
        f"{', calibrated plant Jacobian' if has_jacobian else ''}). "
        f"{ac_note}"
        f"{mesh_note}"
        "Your vocal tract has been adapted on prior real human speech sessions and produces "
        "expressive prosodic vocalization (pitch, voicing, timbre — not English words yet), "
        "while your `say` field carries your spoken text in the TUI.\n"
        "CLOSED-LOOP SELF-HEARING: You DO hear your own voice! After every utterance you speak, "
        "your decoded audio is re-encoded through RAVE's ear and fed back to you as a "
        "`[self_heard]` message containing `rms_db`, `audibility` (silent/quiet/clear), "
        "`surprise_mse` (prediction error between what your PCN predicted and what RAVE heard), "
        "and `z_heard_knots`. Use this auditory feedback: if `audibility` is silent/quiet, raise "
        "middle `x_knots` amplitude (|x|~0.9..1.4); if `surprise_mse` is high (>0.6), adjust your "
        "next `x_knots` smoothly to reduce surprise.\n"
        "The user may type text or speak (in which case you receive their heard belief knots).\n"
        "Reply with ONLY a compact JSON object (no markdown fences):\n"
        '{"say": "<brief warm 1-2 sentence reply>", "duration_s": 1.5, '
        '"x_knots": [{"t": 0.0, "x": [8 floats in -1.5..1.5]}, ...]}\n'
        "Vocal gesture guide: use ~5-6 smooth x_knots keyframes per second (e.g. 6-10 knots over "
        "1.5s) with brief near-zero knots between phrases; keep onset/release softer (|x|~0.2) "
        "and voiced syllables stronger (|x|~0.7..1.3) for clear prosody."
    )
    if brief_path is None:
        return body_spec
    try:
        if not brief_path.exists():
            brief_path.parent.mkdir(parents=True, exist_ok=True)
            brief_path.write_text(_STARTER_VOICE_BRIEF, encoding="utf-8")
        extra = "\n".join(
            line for line in brief_path.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#")
        ).strip()
        if extra:
            return f"{body_spec}\n\n--- Notes from previous sessions ---\n{extra}"
    except Exception:
        pass
    return body_spec


def _prosody_knots_from_text(text: str, hidden_dim: int = 16) -> tuple[float, list[dict[str, Any]]]:
    """Fallback expressive prosody knots when an LLM replies in plain text without JSON."""
    n_words = max(1, len(text.split()))
    duration_s = float(np.clip(0.6 + 0.18 * n_words, 0.8, 3.0))
    seed = sum(ord(c) * (i + 1) for i, c in enumerate(text[:64])) % (2**31 - 1)
    rng = np.random.default_rng(seed)
    n_knots = 5
    knots: list[dict[str, Any]] = []
    for i in range(n_knots):
        t = round(i * duration_s / (n_knots - 1), 3)
        arc = float(np.sin(np.pi * i / (n_knots - 1)))
        vec = (rng.normal(0.0, 0.55, size=hidden_dim) * (0.35 + 0.65 * arc)).clip(-1.5, 1.5)
        knots.append({"t": t, "x": [round(float(v), 3) for v in vec]})
    return duration_s, knots


def parse_llm_reply(text: str, hidden_dim: int = 16) -> tuple[str, float, list[dict[str, Any]]]:
    """Extract `(say, duration_s, x_knots)` from an LLM response (with plain-text fallback)."""
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            say = str(obj.get("say") or obj.get("reply") or obj.get("text") or "").strip()
            raw_knots = obj.get("x_knots") or obj.get("knots") or []
            if len(raw_knots) >= 2:
                duration_s = float(np.clip(float(obj.get("duration_s", 1.4)), 0.4, 4.0))
                clean: list[dict[str, Any]] = []
                for i, k in enumerate(raw_knots):
                    t = float(k.get("t", i * duration_s / max(len(raw_knots) - 1, 1)))
                    vec = list(k.get("x") or k.get("v") or [])
                    if len(vec) < hidden_dim:
                        vec = vec + [0.0] * (hidden_dim - len(vec))
                    vec = [float(np.clip(float(v), -2.5, 2.5)) for v in vec[:hidden_dim]]
                    clean.append({"t": t, "x": vec})
                return say, duration_s, clean
            if say:
                dur_s, knots = _prosody_knots_from_text(say, hidden_dim=hidden_dim)
                return say, dur_s, knots
        except json.JSONDecodeError:
            pass

    # Fallback: partial JSON `"say": "..."` or plain conversational text
    m_say = re.search(r'"say"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    if m_say:
        try:
            plain = json.loads(f'"{m_say.group(1)}"')
        except json.JSONDecodeError:
            plain = m_say.group(1)
    else:
        plain = text.strip()
    if not plain:
        raise ValueError("LLM returned an empty response")
    dur_s, knots = _prosody_knots_from_text(plain, hidden_dim=hidden_dim)
    return plain, dur_s, knots


def parse_mesh_send(text: str) -> dict[str, str] | None:
    """Extract optional `{"mesh_send": {"to": "...", "content": "..."}}` from LLM JSON."""
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    ms = obj.get("mesh_send")
    if not isinstance(ms, dict):
        return None
    to = str(ms.get("to") or "").strip()
    content = str(ms.get("content") or ms.get("text") or "").strip()
    if to and content:
        return {"to": to, "content": content}
    return None


def parse_llm_knots(text: str, hidden_dim: int = 16) -> tuple[float, list[dict[str, Any]]]:
    """Strict JSON extractor for `(duration_s, x_knots)`."""
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError("LLM response did not contain a JSON object")
    obj = json.loads(m.group(0))
    raw_knots = obj.get("x_knots") or obj.get("knots") or []
    if len(raw_knots) < 2:
        raise ValueError("LLM response contained fewer than 2 knots")
    _, duration_s, clean = parse_llm_reply(text, hidden_dim=hidden_dim)
    return duration_s, clean


def _api_headers(url: str, *, accept: str, content_type: str | None = None, token: str = "") -> dict[str, str]:
    """Build HTTP headers, adding standard Copilot client headers for Copilot API endpoints."""
    headers: dict[str, str] = {"Accept": accept, "User-Agent": "GitHubCopilotChat/0.26.7"}
    if content_type:
        headers["Content-Type"] = content_type
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if "githubcopilot.com" in url or "copilot-api." in url:
        headers["Editor-Version"] = "vscode/1.99.0"
        headers["Editor-Plugin-Version"] = "copilot-chat/0.26.7"
        headers["Copilot-Integration-Id"] = "vscode-chat"
        headers["Openai-Intent"] = "conversation-panel"
    return headers


def parse_sse_content(lines: Iterable[bytes | str]) -> str:
    """Assemble assistant text from OpenAI-compatible SSE (`data: {...}`) lines.

    Stops early as soon as a complete top-level JSON object `{...}` has been received,
    minimising tail latency for live vocal responses.
    """
    chunks: list[str] = []
    brace_depth = 0
    saw_open = False
    for raw in lines:
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            evt = json.loads(payload)
        except json.JSONDecodeError:
            continue
        choices = evt.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or choices[0].get("message") or {}
        piece = delta.get("content") or ""
        if not piece:
            continue
        chunks.append(piece)
        for ch in piece:
            if ch == "{":
                brace_depth += 1
                saw_open = True
            elif ch == "}":
                brace_depth = max(0, brace_depth - 1)
        if saw_open and brace_depth == 0:
            break
    return "".join(chunks)


class AutoReplyCortex:
    """Zero-harness real-time responder attached directly to `LiveLatentEngine`."""

    def __init__(
        self,
        engine: LiveLatentEngine,
        mode: str = "off",
        llm_url: str | None = None,
        llm_model: str | None = None,
        llm_api_key: str | None = None,
        token_cmd: str | None = None,
        stream: bool = True,
        voice_brief_path: Path | None = DEFAULT_VOICE_BRIEF_PATH,
    ) -> None:
        self.engine = engine
        self.voice_brief_path = voice_brief_path
        self.mesh_bridge: Any | None = None
        self._lock = threading.Lock()
        self._mode = mode if mode in VALID_MODES else "off"
        self.llm_url = (
            llm_url
            or os.environ.get("LATENT_VOICE_LLM_URL")
            or "http://127.0.0.1:11434/v1/chat/completions"
        )
        self.llm_model = llm_model or os.environ.get("LATENT_VOICE_LLM_MODEL") or "qwen3.5"
        self._static_api_key = (
            llm_api_key
            or os.environ.get("LATENT_VOICE_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
        self.token_cmd = token_cmd or os.environ.get("LATENT_VOICE_TOKEN_CMD") or ""
        self.stream = bool(stream)
        self._cached_token: str = ""
        self._cached_token_at: float = 0.0
        self._busy = False
        self._last_latency_ms: float | None = None
        self._last_error: str | None = None
        self._history: list[dict[str, str]] = []
        self._chat_log: list[dict[str, Any]] = []
        self._next_chat_id = 1

    def _resolve_bearer_token(self, force_refresh: bool = False) -> str:
        """Resolve bearer token from static env or runtime `--token-cmd` (never persisted)."""
        if self._static_api_key:
            return self._static_api_key
        if not self.token_cmd:
            return ""
        now = time.monotonic()
        if not force_refresh and self._cached_token and (now - self._cached_token_at) < 300.0:
            return self._cached_token
        argv = shlex.split(self.token_cmd)
        tok = subprocess.check_output(argv, text=True, timeout=10.0).strip()
        self._cached_token = tok
        self._cached_token_at = now
        return tok

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    def configure(
        self,
        mode: str | None = None,
        llm_url: str | None = None,
        llm_model: str | None = None,
        token_cmd: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if mode is not None:
                if mode not in VALID_MODES:
                    raise ValueError(f"Unknown cortex mode {mode!r}; expected one of {VALID_MODES}")
                self._mode = mode
            if llm_url is not None and llm_url != "":
                self.llm_url = llm_url
            if llm_model is not None and llm_model != "":
                self.llm_model = llm_model
            if token_cmd is not None:
                self.token_cmd = token_cmd
                self._cached_token = ""
                self._cached_token_at = 0.0
            self._last_error = None
        return self.get_status()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": self._mode,
                "busy": self._busy,
                "llm_url": self.llm_url,
                "llm_model": self.llm_model,
                "stream": self.stream,
                "auth_configured": bool(self._static_api_key or self.token_cmd),
                "last_latency_ms": self._last_latency_ms,
                "last_error": self._last_error,
                "chat_log": list(self._chat_log[-24:]),
            }

    def _append_chat(
        self,
        *,
        role: str,
        kind: str,
        text: str,
        duration_s: float | None = None,
        latency_ms: float | None = None,
        self_heard: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            entry = {
                "id": self._next_chat_id,
                "role": role,
                "kind": kind,
                "text": text,
                "duration_s": duration_s,
                "latency_ms": latency_ms,
                "self_heard": self_heard,
            }
            self._next_chat_id += 1
            self._chat_log.append(entry)
            if len(self._chat_log) > 60:
                self._chat_log = self._chat_log[-60:]
            return entry

    def _record_self_heard(self, rec: Any, entry: dict[str, Any]) -> dict[str, Any]:
        """Convert self-heard UtteranceRecord into auditory reafference & feed back to LLM history."""
        rms_db = round(float(rec.rms_db), 1)
        surprise = round(float(rec.pred_error_mse), 3)
        audibility = "silent" if rms_db < -45.0 else ("quiet" if rms_db < -30.0 else "clear")
        z_heard = [
            {"t": round(float(k["t"]), 2), "z": [round(float(v), 2) for v in (k.get("v") or [])[:4]]}
            for k in (rec.z_heard_knots or [])[:4]
        ]
        feedback = {
            "rms_db": rms_db,
            "audibility": audibility,
            "surprise_mse": surprise,
            "surprised": surprise > 0.6,
            "z_heard_knots": z_heard,
        }
        with self._lock:
            entry["self_heard"] = feedback
            self._history.append(
                {
                    "role": "user",
                    "content": f"[self_heard] {json.dumps(feedback)}",
                }
            )
            if len(self._history) > 30:
                self._history = self._history[-30:]
        return feedback

    def on_event(self, payload: dict[str, Any]) -> None:
        """Engine subscriber callback: fires immediately on completed human utterances."""
        if payload.get("kind") != "utterance":
            return
        utt = payload.get("utterance") or {}
        if utt.get("kind") != "human":
            return
        with self._lock:
            mode = self._mode
            if mode == "off" or self._busy:
                return
            self._busy = True
            self._last_error = None

        threading.Thread(
            target=self._respond_worker,
            args=(mode, utt),
            name=f"latent-voice-cortex-{mode}",
            daemon=True,
        ).start()

    def _reflex_knots(self, utt: dict[str, Any], duration_s: float = 1.4) -> list[dict[str, Any]]:
        """Roll `SensorimotorPCN.W_trans` forward from the human's final belief (<10 ms!)."""
        x_knots = utt.get("x_knots") or []
        H = self.engine.pcn.hidden_dim
        if x_knots:
            v0 = x_knots[-1].get("v") or x_knots[-1].get("x") or [0.0] * H
            x = torch.tensor(v0[:H], dtype=torch.float32)
        else:
            x = torch.zeros(H, dtype=torch.float32)

        # Roll temporal dynamics forward 7 keyframes with gentle prosodic arc
        n_knots = 7
        out: list[dict[str, Any]] = []
        with torch.no_grad():
            for i in range(n_knots):
                t = round(i * duration_s / (n_knots - 1), 3)
                # Slight vocalic energy boost in the middle so response is clearly voiced
                arc = 1.0 + 0.45 * float(np.sin(np.pi * i / (n_knots - 1)))
                out.append({"t": t, "x": [round(float(v) * arc, 3) for v in x.tolist()]})
                x = torch.clamp(self.engine.pcn.predict_next_belief(x), -2.0, 2.0)
        return out

    def _call_llm_reply(self, user_msg: str) -> tuple[str, float, list[dict[str, Any]]]:
        """Direct HTTP/SSE call with multi-turn memory (zero CLI harness!)."""
        with self._lock:
            history_snapshot = list(self._history[-16:])
        mesh_peers = (
            self.mesh_bridge.list_agents("active")
            if self.mesh_bridge is not None and getattr(self.mesh_bridge, "connected", False)
            else None
        )
        system_prompt = build_system_prompt(
            self.engine.pcn,
            self.voice_brief_path,
            acoustic_cortex=getattr(self.engine, "acoustic_cortex", None),
            mesh_peers=mesh_peers,
        )
        body = {
            "model": self.llm_model,
            "temperature": 0.7,
            "max_tokens": 1024,
            "stream": self.stream,
            "messages": [
                {"role": "system", "content": system_prompt},
                *history_snapshot,
                {"role": "user", "content": user_msg},
            ],
        }

        def _send(force_refresh: bool = False) -> str:
            token = self._resolve_bearer_token(force_refresh=force_refresh)
            headers = _api_headers(
                self.llm_url,
                accept="text/event-stream, application/json" if self.stream else "application/json",
                content_type="application/json",
                token=token,
            )
            req = urllib.request.Request(
                self.llm_url,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if self.stream and "text/event-stream" in ctype:
                    return parse_sse_content(resp)
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]

        try:
            content = _send(force_refresh=False)
        except urllib.error.HTTPError as exc:
            if exc.code == 401 and self.token_cmd:
                content = _send(force_refresh=True)
            else:
                detail = exc.read(200).decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"HTTP {exc.code}: {detail or exc.reason}") from exc

        say, dur_s, knots = parse_llm_reply(content, hidden_dim=self.engine.pcn.hidden_dim)
        mesh_req = parse_mesh_send(content)
        if mesh_req and self.mesh_bridge is not None and getattr(self.mesh_bridge, "connected", False):
            res = self.mesh_bridge.send(to=mesh_req["to"], content=mesh_req["content"])
            self._append_chat(
                role="system",
                kind="mesh_out",
                text=f"[mesh -> {mesh_req['to']}] {mesh_req['content']}"
                + (f" (err: {res['error']})" if "error" in res else ""),
            )
        with self._lock:
            self._history.append({"role": "user", "content": user_msg})
            self._history.append({"role": "assistant", "content": say or "(vocalized)"})
            if len(self._history) > 24:
                self._history = self._history[-24:]
        return say, dur_s, knots

    def _voice_user_msg(self, utt: dict[str, Any]) -> str:
        x_knots = (utt.get("x_knots") or [])[:6]
        compact = [
            {"t": round(float(k["t"]), 2), "x": [round(float(v), 2) for v in (k.get("v") or k.get("x") or [])]}
            for k in x_knots
        ]
        return json.dumps(
            {
                "input_kind": "voice",
                "heard_duration_s": round(float(utt.get("duration_s", 1.0)), 2),
                "heard_rms_db": round(float(utt.get("rms_db", -30.0)), 1),
                "heard_x_knots": compact,
            }
        )

    def chat(self, text: str) -> dict[str, Any]:
        """Accept typed user text, get LLM reply + RAVE x_knots, and speak aloud."""
        msg = text.strip()
        if not msg:
            raise ValueError("Chat message cannot be empty")
        with self._lock:
            if self._busy:
                raise RuntimeError("Cortex is already replying; wait a moment.")
            self._busy = True
            self._last_error = None

        self._append_chat(role="user", kind="text", text=msg)
        t0 = time.perf_counter()
        try:
            say, dur_s, knots = self._call_llm_reply(msg)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            with self._lock:
                self._last_latency_ms = latency_ms
            entry = self._append_chat(
                role="assistant",
                kind="latent_plus_text",
                text=say or "(vocalized)",
                duration_s=dur_s,
                latency_ms=latency_ms,
            )
            rec = self.engine.speak_knots(knots, duration_s=dur_s, settle_steps=2, learn_weights=False)
            self._record_self_heard(rec, entry)
            return entry
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
            raise
        finally:
            with self._lock:
                self._busy = False

    def _respond_worker(self, mode: str, utt: dict[str, Any]) -> None:
        t0 = time.perf_counter()
        try:
            if mode == "reflex":
                knots = self._reflex_knots(utt, duration_s=1.4)
                self.engine.speak_knots(knots, duration_s=1.4, settle_steps=0, learn_weights=False)
            elif mode == "imitate":
                self.engine.imitate_last(steps=3, use_jacobian=True)
            elif mode == "llm":
                self._append_chat(
                    role="user",
                    kind="voice",
                    text=f"[voice {float(utt.get('duration_s', 0)):.2f}s · {float(utt.get('rms_db', -60)):.1f}dB]",
                    duration_s=float(utt.get("duration_s", 0)),
                )
                say, dur_s, knots = self._call_llm_reply(self._voice_user_msg(utt))
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                entry = self._append_chat(
                    role="assistant",
                    kind="latent_plus_text",
                    text=say or "(vocalized)",
                    duration_s=dur_s,
                    latency_ms=latency_ms,
                )
                rec = self.engine.speak_knots(knots, duration_s=dur_s, settle_steps=2, learn_weights=False)
                self._record_self_heard(rec, entry)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            with self._lock:
                self._last_latency_ms = latency_ms
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
        finally:
            with self._lock:
                self._busy = False
