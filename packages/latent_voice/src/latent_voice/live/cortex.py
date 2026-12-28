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

_LLM_SYSTEM_PROMPT = (
    "You are a vocal agent speaking directly in a 16-dimensional Predictive Coding Network "
    "(PCN) belief space x(t) over a frozen RAVE neural speech codec (no text, no words). "
    "You receive the user's heard belief knots as compact JSON. Reply ONLY with a JSON object "
    '{"duration_s": 1.4, "x_knots": [{"t": 0.0, "x": [16 floats in -1.5..1.5]}, ...]} '
    "containing 5 keyframes. Vary x across knots to produce expressive, voiced prosody."
)


def parse_llm_knots(text: str, hidden_dim: int = 16) -> tuple[float, list[dict[str, Any]]]:
    """Extract `(duration_s, x_knots)` from an LLM response (tolerates markdown fences)."""
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError("LLM response did not contain a JSON object")
    obj = json.loads(m.group(0))
    raw_knots = obj.get("x_knots") or obj.get("knots") or []
    if len(raw_knots) < 2:
        raise ValueError("LLM response contained fewer than 2 knots")
    duration_s = float(np.clip(float(obj.get("duration_s", 1.4)), 0.4, 4.0))
    clean: list[dict[str, Any]] = []
    for i, k in enumerate(raw_knots):
        t = float(k.get("t", i * duration_s / max(len(raw_knots) - 1, 1)))
        vec = list(k.get("x") or k.get("v") or [])
        if len(vec) < hidden_dim:
            vec = vec + [0.0] * (hidden_dim - len(vec))
        vec = [float(np.clip(float(v), -2.5, 2.5)) for v in vec[:hidden_dim]]
        clean.append({"t": t, "x": vec})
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
    ) -> None:
        self.engine = engine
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
            }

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

    def _call_llm_knots(self, utt: dict[str, Any]) -> tuple[float, list[dict[str, Any]]]:
        """Direct HTTP/SSE call to OpenAI-compatible / GHE / Ollama endpoint (zero harness!)."""
        x_knots = (utt.get("x_knots") or [])[:6]
        compact = [
            {"t": round(float(k["t"]), 2), "x": [round(float(v), 2) for v in (k.get("v") or k.get("x") or [])]}
            for k in x_knots
        ]
        user_msg = json.dumps(
            {
                "heard_duration_s": round(float(utt.get("duration_s", 1.0)), 2),
                "heard_rms_db": round(float(utt.get("rms_db", -30.0)), 1),
                "heard_x_knots": compact,
            }
        )
        body = {
            "model": self.llm_model,
            "temperature": 0.7,
            "max_tokens": 220,
            "stream": self.stream,
            "messages": [
                {"role": "system", "content": _LLM_SYSTEM_PROMPT},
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
            with urllib.request.urlopen(req, timeout=15.0) as resp:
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
                raise
        return parse_llm_knots(content, hidden_dim=self.engine.pcn.hidden_dim)

    def _respond_worker(self, mode: str, utt: dict[str, Any]) -> None:
        t0 = time.perf_counter()
        try:
            if mode == "reflex":
                knots = self._reflex_knots(utt, duration_s=1.4)
                self.engine.speak_knots(knots, duration_s=1.4, settle_steps=0, learn_weights=False)
            elif mode == "imitate":
                self.engine.imitate_last(steps=3, use_jacobian=True)
            elif mode == "llm":
                dur_s, knots = self._call_llm_knots(utt)
                self.engine.speak_knots(knots, duration_s=dur_s, settle_steps=0, learn_weights=False)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            with self._lock:
                self._last_latency_ms = latency_ms
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
        finally:
            with self._lock:
                self._busy = False
