"""Interactive Textual TUI (`latent-voice-tui`) for auth, model browsing, and live audio control.

Connects to a running `latent-voice-live` daemon (default `http://127.0.0.1:8765`),
lets you authenticate via `gh auth login` (for GitHub.com or GHE), browse available
models from GitHub Models / GHE / Ollama / any OpenAI-compatible `/models` endpoint,
and switch Auto-Reply (`off` / `reflex` / `imitate` / `llm`) or VAD live.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import urllib.error
import urllib.request
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Footer, Header, Input, Label, ListItem, ListView, RichLog, Select, Static

from .mcp_server import DEFAULT_DAEMON_URL, DaemonClient

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "github": {
        "label": "GitHub Models (github.com)",
        "chat_url": "https://models.github.ai/inference/chat/completions",
        "models_url": "https://models.github.ai/catalog/models",
        "host": "github.com",
        "token_cmd": "gh auth token -h github.com",
    },
    "ghe": {
        "label": "GitHub Enterprise (GHE)",
        "chat_url": "https://models.github.ai/inference/chat/completions",
        "models_url": "https://models.github.ai/catalog/models",
        "host": "",
        "token_cmd": "",
    },
    "ollama": {
        "label": "Local Ollama (:11434)",
        "chat_url": "http://127.0.0.1:11434/v1/chat/completions",
        "models_url": "http://127.0.0.1:11434/api/tags",
        "host": "",
        "token_cmd": "",
    },
    "custom": {
        "label": "Custom OpenAI-compatible API",
        "chat_url": "http://127.0.0.1:8080/v1/chat/completions",
        "models_url": "http://127.0.0.1:8080/v1/models",
        "host": "",
        "token_cmd": "",
    },
}


def resolve_token(token_cmd: str) -> str:
    """Run `token_cmd` safely (no shell) to obtain a short-lived bearer token."""
    cmd = token_cmd.strip()
    if not cmd:
        return os.environ.get("LATENT_VOICE_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    return subprocess.check_output(shlex.split(cmd), text=True, timeout=10.0).strip()


def fetch_models(models_url: str, token_cmd: str = "") -> list[str]:
    """Fetch model IDs from OpenAI `/models`, GitHub `/catalog/models`, or Ollama `/api/tags`."""
    headers = {"Accept": "application/json"}
    tok = resolve_token(token_cmd)
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(models_url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    # 1. Ollama `/api/tags`: {"models": [{"name": "qwen3.5:latest"}, ...]}
    if isinstance(data, dict) and "models" in data and isinstance(data["models"], list):
        return sorted({str(m.get("name") or m.get("id")) for m in data["models"] if m.get("name") or m.get("id")})
    # 2. OpenAI `/v1/models`: {"data": [{"id": "..."}, ...]}
    if isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
        return sorted({str(m.get("id")) for m in data["data"] if m.get("id")})
    # 3. GitHub Models `/catalog/models`: [{"id": "openai/gpt-4o-mini", ...}, ...]
    if isinstance(data, list):
        return sorted({str(m.get("id") or m.get("name")) for m in data if isinstance(m, dict) and (m.get("id") or m.get("name"))})
    return []


class LatentVoiceTUI(App[None]):
    """Terminal UI for auth, model browsing, and live sensorimotor voice control."""

    CSS = """
    Screen { background: #0c0f14; color: #e6ecf5; }
    #topRow { height: 17; margin: 1 1 0 1; }
    .panel {
        border: round #2b364a;
        background: #141923;
        padding: 1;
        margin: 0 1 0 0;
    }
    #authPanel { width: 1fr; }
    #modelPanel { width: 1fr; margin-right: 0; }
    #bottomPanel { height: 1fr; margin: 1; border: round #2b364a; background: #141923; padding: 1; }
    .row { height: auto; margin-bottom: 1; align-vertical: middle; }
    Input { width: 1fr; }
    Button { margin-right: 1; }
    #statusBar { color: #38bdf8; margin-bottom: 1; }
    #modelList { height: 10; border: solid #232b3a; background: #0a0d12; }
    #turnLog { height: 1fr; border: solid #232b3a; background: #0a0d12; }
    """

    BINDINGS = [
        Binding("r", "refresh_models", "Refresh Models"),
        Binding("l", "gh_login", "gh Login"),
        Binding("v", "toggle_vad", "Toggle VAD"),
        Binding("i", "imitate_last", "Imitate Last"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, daemon_url: str = DEFAULT_DAEMON_URL) -> None:
        super().__init__()
        self.daemon_url = daemon_url
        self.client = DaemonClient(base_url=daemon_url, timeout_s=5.0)
        self._vad_enabled = False
        self._last_utt_id = 0
        self._models: list[str] = []

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="topRow"):
            with Vertical(id="authPanel", classes="panel"):
                yield Label("1. Provider & Auth (zero CLI harness)")
                yield Select(
                    [(v["label"], k) for k, v in PROVIDER_PRESETS.items()],
                    value="github",
                    id="providerSel",
                )
                yield Input(value="github.com", placeholder="GHE / GitHub host (for gh auth login)", id="hostInput")
                yield Input(
                    value=PROVIDER_PRESETS["github"]["chat_url"],
                    placeholder="Chat completions URL",
                    id="chatUrlInput",
                )
                yield Input(
                    value=PROVIDER_PRESETS["github"]["models_url"],
                    placeholder="Models list URL",
                    id="modelsUrlInput",
                )
                yield Input(
                    value=PROVIDER_PRESETS["github"]["token_cmd"],
                    placeholder="Token cmd (e.g. gh auth token -h <host>)",
                    id="tokenCmdInput",
                )
                with Horizontal(classes="row"):
                    yield Button("gh Login (L)", id="loginBtn", variant="primary")
                    yield Button("Refresh Models (R)", id="refreshBtn", variant="success")

            with Vertical(id="modelPanel", classes="panel"):
                yield Label("2. Browse Models & Auto-Reply Mode")
                with Horizontal(classes="row"):
                    yield Select(
                        [
                            ("OFF (manual)", "off"),
                            ("Reflex PCN (<25ms)", "reflex"),
                            ("Imitate Mirror", "imitate"),
                            ("Direct LLM API", "llm"),
                        ],
                        value="reflex",
                        id="modeSel",
                    )
                    yield Button("Apply", id="applyBtn", variant="warning")
                yield ListView(id="modelList")

        with Vertical(id="bottomPanel"):
            yield Static("Connecting to latent-voice-live…", id="statusBar")
            with Horizontal(classes="row"):
                yield Button("Toggle VAD (V)", id="vadBtn")
                yield Button("Imitate Last (I)", id="imitBtn", variant="primary")
            yield RichLog(id="turnLog", highlight=True, markup=True)
        yield Footer()

    def on_mount(self) -> None:
        self.title = "Latent Voice TUI"
        self.sub_title = self.daemon_url
        self.set_interval(0.75, self._poll_daemon)
        self._poll_daemon()

    def _log(self, msg: str) -> None:
        self.query_one("#turnLog", RichLog).write(msg)

    def _poll_daemon(self) -> None:
        try:
            st = self.client.get_state()
        except RuntimeError as exc:
            self.query_one("#statusBar", Static).update(f"[bold red]Daemon offline:[/] {exc}")
            return

        self._vad_enabled = bool(st.get("vad_enabled", False))
        cx = st.get("cortex") or {}
        lat = cx.get("last_latency_ms")
        lat_s = f"{lat:.0f}ms" if lat is not None else "—"
        err = f" | [red]{cx['last_error']}[/]" if cx.get("last_error") else ""
        self.query_one("#statusBar", Static).update(
            f"[bold cyan]{st.get('mode')}[/] · VAD={'ON' if self._vad_enabled else 'OFF'} · "
            f"Cortex=[bold yellow]{cx.get('mode', '?')}[/] · Model=[green]{cx.get('llm_model', '—')}[/] · "
            f"Auth={'✓' if cx.get('auth_configured') else '✗'} · Last={lat_s}{err}"
        )
        last = st.get("last_utterance")
        if last and int(last.get("id", 0)) > self._last_utt_id:
            self._last_utt_id = int(last["id"])
            self._log(
                f"[bold]#{last['id']} {last['kind'].upper()}[/] "
                f"{last['duration_s']:.2f}s · rms={last['rms_db']:.1f}dB · "
                f"pred_mse={last['pred_error_mse']:.3f}"
            )

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "providerSel" and event.value in PROVIDER_PRESETS:
            p = PROVIDER_PRESETS[str(event.value)]
            self.query_one("#hostInput", Input).value = p["host"]
            self.query_one("#chatUrlInput", Input).value = p["chat_url"]
            self.query_one("#modelsUrlInput", Input).value = p["models_url"]
            self.query_one("#tokenCmdInput", Input).value = p["token_cmd"]
        elif event.select.id == "modeSel" and isinstance(event.value, str):
            self._apply_cortex(mode=event.value)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "hostInput":
            host = event.value.strip()
            if host and self.query_one("#providerSel", Select).value in ("github", "ghe"):
                self.query_one("#tokenCmdInput", Input).value = f"gh auth token -h {host}"

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "loginBtn":
            self.action_gh_login()
        elif bid == "refreshBtn":
            self.action_refresh_models()
        elif bid == "applyBtn":
            self._apply_cortex()
        elif bid == "vadBtn":
            self.action_toggle_vad()
        elif bid == "imitBtn":
            self.action_imitate_last()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        idx = event.list_view.index
        if idx is not None and 0 <= idx < len(self._models):
            model_id = self._models[idx]
            self._apply_cortex(mode="llm", llm_model=model_id)
            self.query_one("#modeSel", Select).value = "llm"

    def _apply_cortex(self, mode: str | None = None, llm_model: str | None = None) -> None:
        payload: dict[str, Any] = {
            "mode": mode or str(self.query_one("#modeSel", Select).value),
            "llm_url": self.query_one("#chatUrlInput", Input).value.strip(),
            "token_cmd": self.query_one("#tokenCmdInput", Input).value.strip(),
        }
        if llm_model:
            payload["llm_model"] = llm_model
        try:
            res = self.client._request("POST", "/api/cortex", payload)
            cx = res.get("cortex", {})
            self._log(f"[green]Cortex updated:[/] mode={cx.get('mode')} model={cx.get('llm_model')} auth={'✓' if cx.get('auth_configured') else '✗'}")
        except Exception as exc:
            self._log(f"[red]Cortex error:[/] {exc}")

    def action_refresh_models(self) -> None:
        models_url = self.query_one("#modelsUrlInput", Input).value.strip()
        token_cmd = self.query_one("#tokenCmdInput", Input).value.strip()
        self._log(f"[cyan]Fetching models from[/] {models_url} …")
        try:
            models = fetch_models(models_url, token_cmd)
        except Exception as exc:
            self._log(f"[red]Model fetch failed:[/] {exc}")
            return
        self._models = models
        lv = self.query_one("#modelList", ListView)
        lv.clear()
        for m in models:
            lv.append(ListItem(Label(m)))
        self._log(f"[green]Loaded {len(models)} models.[/] Press Enter on any model to activate Direct LLM mode.")

    def action_gh_login(self) -> None:
        host = self.query_one("#hostInput", Input).value.strip() or "github.com"
        with self.suspend():
            subprocess.run(["gh", "auth", "login", "-h", host, "-w"], check=False)
        self._log(f"[green]Returned from gh auth login ({host}).[/] Press R to browse models.")

    def action_toggle_vad(self) -> None:
        try:
            self.client._request("POST", "/api/vad", {"enabled": not self._vad_enabled})
            self._log(f"[cyan]VAD -> {'ON' if not self._vad_enabled else 'OFF'}[/]")
        except Exception as exc:
            self._log(f"[red]VAD error:[/] {exc}")

    def action_imitate_last(self) -> None:
        try:
            res = self.client.imitate_last(steps=5, use_jacobian=True)
            u = res.get("utterance", {})
            self._log(f"[emerald]Imitated #{u.get('id')}[/] pred_mse={u.get('pred_error_mse', 0):.3f}")
        except Exception as exc:
            self._log(f"[red]Imitate error:[/] {exc}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Interactive TUI for latent-voice-live")
    parser.add_argument(
        "--url",
        default=os.environ.get("LATENT_VOICE_URL", DEFAULT_DAEMON_URL),
        help=f"Base URL of running latent-voice-live daemon (default: {DEFAULT_DAEMON_URL})",
    )
    args = parser.parse_args(argv)
    LatentVoiceTUI(daemon_url=args.url).run()


if __name__ == "__main__":  # pragma: no cover
    main()
