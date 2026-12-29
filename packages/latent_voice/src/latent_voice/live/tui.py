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
from pathlib import Path
import shlex
import subprocess
import threading
import urllib.error
import urllib.request
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Footer, Header, Input, Label, ListItem, ListView, RichLog, Select, Static

from .cortex import _api_headers
from .mcp_server import DEFAULT_DAEMON_URL, DaemonClient

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "ghe": {
        "label": "GitHub Copilot (GHE)",
        "chat_url": "https://copilot-api.<host>/chat/completions",
        "models_url": "https://copilot-api.<host>/models",
        "host": "",
        "token_cmd": "",
    },
    "github": {
        "label": "GitHub Copilot (github.com)",
        "chat_url": "https://api.githubcopilot.com/chat/completions",
        "models_url": "https://api.githubcopilot.com/models",
        "host": "github.com",
        "token_cmd": "gh auth token -h github.com",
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


DEFAULT_CONFIG_PATH = Path.home() / ".config" / "latent-voice" / "tui.json"


def detect_logged_in_ghe_host() -> str:
    """Return the first logged-in non-github.com host from `gh auth status`, if any."""
    try:
        out = subprocess.check_output(
            ["gh", "auth", "status"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5.0,
        )
    except Exception:
        return ""
    for line in out.splitlines():
        s = line.strip()
        if s and not s.startswith(("-", "✓", "X", "!", "Logged")) and "." in s and " " not in s and s != "github.com":
            return s
    return ""


def load_tui_config(path: Path | None = DEFAULT_CONFIG_PATH) -> dict[str, str]:
    """Load non-secret TUI preferences (host, URLs, token_cmd, model, mode)."""
    if path is None or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {k: str(v) for k, v in data.items() if isinstance(v, str)} if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_tui_config(cfg: dict[str, str], path: Path | None = DEFAULT_CONFIG_PATH) -> None:
    """Persist non-secret TUI preferences (never stores tokens or secrets)."""
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass


def resolve_token(token_cmd: str) -> str:
    """Run `token_cmd` safely (no shell) to obtain a short-lived bearer token."""
    cmd = token_cmd.strip()
    if not cmd:
        return os.environ.get("LATENT_VOICE_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    return subprocess.check_output(shlex.split(cmd), text=True, timeout=10.0).strip()


def fetch_models(models_url: str, token_cmd: str = "") -> list[str]:
    """Fetch model IDs from OpenAI `/models`, Copilot `/models`, or Ollama `/api/tags`."""
    tok = resolve_token(token_cmd)
    headers = _api_headers(models_url, accept="application/json", token=tok)
    req = urllib.request.Request(models_url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            ctype = resp.headers.get("Content-Type", "")
            raw = resp.read().decode("utf-8", errors="replace")
            status = resp.status
    except urllib.error.HTTPError as exc:
        body = exc.read(240).decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"HTTP {exc.code} from {models_url}: {body or exc.reason}") from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        snippet = raw.strip().replace("\n", " ")[:120]
        raise RuntimeError(
            f"HTTP {status} ({ctype or 'unknown'}) returned non-JSON from {models_url}: {snippet!r}"
        ) from exc

    # 1. Ollama `/api/tags`: {"models": [{"name": "qwen3.5:latest"}, ...]}
    if isinstance(data, dict) and "models" in data and isinstance(data["models"], list):
        return sorted({str(m.get("name") or m.get("id")) for m in data["models"] if m.get("name") or m.get("id")})
    # 2. OpenAI / Copilot `/models`: {"data": [{"id": "..."}, ...]}
    if isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
        return sorted({str(m.get("id")) for m in data["data"] if m.get("id")})
    # 3. Raw list: [{"id": "...", ...}, ...]
    if isinstance(data, list):
        return sorted({str(m.get("id") or m.get("name")) for m in data if isinstance(m, dict) and (m.get("id") or m.get("name"))})
    return []


class LatentVoiceTUI(App[None]):
    """Terminal UI for auth, model browsing, and live sensorimotor voice control."""

    CSS = """
    Screen { background: #0c0f14; color: #e6ecf5; }
    #topRow { height: 14; margin: 0 1; }
    .panel {
        border: round #2b364a;
        background: #141923;
        padding: 0 1;
        margin: 0 1 0 0;
    }
    .panelTitle { color: #93c5fd; text-style: bold; margin: 0; }
    #authPanel { width: 1fr; }
    #modelPanel { width: 1fr; margin-right: 0; }
    #bottomPanel { height: 1fr; margin: 0 1 0 1; border: round #2b364a; background: #141923; padding: 0 1; }
    .fieldRow { height: 1; margin-bottom: 0; align-vertical: middle; }
    .fieldLabel { width: 11; color: #94a3b8; }
    .compactInput { width: 1fr; height: 1; border: none; background: #0a0d12; padding: 0 1; }
    .compactInput:focus { background: #1e293b; }
    .btnRow { height: 1; margin-top: 1; align-vertical: middle; }
    .modeRow { height: 3; margin-bottom: 0; align-vertical: middle; }
    #providerSel { margin-bottom: 0; }
    #modeSel { width: 1fr; margin-right: 1; }
    Button { margin-right: 1; padding: 0 2; }
    #statusBar { color: #38bdf8; margin: 0; }
    #modelList { height: 1fr; border: solid #232b3a; background: #0a0d12; margin-top: 1; }
    #turnLog { height: 1fr; border: solid #232b3a; background: #0a0d12; margin-top: 1; }
    #chatRow { height: 1; margin-top: 1; align-vertical: middle; }
    #chatInput { width: 1fr; height: 1; border: none; background: #0a0d12; padding: 0 1; margin-right: 1; }
    #chatInput:focus { background: #1e293b; }
    """

    BINDINGS = [
        Binding("r", "refresh_models", "Fetch Models"),
        Binding("l", "gh_login", "gh Login"),
        Binding("a", "apply_cortex", "Apply"),
        Binding("v", "toggle_vad", "Toggle VAD"),
        Binding("i", "imitate_last", "Imitate"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(
        self,
        daemon_url: str = DEFAULT_DAEMON_URL,
        config_path: Path | None = DEFAULT_CONFIG_PATH,
    ) -> None:
        super().__init__()
        self.daemon_url = daemon_url
        self.config_path = config_path
        self._saved_cfg = load_tui_config(config_path)
        if not self._saved_cfg.get("host") and config_path is not None:
            auto_host = detect_logged_in_ghe_host()
            if auto_host:
                self._saved_cfg = {
                    "provider": "ghe",
                    "host": auto_host,
                    "chat_url": f"https://copilot-api.{auto_host}/chat/completions",
                    "models_url": f"https://copilot-api.{auto_host}/models",
                    "token_cmd": f"gh auth token -h {auto_host}",
                    "mode": self._saved_cfg.get("mode") or "llm",
                    "llm_model": self._saved_cfg.get("llm_model", ""),
                }
        self._initial_provider = (
            self._saved_cfg.get("provider")
            if self._saved_cfg.get("provider") in PROVIDER_PRESETS
            else "ghe"
        )
        preset = PROVIDER_PRESETS[self._initial_provider]
        self._initial_host = self._saved_cfg.get("host", preset["host"])
        self._initial_chat_url = self._saved_cfg.get("chat_url", preset["chat_url"])
        self._initial_models_url = self._saved_cfg.get("models_url", preset["models_url"])
        self._initial_token_cmd = self._saved_cfg.get("token_cmd", preset["token_cmd"])
        self._initial_mode = (
            self._saved_cfg.get("mode")
            if self._saved_cfg.get("mode") in ("off", "reflex", "imitate", "llm")
            else "reflex"
        )
        self._ui_ready = False
        self.client = DaemonClient(base_url=daemon_url, timeout_s=5.0)
        self._vad_enabled = False
        self._last_utt_id = 0
        self._last_chat_id = 0
        self._selected_model: str = self._saved_cfg.get("llm_model", "")
        self._all_models: list[str] = []
        self._shown_models: list[str] = []

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="topRow"):
            with Vertical(id="authPanel", classes="panel"):
                yield Label("1. Provider & Auth (zero CLI harness)", classes="panelTitle")
                yield Select(
                    [(v["label"], k) for k, v in PROVIDER_PRESETS.items()],
                    value=self._initial_provider,
                    id="providerSel",
                )
                with Horizontal(classes="fieldRow"):
                    yield Label("Host", classes="fieldLabel")
                    yield Input(
                        value=self._initial_host,
                        placeholder="your-org.ghe.com",
                        id="hostInput",
                        classes="compactInput",
                    )
                with Horizontal(classes="fieldRow"):
                    yield Label("Chat URL", classes="fieldLabel")
                    yield Input(
                        value=self._initial_chat_url,
                        placeholder="https://.../chat/completions",
                        id="chatUrlInput",
                        classes="compactInput",
                    )
                with Horizontal(classes="fieldRow"):
                    yield Label("Models URL", classes="fieldLabel")
                    yield Input(
                        value=self._initial_models_url,
                        placeholder="https://.../models",
                        id="modelsUrlInput",
                        classes="compactInput",
                    )
                with Horizontal(classes="fieldRow"):
                    yield Label("Token cmd", classes="fieldLabel")
                    yield Input(
                        value=self._initial_token_cmd,
                        placeholder="gh auth token -h <host>",
                        id="tokenCmdInput",
                        classes="compactInput",
                    )
                with Horizontal(classes="btnRow"):
                    yield Button("gh Login (L)", id="loginBtn", variant="primary", compact=True)
                    yield Button("Fetch Models (R)", id="refreshBtn", variant="success", compact=True)

            with Vertical(id="modelPanel", classes="panel"):
                yield Label("2. Models & Auto-Reply Mode", classes="panelTitle")
                with Horizontal(classes="modeRow"):
                    yield Select(
                        [
                            ("OFF (manual)", "off"),
                            ("Reflex PCN (<25ms)", "reflex"),
                            ("Imitate Mirror", "imitate"),
                            ("Direct LLM API", "llm"),
                        ],
                        value=self._initial_mode,
                        id="modeSel",
                    )
                    yield Button("Apply (A)", id="applyBtn", variant="warning", compact=True)
                with Horizontal(classes="fieldRow"):
                    yield Label("Filter", classes="fieldLabel")
                    yield Input(placeholder="type to filter models (e.g. claude, gpt, gemini)…", id="modelFilter", classes="compactInput")
                yield ListView(id="modelList")

        with Vertical(id="bottomPanel"):
            yield Static("Connecting to latent-voice-live…", id="statusBar")
            with Horizontal(classes="btnRow"):
                yield Button("Toggle VAD (V)", id="vadBtn", compact=True)
                yield Button("Imitate Last (I)", id="imitBtn", variant="primary", compact=True)
            yield RichLog(id="turnLog", highlight=True, markup=True, wrap=True)
            with Horizontal(id="chatRow"):
                yield Input(
                    placeholder="Type to chat (Enter to send) — or Toggle VAD to speak…",
                    id="chatInput",
                )
                yield Button("Send", id="sendBtn", variant="primary", compact=True)
        yield Footer()

    def on_mount(self) -> None:
        self.title = "Latent Voice TUI"
        self.sub_title = self.daemon_url
        self.set_interval(0.75, self._poll_daemon)
        self._poll_daemon()
        self.call_after_refresh(self._finish_startup)

    def _finish_startup(self) -> None:
        self._ui_ready = True
        if self._initial_chat_url and "<host>" not in self._initial_chat_url:
            self._apply_cortex(
                mode=self._initial_mode,
                llm_model=self._selected_model or None,
                save=False,
            )
            self.action_refresh_models()

    def _persist_settings(self, *, mode: str | None = None, llm_model: str | None = None) -> None:
        if not self._ui_ready or self.config_path is None:
            return
        if llm_model:
            self._selected_model = llm_model
        save_tui_config(
            {
                "provider": str(self.query_one("#providerSel", Select).value),
                "host": self.query_one("#hostInput", Input).value.strip(),
                "chat_url": self.query_one("#chatUrlInput", Input).value.strip(),
                "models_url": self.query_one("#modelsUrlInput", Input).value.strip(),
                "token_cmd": self.query_one("#tokenCmdInput", Input).value.strip(),
                "mode": mode or str(self.query_one("#modeSel", Select).value),
                "llm_model": self._selected_model,
            },
            self.config_path,
        )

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
            if cx.get("mode") != "llm":
                self._log(
                    f"[dim]#{last['id']} {last['kind'].upper()} "
                    f"{last['duration_s']:.2f}s · rms={last['rms_db']:.1f}dB · "
                    f"pred_mse={last['pred_error_mse']:.3f}[/]"
                )

        for entry in cx.get("chat_log") or []:
            cid = int(entry.get("id", 0))
            if cid <= self._last_chat_id:
                continue
            self._last_chat_id = cid
            role = entry.get("role")
            text = str(entry.get("text") or "")
            if role == "user":
                tag = "You (voice)" if entry.get("kind") == "voice" else "You"
                self._log(f"[bold cyan]{tag}:[/] {text}")
            else:
                dur = entry.get("duration_s")
                lat_ms = entry.get("latency_ms")
                meta = []
                if lat_ms is not None:
                    meta.append(f"{lat_ms:.0f}ms")
                if dur is not None:
                    meta.append(f"{dur:.1f}s voice")
                meta_s = f" [dim]({' · '.join(meta)})[/]" if meta else ""
                self._log(f"[bold magenta]Her[/]{meta_s}: {text}")

    def on_select_changed(self, event: Select.Changed) -> None:
        if not self._ui_ready:
            return
        if event.select.id == "providerSel" and event.value in PROVIDER_PRESETS:
            p = PROVIDER_PRESETS[str(event.value)]
            self.query_one("#hostInput", Input).value = p["host"]
            self.query_one("#chatUrlInput", Input).value = p["chat_url"]
            self.query_one("#modelsUrlInput", Input).value = p["models_url"]
            self.query_one("#tokenCmdInput", Input).value = p["token_cmd"]
        elif event.select.id == "modeSel" and isinstance(event.value, str):
            self._apply_cortex(mode=event.value)

    def on_input_changed(self, event: Input.Changed) -> None:
        if not self._ui_ready:
            return
        if event.input.id == "hostInput":
            host = event.value.strip()
            provider = self.query_one("#providerSel", Select).value
            if host and provider == "ghe":
                self.query_one("#chatUrlInput", Input).value = f"https://copilot-api.{host}/chat/completions"
                self.query_one("#modelsUrlInput", Input).value = f"https://copilot-api.{host}/models"
                self.query_one("#tokenCmdInput", Input).value = f"gh auth token -h {host}"
            elif host and provider == "github":
                self.query_one("#tokenCmdInput", Input).value = f"gh auth token -h {host}"
        elif event.input.id == "modelFilter":
            self._render_model_list(event.value.strip().lower())

    def _render_model_list(self, query: str = "") -> None:
        self._shown_models = [m for m in self._all_models if query in m.lower()] if query else list(self._all_models)
        lv = self.query_one("#modelList", ListView)
        lv.clear()
        for m in self._shown_models:
            lv.append(ListItem(Label(m)))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "chatInput":
            self._send_chat()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "loginBtn":
            self.action_gh_login()
        elif bid == "refreshBtn":
            self.action_refresh_models()
        elif bid == "applyBtn":
            self.action_apply_cortex()
        elif bid == "vadBtn":
            self.action_toggle_vad()
        elif bid == "imitBtn":
            self.action_imitate_last()
        elif bid == "sendBtn":
            self._send_chat()

    def _send_chat(self) -> None:
        inp = self.query_one("#chatInput", Input)
        text = inp.value.strip()
        if not text:
            return
        inp.value = ""
        self._log("[dim]… thinking & vocalizing …[/]")

        def _worker() -> None:
            try:
                client = DaemonClient(base_url=self.daemon_url, timeout_s=30.0)
                client._request("POST", "/api/chat", {"text": text})
                self.call_from_thread(self._poll_daemon)
            except Exception as exc:
                self.call_from_thread(self._log, f"[red]Chat error:[/] {exc}")

        threading.Thread(target=_worker, name="lv-tui-chat", daemon=True).start()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        idx = event.list_view.index
        if idx is not None and 0 <= idx < len(self._shown_models):
            model_id = self._shown_models[idx]
            self._apply_cortex(mode="llm", llm_model=model_id)
            self.query_one("#modeSel", Select).value = "llm"

    def action_apply_cortex(self) -> None:
        self._apply_cortex()

    def _apply_cortex(self, mode: str | None = None, llm_model: str | None = None, *, save: bool = True) -> None:
        eff_mode = mode or str(self.query_one("#modeSel", Select).value)
        eff_model = llm_model or self._selected_model or None
        payload: dict[str, Any] = {
            "mode": eff_mode,
            "llm_url": self.query_one("#chatUrlInput", Input).value.strip(),
            "token_cmd": self.query_one("#tokenCmdInput", Input).value.strip(),
        }
        if eff_model:
            payload["llm_model"] = eff_model
        if save:
            self._persist_settings(mode=eff_mode, llm_model=eff_model)
        try:
            res = self.client._request("POST", "/api/cortex", payload)
            cx = res.get("cortex", {})
            self._log(f"[green]Cortex updated:[/] mode={cx.get('mode')} model={cx.get('llm_model')} auth={'✓' if cx.get('auth_configured') else '✗'}")
        except Exception as exc:
            self._log(f"[red]Cortex error:[/] {exc}")

    def action_refresh_models(self) -> None:
        models_url = self.query_one("#modelsUrlInput", Input).value.strip()
        token_cmd = self.query_one("#tokenCmdInput", Input).value.strip()
        if "<host>" in models_url:
            self._log("[yellow]Enter your GHE host in the Host field first (e.g. your-org.ghe.com).[/]")
            return
        self._log(f"[cyan]Fetching models from[/] {models_url} …")
        try:
            models = fetch_models(models_url, token_cmd)
        except Exception as exc:
            self._log(f"[red]Model fetch failed:[/] {exc}")
            return
        self._all_models = models
        self._render_model_list(self.query_one("#modelFilter", Input).value.strip().lower())
        self._log(f"[green]Loaded {len(models)} models.[/] Click or press Enter on any model to activate Direct LLM mode.")

    def action_gh_login(self) -> None:
        host = self.query_one("#hostInput", Input).value.strip() or "github.com"
        with self.suspend():
            subprocess.run(["gh", "auth", "login", "-h", host, "-w"], check=False)
        self._log(f"[green]Returned from gh auth login ({host}).[/] Press R to fetch models.")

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
            self._log(f"[green]Imitated #{u.get('id')}[/] pred_mse={u.get('pred_error_mse', 0):.3f}")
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
