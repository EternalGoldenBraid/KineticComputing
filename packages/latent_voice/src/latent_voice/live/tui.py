"""Interactive chat-first Textual TUI (`latent-voice-tui`) for `latent-voice-live`.

Designed like `copilot-cli`: full-screen conversation transcript, compact status bar,
single prompt input at the bottom, and slash commands (`/models`, `/login`, `/mode`,
`/vad`, `/imitate`, `/help`) with modal overlays only when you ask for them.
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
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, Header, Input, Label, ListItem, ListView, RichLog, Select, Static

from .cortex import DEFAULT_VOICE_BRIEF_PATH, _api_headers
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

SLASH_COMMANDS: list[tuple[str, str]] = [
    ("/models", "Open filterable model picker (or /models <id>)"),
    ("/login", "Configure provider/host or run gh browser login"),
    ("/mode", "Switch cortex mode: off | reflex | imitate | llm"),
    ("/mesh", "List Agent Mesh peers or '/mesh send <peer> <msg>'"),
    ("/vad", "Toggle microphone voice-activity detection"),
    ("/imitate", "Active-inference imitation of your last utterance"),
    ("/brief", "Show path to live-reloaded voice_brief.md"),
    ("/help", "Show all slash commands"),
    ("/quit", "Exit Latent Voice TUI"),
]

_SPARK = "▁▂▃▄▅▆▇█"


def _render_sparkline(vals: list[float], *, signed: bool = False, width: int = 28) -> str:
    """Render a compact Unicode sparkline from 0..1 (or -1..1 when signed=True)."""
    if not vals:
        return "▁" * width
    step = max(1, len(vals) / width)
    out: list[str] = []
    for i in range(width):
        v = float(vals[min(int(i * step), len(vals) - 1)])
        norm = min(1.0, abs(v) * 2.2) if signed else max(0.0, min(1.0, v))
        idx = min(len(_SPARK) - 1, max(0, int(norm * (len(_SPARK) - 1))))
        out.append(_SPARK[idx])
    return "".join(out)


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

    if isinstance(data, dict) and "models" in data and isinstance(data["models"], list):
        return sorted({str(m.get("name") or m.get("id")) for m in data["models"] if m.get("name") or m.get("id")})
    if isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
        return sorted({str(m.get("id")) for m in data["data"] if m.get("id")})
    if isinstance(data, list):
        return sorted({str(m.get("id") or m.get("name")) for m in data if isinstance(m, dict) and (m.get("id") or m.get("name"))})
    return []


class ModelPickerModal(ModalScreen[str | None]):
    """Centered `/models` modal with live search filter."""

    BINDINGS = [Binding("escape", "cancel", "Close")]

    CSS = """
    ModelPickerModal { align: center middle; background: rgba(0, 0, 0, 0.65); }
    #modelDialog {
        width: 66;
        height: 22;
        border: round #38bdf8;
        background: #141923;
        padding: 1 2;
    }
    #modelTitle { color: #93c5fd; text-style: bold; margin-bottom: 1; }
    #modelStatus { color: #94a3b8; height: 1; margin-bottom: 1; }
    #modalFilter { height: 1; border: none; background: #0a0d12; padding: 0 1; margin-bottom: 1; }
    #modalModelList { height: 1fr; border: solid #232b3a; background: #0a0d12; }
    """

    def __init__(self, models_url: str, token_cmd: str, cached_models: list[str] | None = None) -> None:
        super().__init__()
        self.models_url = models_url
        self.token_cmd = token_cmd
        self._all_models: list[str] = list(cached_models or [])
        self._shown_models: list[str] = list(self._all_models)

    def compose(self) -> ComposeResult:
        with Vertical(id="modelDialog"):
            yield Label("Select Model  (Enter to pick · Esc to cancel)", id="modelTitle")
            yield Static("Loading models…", id="modelStatus")
            yield Input(placeholder="Filter models (e.g. gemini, claude, gpt)…", id="modalFilter")
            yield ListView(id="modalModelList")

    def on_mount(self) -> None:
        self.query_one("#modalFilter", Input).focus()
        if self._all_models:
            self._render_list("")
            self.query_one("#modelStatus", Static).update(f"{len(self._all_models)} models (refreshing…)")
        threading.Thread(target=self._fetch_worker, daemon=True).start()

    def _fetch_worker(self) -> None:
        if not self.models_url or "<host>" in self.models_url:
            self.app.call_from_thread(
                self.query_one("#modelStatus", Static).update,
                "[yellow]No models URL configured — run /login first.[/]",
            )
            return
        try:
            models = fetch_models(self.models_url, self.token_cmd)
        except Exception as exc:
            self.app.call_from_thread(
                self.query_one("#modelStatus", Static).update,
                f"[red]Fetch failed:[/] {exc}",
            )
            return
        self.app.call_from_thread(self._apply_models, models)

    def _apply_models(self, models: list[str]) -> None:
        self._all_models = models
        query = self.query_one("#modalFilter", Input).value.strip().lower()
        self._render_list(query)
        self.query_one("#modelStatus", Static).update(f"[green]{len(models)} models available[/]")

    def _render_list(self, query: str) -> None:
        self._shown_models = [m for m in self._all_models if query in m.lower()] if query else list(self._all_models)
        lv = self.query_one("#modalModelList", ListView)
        lv.clear()
        for m in self._shown_models:
            lv.append(ListItem(Label(m)))

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "modalFilter":
            self._render_list(event.value.strip().lower())

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "modalFilter" and self._shown_models:
            self.dismiss(self._shown_models[0])

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        idx = event.list_view.index
        if idx is not None and 0 <= idx < len(self._shown_models):
            self.dismiss(self._shown_models[idx])

    def action_cancel(self) -> None:
        self.dismiss(None)


class LoginModal(ModalScreen[dict[str, str] | None]):
    """Centered `/login` modal for provider/host setup and `gh auth login`."""

    BINDINGS = [Binding("escape", "cancel", "Close")]

    CSS = """
    LoginModal { align: center middle; background: rgba(0, 0, 0, 0.65); }
    #loginDialog {
        width: 72;
        height: 17;
        border: round #38bdf8;
        background: #141923;
        padding: 1 2;
    }
    #loginTitle { color: #93c5fd; text-style: bold; margin-bottom: 1; }
    .fieldRow { height: 1; margin-bottom: 1; align-vertical: middle; }
    .fieldLabel { width: 11; color: #94a3b8; }
    .compactInput { width: 1fr; height: 1; border: none; background: #0a0d12; padding: 0 1; }
    .btnRow { height: 1; margin-top: 1; align-vertical: middle; }
    Button { margin-right: 1; padding: 0 2; }
    """

    def __init__(self, cfg: dict[str, str]) -> None:
        super().__init__()
        self._cfg = dict(cfg)
        self._ui_ready = False

    def compose(self) -> ComposeResult:
        prov = self._cfg.get("provider") if self._cfg.get("provider") in PROVIDER_PRESETS else "ghe"
        with Vertical(id="loginDialog"):
            yield Label("Provider & Auth  (Esc to cancel)", id="loginTitle")
            yield Select([(v["label"], k) for k, v in PROVIDER_PRESETS.items()], value=prov, id="modalProv")
            with Horizontal(classes="fieldRow"):
                yield Label("Host", classes="fieldLabel")
                yield Input(value=self._cfg.get("host", ""), placeholder="your-org.ghe.com", id="modalHost", classes="compactInput")
            with Horizontal(classes="fieldRow"):
                yield Label("Chat URL", classes="fieldLabel")
                yield Input(value=self._cfg.get("chat_url", ""), id="modalChatUrl", classes="compactInput")
            with Horizontal(classes="fieldRow"):
                yield Label("Models URL", classes="fieldLabel")
                yield Input(value=self._cfg.get("models_url", ""), id="modalModelsUrl", classes="compactInput")
            with Horizontal(classes="fieldRow"):
                yield Label("Token cmd", classes="fieldLabel")
                yield Input(value=self._cfg.get("token_cmd", ""), id="modalTokenCmd", classes="compactInput")
            with Horizontal(classes="btnRow"):
                yield Button("Save & Apply", id="saveBtn", variant="success", compact=True)
                yield Button("Browser gh Login", id="ghBtn", variant="primary", compact=True)
                yield Button("Cancel", id="cancelBtn", compact=True)

    def on_mount(self) -> None:
        self.call_after_refresh(self._mark_ready)

    def _mark_ready(self) -> None:
        self._ui_ready = True
        self.query_one("#modalHost", Input).focus()

    def on_select_changed(self, event: Select.Changed) -> None:
        if not self._ui_ready or event.select.id != "modalProv":
            return
        p = PROVIDER_PRESETS.get(str(event.value))
        if p:
            self.query_one("#modalHost", Input).value = p["host"]
            self.query_one("#modalChatUrl", Input).value = p["chat_url"]
            self.query_one("#modalModelsUrl", Input).value = p["models_url"]
            self.query_one("#modalTokenCmd", Input).value = p["token_cmd"]

    def on_input_changed(self, event: Input.Changed) -> None:
        if not self._ui_ready or event.input.id != "modalHost":
            return
        host = event.value.strip()
        prov = str(self.query_one("#modalProv", Select).value)
        if host and prov == "ghe":
            self.query_one("#modalChatUrl", Input).value = f"https://copilot-api.{host}/chat/completions"
            self.query_one("#modalModelsUrl", Input).value = f"https://copilot-api.{host}/models"
            self.query_one("#modalTokenCmd", Input).value = f"gh auth token -h {host}"
        elif host and prov == "github":
            self.query_one("#modalTokenCmd", Input).value = f"gh auth token -h {host}"

    def _collect(self, run_gh_login: bool = False) -> dict[str, str]:
        return {
            "provider": str(self.query_one("#modalProv", Select).value),
            "host": self.query_one("#modalHost", Input).value.strip(),
            "chat_url": self.query_one("#modalChatUrl", Input).value.strip(),
            "models_url": self.query_one("#modalModelsUrl", Input).value.strip(),
            "token_cmd": self.query_one("#modalTokenCmd", Input).value.strip(),
            "run_gh_login": "1" if run_gh_login else "",
        }

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "saveBtn":
            self.dismiss(self._collect(run_gh_login=False))
        elif event.button.id == "ghBtn":
            self.dismiss(self._collect(run_gh_login=True))
        else:
            self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class LatentVoiceTUI(App[None]):
    """Chat-first terminal UI for live voice & text interaction with `latent-voice-live`."""

    CSS = """
    Screen { background: #0c0f14; color: #e6ecf5; }
    #statusBar {
        height: 1;
        background: #141923;
        color: #38bdf8;
        padding: 0 2;
    }
    #audioBar {
        height: 2;
        background: #101520;
        color: #64748b;
        padding: 0 2;
        border-bottom: solid #232b3a;
    }
    #turnLog {
        height: 1fr;
        background: #0c0f14;
        padding: 1 2;
    }
    #slashHint {
        height: auto;
        max-height: 5;
        background: #141923;
        color: #93c5fd;
        padding: 0 2;
        border-top: solid #2b364a;
        display: none;
    }
    #slashHint.visible { display: block; }
    #promptRow {
        height: 3;
        background: #141923;
        border-top: solid #2b364a;
        padding: 0 1;
        align-vertical: middle;
    }
    #promptPrefix { width: 3; color: #38bdf8; text-style: bold; }
    #chatInput { width: 1fr; height: 1; border: none; background: #141923; padding: 0 1; }
    #chatInput:focus { background: #1a2232; }
    """

    BINDINGS = [
        Binding("ctrl+m", "open_models", "Models (/models)"),
        Binding("ctrl+l", "open_login", "Login (/login)"),
        Binding("ctrl+v", "toggle_vad", "VAD (/vad)"),
        Binding("tab", "complete_slash", "Complete", show=False),
        Binding("ctrl+q", "quit", "Quit"),
    ]

    def __init__(
        self,
        daemon_url: str = DEFAULT_DAEMON_URL,
        config_path: Path | None = DEFAULT_CONFIG_PATH,
    ) -> None:
        super().__init__()
        self.daemon_url = daemon_url
        self.config_path = config_path
        self.cfg = self._init_config(config_path)
        self.client = DaemonClient(base_url=daemon_url, timeout_s=5.0)
        self._vad_enabled = False
        self._last_utt_id = 0
        self._last_chat_id = 0
        self._logged_ear_ids: set[int] = set()
        self._cached_models: list[str] = []

    @staticmethod
    def _init_config(config_path: Path | None) -> dict[str, str]:
        cfg = load_tui_config(config_path)
        if not cfg.get("host") and config_path is not None:
            auto_host = detect_logged_in_ghe_host()
            if auto_host:
                cfg = {
                    "provider": "ghe",
                    "host": auto_host,
                    "chat_url": f"https://copilot-api.{auto_host}/chat/completions",
                    "models_url": f"https://copilot-api.{auto_host}/models",
                    "token_cmd": f"gh auth token -h {auto_host}",
                    "mode": cfg.get("mode") or "llm",
                    "llm_model": cfg.get("llm_model", ""),
                }
        prov = cfg.get("provider") if cfg.get("provider") in PROVIDER_PRESETS else "ghe"
        preset = PROVIDER_PRESETS[prov]
        return {
            "provider": prov,
            "host": cfg.get("host", preset["host"]),
            "chat_url": cfg.get("chat_url", preset["chat_url"]),
            "models_url": cfg.get("models_url", preset["models_url"]),
            "token_cmd": cfg.get("token_cmd", preset["token_cmd"]),
            "mode": cfg.get("mode") if cfg.get("mode") in ("off", "reflex", "imitate", "llm") else "llm",
            "llm_model": cfg.get("llm_model", ""),
        }

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("Connecting to latent-voice-live…", id="statusBar")
        yield Static("WAVE " + "▁" * 24 + "   SPEC " + "▁" * 24 + "   -60.0dB  FE=0.00", id="audioBar")
        yield RichLog(id="turnLog", highlight=True, markup=True, wrap=True)
        yield Static("", id="slashHint")
        with Horizontal(id="promptRow"):
            yield Label("›", id="promptPrefix")
            yield Input(
                placeholder="Type a message, or /models, /login, /mode, /vad, /imitate, /help (Tab completes)",
                id="chatInput",
            )
        yield Footer()

    def on_mount(self) -> None:
        self.title = "Latent Voice"
        self.sub_title = self.daemon_url
        self.query_one("#chatInput", Input).focus()
        self.set_interval(0.2, self._poll_daemon)
        self._poll_daemon()
        self._log("[bold cyan]Latent Voice[/] [dim]— direct zero-harness vocal companion (closed-loop self-hearing)[/]")
        self._log("[dim]Commands: /models  /login  /mode [off|reflex|imitate|llm]  /vad  /imitate  /brief  /help[/]")
        if self.cfg.get("chat_url") and "<host>" not in self.cfg["chat_url"]:
            self._apply_cortex(save=False)

    def _log(self, msg: str) -> None:
        self.query_one("#turnLog", RichLog).write(msg)

    def _save_cfg(self) -> None:
        save_tui_config(self.cfg, self.config_path)

    def _apply_cortex(self, *, save: bool = True) -> None:
        payload: dict[str, Any] = {
            "mode": self.cfg.get("mode") or "llm",
            "llm_url": self.cfg.get("chat_url", ""),
            "token_cmd": self.cfg.get("token_cmd", ""),
        }
        if self.cfg.get("llm_model"):
            payload["llm_model"] = self.cfg["llm_model"]
        if save:
            self._save_cfg()
        try:
            res = self.client._request("POST", "/api/cortex", payload)
            cx = res.get("cortex", {})
            self._log(
                f"[dim]Connected: mode={cx.get('mode')} · model={cx.get('llm_model')} · "
                f"auth={'✓' if cx.get('auth_configured') else '✗'}[/]"
            )
        except Exception as exc:
            self._log(f"[red]Daemon config error:[/] {exc}")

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
        err = f" · [red]{cx['last_error']}[/]" if cx.get("last_error") else ""
        host_tag = self.cfg.get("host") or "local"
        mesh = st.get("mesh") or {}
        mesh_tag = f" · mesh={mesh.get('peer_count', 0)}" if mesh.get("connected") else ""
        self.query_one("#statusBar", Static).update(
            f"[bold cyan]{st.get('mode')}[/] · VAD={'[green]ON[/]' if self._vad_enabled else 'OFF'} · "
            f"[bold yellow]{cx.get('mode', '?')}[/] · [green]{cx.get('llm_model', '—')}[/] · "
            f"{host_tag} ({'✓' if cx.get('auth_configured') else '✗'}){mesh_tag} · {lat_s}{err}"
        )

        lf = st.get("live_frame") or {}
        if lf:
            wave_s = _render_sparkline(lf.get("wave") or [], signed=True, width=24)
            spec_s = _render_sparkline(lf.get("spec") or [], signed=False, width=24)
            db = float(lf.get("rms_db", -60.0))
            fe = float(lf.get("free_energy", 0.0))
            color = "magenta" if lf.get("mode") == "SPEAKING" else ("green" if db > -40.0 else "dim")
            self.query_one("#audioBar", Static).update(
                f"[bold {color}]WAVE[/] [{color}]{wave_s}[/]   "
                f"[bold cyan]SPEC[/] [cyan]{spec_s}[/]   "
                f"[dim]{db:5.1f}dB · FE={fe:.2f}[/]"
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
            sh = entry.get("self_heard") or {}
            if cid > self._last_chat_id:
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
                        meta.append(f"{dur:.1f}s")
                    meta_s = f" [dim]({' · '.join(meta)})[/]" if meta else ""
                    self._log(f"[bold magenta]Her[/]{meta_s}: {text}")
            if sh and cid not in self._logged_ear_ids:
                self._logged_ear_ids.add(cid)
                aud = sh.get("audibility", "?")
                surp = float(sh.get("surprise_mse", 0.0))
                db = float(sh.get("rms_db", -60.0))
                flag = " [yellow]surprised[/]" if sh.get("surprised") else ""
                self._log(f"  [dim]↳ ear: {db:.1f}dB ({aud}) · surprise={surp:.3f}[/]{flag}")

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "chatInput":
            return
        hint = self.query_one("#slashHint", Static)
        val = event.value
        if val.startswith("/") and " " not in val:
            matches = [(c, d) for c, d in SLASH_COMMANDS if c.startswith(val.lower())]
            if matches:
                lines = [f"[bold cyan]{c:<10}[/] [dim]{d}[/]" for c, d in matches[:5]]
                hint.update("\n".join(lines))
                hint.add_class("visible")
                return
        hint.remove_class("visible")

    def action_complete_slash(self) -> None:
        inp = self.query_one("#chatInput", Input)
        val = inp.value
        if val.startswith("/") and " " not in val:
            matches = [c for c, _ in SLASH_COMMANDS if c.startswith(val.lower())]
            if matches:
                inp.value = matches[0] + (" " if matches[0] in ("/mode", "/login") else "")
                inp.cursor_position = len(inp.value)
                self.query_one("#slashHint", Static).remove_class("visible")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "chatInput":
            return
        self.query_one("#slashHint", Static).remove_class("visible")
        raw = event.value.strip()
        event.input.value = ""
        if not raw:
            return
        if raw.startswith("/"):
            self._handle_slash(raw)
        else:
            self._send_chat(raw)

    def _handle_slash(self, raw: str) -> None:
        parts = raw.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/models", "/model"):
            if arg:
                self.cfg["llm_model"] = arg
                self.cfg["mode"] = "llm"
                self._apply_cortex(save=True)
            else:
                self.action_open_models()
        elif cmd == "/login":
            if arg:
                self._run_gh_login(arg)
            else:
                self.action_open_login()
        elif cmd == "/mode":
            if arg in ("off", "reflex", "imitate", "llm"):
                self.cfg["mode"] = arg
                self._apply_cortex(save=True)
            else:
                self._log("[yellow]Usage:[/] /mode [off|reflex|imitate|llm]")
        elif cmd == "/mesh":
            if arg.lower().startswith("send "):
                parts = arg[5:].strip().split(None, 1)
                if len(parts) < 2:
                    self._log("[yellow]Usage: /mesh send <peer_or_repo> <message>[/]")
                    return
                to, msg = parts
                self._mesh_send(to, msg)
            else:
                self._mesh_list()
            return
        elif cmd == "/vad":
            self.action_toggle_vad()
        elif cmd == "/imitate":
            self.action_imitate_last()
        elif cmd == "/brief":
            self._log(f"[cyan]Voice brief:[/] {DEFAULT_VOICE_BRIEF_PATH} [dim](reloaded live on every turn)[/]")
        elif cmd in ("/quit", "/exit"):
            self.exit()
        elif cmd == "/help":
            self._log(
                "[bold]Slash commands:[/]\n"
                "  /models [id]          Open model picker (or set model directly)\n"
                "  /login [host]         Configure provider/host or run gh browser login\n"
                "  /mode <mode>          Switch cortex: off | reflex | imitate | llm\n"
                "  /mesh [send <to> ..]  List Agent Mesh peers or send a mesh message\n"
                "  /vad                  Toggle microphone voice-activity detection\n"
                "  /imitate              Active-inference imitation of your last utterance\n"
                "  /brief                Show path to live-reloaded voice_brief.md\n"
                "  /quit                 Exit TUI"
            )
        else:
            self._log(f"[yellow]Unknown command {cmd!r}.[/] Try /help")

    def _mesh_list(self) -> None:
        def _run() -> None:
            try:
                st = _http_json("GET", f"{self.daemon_url}/api/mesh", timeout=3.0)
                if not st.get("connected"):
                    self.call_from_thread(self._log, f"[yellow]Mesh not connected: {st.get('last_error')}[/]")
                    return
                peers = st.get("peers") or []
                lines = [f"[bold cyan]Agent Mesh[/] (self: {st.get('name')} {st.get('session_id', '')[:8]})"]
                for p in peers:
                    tag = " [dim](self)[/]" if p.get("is_self") else ""
                    lines.append(f"  • [bold]{p['repo']}[/] [{p.get('kind', 'agent')}] {p['session_id'][:8]}{tag}")
                self.call_from_thread(self._log, "\n".join(lines))
            except Exception as exc:
                self.call_from_thread(self._log, f"[red]Mesh error: {exc}[/]")

        threading.Thread(target=_run, daemon=True).start()

    def _mesh_send(self, to: str, content: str) -> None:
        def _run() -> None:
            try:
                res = _http_json("POST", f"{self.daemon_url}/api/mesh", {"to": to, "content": content}, timeout=4.0)
                self.call_from_thread(
                    self._log,
                    f"[green]Mesh sent #{res.get('message_id')} → {res.get('recipient_repo')} ({res.get('recipient_session_id', '')[:8]})[/]",
                )
            except Exception as exc:
                self.call_from_thread(self._log, f"[red]Mesh send failed: {exc}[/]")

        threading.Thread(target=_run, daemon=True).start()

    def action_open_models(self) -> None:
        def _on_pick(model_id: str | None) -> None:
            if model_id:
                self.cfg["llm_model"] = model_id
                self.cfg["mode"] = "llm"
                self._apply_cortex(save=True)
            self.query_one("#chatInput", Input).focus()

        modal = ModelPickerModal(
            models_url=self.cfg.get("models_url", ""),
            token_cmd=self.cfg.get("token_cmd", ""),
            cached_models=self._cached_models,
        )
        self.push_screen(modal, _on_pick)

    def action_open_login(self) -> None:
        def _on_done(result: dict[str, str] | None) -> None:
            if result:
                run_gh = bool(result.pop("run_gh_login", ""))
                self.cfg.update(result)
                self._save_cfg()
                if run_gh:
                    self._run_gh_login(self.cfg.get("host") or "github.com")
                else:
                    self._apply_cortex(save=True)
            self.query_one("#chatInput", Input).focus()

        self.push_screen(LoginModal(self.cfg), _on_done)

    def _run_gh_login(self, host: str) -> None:
        with self.suspend():
            subprocess.run(["gh", "auth", "login", "-h", host, "-w"], check=False)
        if host != "github.com":
            self.cfg.update(
                {
                    "provider": "ghe",
                    "host": host,
                    "chat_url": f"https://copilot-api.{host}/chat/completions",
                    "models_url": f"https://copilot-api.{host}/models",
                    "token_cmd": f"gh auth token -h {host}",
                }
            )
        self._apply_cortex(save=True)
        self._log(f"[green]Logged in ({host}).[/] Run /models to choose a model.")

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

    def _send_chat(self, text: str) -> None:
        self._log("[dim]… thinking & vocalizing …[/]")

        def _worker() -> None:
            try:
                client = DaemonClient(base_url=self.daemon_url, timeout_s=30.0)
                client._request("POST", "/api/chat", {"text": text})
                self.call_from_thread(self._poll_daemon)
            except Exception as exc:
                self.call_from_thread(self._log, f"[red]Chat error:[/] {exc}")

        threading.Thread(target=_worker, name="lv-tui-chat", daemon=True).start()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Interactive chat-first TUI for latent-voice-live")
    parser.add_argument(
        "--url",
        default=os.environ.get("LATENT_VOICE_URL", DEFAULT_DAEMON_URL),
        help=f"Base URL of running latent-voice-live daemon (default: {DEFAULT_DAEMON_URL})",
    )
    args = parser.parse_args(argv)
    LatentVoiceTUI(daemon_url=args.url).run()


if __name__ == "__main__":  # pragma: no cover
    main()
