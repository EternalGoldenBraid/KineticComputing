"""Sensing panel (WP7.23): a Textual terminal UI, a separate process from the app. Numbers only; no camera frames.

    uv run kinetic --preset hand --camera rgb,ir --telemetry      # the app
    uv run --group tui kinetic-tui                                # this panel, in another terminal or tmux pane

Shows per camera fps, share of frames with a new detection (the IR strobe), confidence and brightness; the dominant camera and the
joint-fusion shares; the online-mapping state. Controls send the app's own `:` commands: source, cameras (a multiselect of up to
two), and the camera trust."""

import argparse
import time
from collections import deque

from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Header, SelectionList, Static

from .telemetry import PORT, TelemetryClient

SOURCES = ("hand", "pose", "face")
HISTORY = 60  # samples of share history (about 6 s at the redraw rate)
STALE = 1.5  # s without a new telemetry message before the panel says the app is gone
TICKS = "▁▂▃▄▅▆▇█"


def spark(xs) -> str:
    return "".join(TICKS[round(max(0.0, min(1.0, x)) * (len(TICKS) - 1))] for x in xs)


def bar(x: float, width: int = 12) -> str:
    n = round(max(0.0, min(1.0, x)) * width)
    return "█" * n + "·" * (width - n)


def render_cameras(t: dict) -> Text:
    out = Text()
    out.append(f"source {t.get('source', '?')}   app {t.get('fps', 0):.0f} fps\n\n", style="bold")
    out.append("camera      fps   new det.        conf   bright\n", style="dim")
    for c in t.get("cams", []):
        dark = c["mean"] < 0.08
        out.append(f"{c['name']:<10} {c['fps']:>4.0f}   {bar(c['new'], 8)} {c['new']:>4.0%}   {c['conf']:>4.2f}   ")
        out.append(f"{c['mean']:>4.2f}" + (" dark" if dark else ""), style="red" if dark else "")
        out.append("" if c["seen"] else "   no hand", style="yellow")
        out.append("\n")
    if not t.get("cams"):
        out.append("(this source has no per-camera statistics)\n", style="dim")
    return out


def render_fusion(t: dict, hist: dict | None = None) -> Text:
    out = Text()
    share = t.get("share", {})
    if not share:
        out.append("fusion: one camera or no hand yet\n", style="dim")
        return out
    out.append(f"dominant {t.get('dominant') or '-'}   trust {t.get('trust', 0.5):.2f}  (0 = {next(iter(share))}, 1 = {list(share)[-1]})\n")
    for name, v in share.items():
        out.append(f"  {name:<10}{bar(v, 16)} {v:>4.0%}")
        out.append(f"  {spark(hist[name])}\n" if hist and hist.get(name) else "\n", style="dim")
    out.append(f"mapping {t.get('mapping', '-')}  {t.get('map_status', '')}\n", style="green" if t.get("mapping") == "converged" else "yellow")
    return out


def render_sync(t: dict) -> Text:
    out = Text()
    run, rep = t.get("sync"), t.get("sync_report")
    if run:
        out.append(run + "\n", style="yellow")
    elif rep:
        offs = "  ".join(f"{k} {1000 * v:+.1f} ms" for k, v in rep.get("offset_s", {}).items())
        lat = "  ".join(f"{k} {1000 * v:.0f} ms" for k, v in rep.get("av_latency_s", {}).items())
        out.append(f"last sync: offsets {offs}\n", style="green")
        out.append(f"           video behind audio {lat or '-'}\n", style="dim")
    else:
        out.append("sync: not run (press s, then clap three times)\n", style="dim")
    cal = t.get("calib")
    if cal:
        out.append(cal["status"] + "\n", style="yellow")
    elif t.get("calib_result"):
        out.append(t["calib_result"] + "\n", style="green" if "DISAGREE" not in t["calib_result"] else "red")
    if t.get("mapping") not in (None, "none"):
        out.append(f"camera time offset {t.get('offset_ms', 0.0):+.1f} ms\n", style="dim")
    return out


class Sensing(App):
    TITLE = "Kinetic sensing"
    CSS = "#left { width: 56; } #cams, #fusion, #sync, #msg { border: round $primary 50%; padding: 0 1; } #msg { height: 3; } SelectionList { height: auto; max-height: 8; border: round $primary 50%; }"
    BINDINGS = [("q", "quit", "quit"), ("1", "source('hand')", "hand"), ("2", "source('pose')", "pose"), ("3", "source('face')", "face"),
                ("minus", "blend(-0.05)", "trust -"), ("equals_sign", "blend(0.05)", "trust +"), ("f", "fusion", "fusion view"), ("c", "cmd('recal')", "recalibrate"), ("s", "cmd('sync')", "sync (clap 3x)"), ("S", "cmd('sync cancel')", "cancel sync"), ("k", "cmd('calib')", "calibration check"), ("K", "cmd('calib cancel')", "cancel calib")]

    def __init__(self, port: int = PORT):
        super().__init__()
        self.port, self.client, self.devices, self.known = port, None, (), []
        self.blend, self.fusion_on = 0.5, False
        self.hist: dict[str, deque] = {}
        self.last_drawn = None
        self.last_msg, self.last_seen = None, 0.0

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            with Vertical(id="left"):
                yield Static(id="cams")
                yield Static(id="fusion")
                yield Static(id="sync")
                yield Static("", id="msg")
            with Vertical():
                yield Static("cameras (space toggles, at most two)", classes="dim")
                yield SelectionList[str](id="devices")
        yield Footer()

    def on_mount(self) -> None:
        try:
            self.client = TelemetryClient(self.port)
        except OSError:
            self.query_one("#msg", Static).update(f"no app on port {self.port}: start it with --telemetry")
        self.set_interval(0.1, self.refresh_view)  # redraw throttled to 10 Hz

    def refresh_view(self) -> None:
        msg = self.client.poll() if self.client else None
        now = time.monotonic()
        if msg is not None and msg is not self.last_msg:  # a new message object: the app is alive
            self.last_msg, self.last_seen = msg, now
        if not msg or now - self.last_seen > STALE:
            if self.client:
                self.query_one("#msg", Static).update("no app: telemetry is not arriving (start it with --telemetry)")
            return
        if msg is self.last_drawn:
            return
        self.last_drawn = msg
        t = msg["telemetry"]
        for n, v in t.get("share", {}).items():
            self.hist.setdefault(n, deque(maxlen=HISTORY)).append(v)
        self.blend, self.fusion_on, self.known = t.get("trust", self.blend), t.get("fusion", False), t.get("cams_selected", [])
        self.query_one("#cams", Static).update(render_cameras(t))
        self.query_one("#fusion", Static).update(render_fusion(t, self.hist))
        self.query_one("#sync", Static).update(render_sync(t))
        if msg.get("reply"):
            self.query_one("#msg", Static).update(msg["reply"])
        devs = tuple(t.get("devices", ()))
        lst = self.query_one("#devices", SelectionList)  # rebuilt only when the app's devices or cameras changed, so the user's ticks survive
        if devs != self.devices or t.get("generation") != getattr(self, "gen", None):
            self.devices, self.gen = devs, t.get("generation")
            lst.clear_options()
            lst.add_options([(d, d, d in t.get("cams_selected", [])) for d in devs])

    def on_selection_list_selected_changed(self, event) -> None:
        picked = list(event.selection_list.selected)
        if not self.client or not picked or set(picked) == set(self.known):  # events from our own sync are not user choices
            return
        self.client.send("cameras " + ",".join(d.split(":")[0] for d in picked[:2]))

    def action_source(self, name: str) -> None:
        self.action_cmd(f"source {name}")

    def action_blend(self, d: float) -> None:
        self.blend = max(0.0, min(1.0, round(self.blend + d, 2)))
        self.action_cmd(f"blend {self.blend}")

    def action_fusion(self) -> None:
        self.action_cmd(f"fusion {'off' if self.fusion_on else 'on'}")

    def action_cmd(self, text: str) -> None:
        if self.client:
            self.client.send(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Kinetic sensing panel (needs the app running with --telemetry)")
    ap.add_argument("--port", type=int, default=PORT)
    Sensing(ap.parse_args(argv).port).run()


if __name__ == "__main__":
    main()
