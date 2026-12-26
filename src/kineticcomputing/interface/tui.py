"""Sensing panel (WP7.23): a Textual terminal UI, a separate process from the app. Numbers only; no camera frames.

    uv run kinetic --preset hand --camera rgb,ir --telemetry      # the app
    uv run --group tui kinetic-tui                                # this panel, in another terminal or tmux pane

Shows per camera fps, share of frames with a new detection (the IR strobe), confidence and brightness; the dominant camera and the
joint-fusion shares; the online-mapping state. Controls send the app's own `:` commands: source, cameras (a multiselect of up to
two), and the camera trust."""

import argparse

from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Header, SelectionList, Static

from .telemetry import PORT, TelemetryClient

SOURCES = ("hand", "pose", "face")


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


def render_fusion(t: dict) -> Text:
    out = Text()
    share = t.get("share", {})
    if not share:
        out.append("fusion: one camera or no hand yet\n", style="dim")
        return out
    out.append(f"dominant {t.get('dominant') or '-'}   trust {t.get('trust', 0.5):.2f}  (0 = {next(iter(share))}, 1 = {list(share)[-1]})\n")
    for name, v in share.items():
        out.append(f"  {name:<10}{bar(v, 16)} {v:>4.0%}\n")
    out.append(f"mapping {t.get('mapping', '-')}  {t.get('map_status', '')}\n", style="green" if t.get("mapping") == "converged" else "yellow")
    return out


class Sensing(App):
    TITLE = "Kinetic sensing"
    CSS = "#left { width: 56; } #cams, #fusion, #msg { border: round $primary 50%; padding: 0 1; } #msg { height: 3; } SelectionList { height: auto; max-height: 8; border: round $primary 50%; }"
    BINDINGS = [("q", "quit", "quit"), ("1", "source('hand')", "hand"), ("2", "source('pose')", "pose"), ("3", "source('face')", "face"),
                ("minus", "blend(-0.05)", "trust -"), ("equals_sign", "blend(0.05)", "trust +"), ("f", "fusion", "fusion view"), ("c", "cmd('recal')", "recalibrate")]

    def __init__(self, port: int = PORT):
        super().__init__()
        self.port, self.client, self.devices, self.known = port, None, (), []
        self.blend, self.fusion_on = 0.5, False

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            with Vertical(id="left"):
                yield Static(id="cams")
                yield Static(id="fusion")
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
        self.set_interval(0.2, self.refresh_view)  # redraw at about the telemetry rate

    def refresh_view(self) -> None:
        msg = self.client.poll() if self.client else None
        if not msg:
            return
        t = msg["telemetry"]
        self.blend, self.fusion_on, self.known = t.get("trust", self.blend), t.get("fusion", False), t.get("cams_selected", [])
        self.query_one("#cams", Static).update(render_cameras(t))
        self.query_one("#fusion", Static).update(render_fusion(t))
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
