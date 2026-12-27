"""AudioViz-style Textual TUI for Kinetic Sonify (Phase 2).

Run either directly:
    kinetic-sonify-tui --synthetic
    kinetic-sonify --tui --camera 0

Controls (AudioViz-TUI conventions):
    Tab / Shift+Tab   switch control tab (pitch, diffusion, voices, source)
    j / k or Up/Down  select control row
    h / l or - / +    adjust selected control (Left/Right also work)
    Enter             toggle / cycle selected control
    Space             mute / unmute audio
    P                 pause / play graph diffusion
    q                 quit
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from rich.color import Color
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from kineticcomputing.interface.graph import SKELETONS
from kineticcomputing.sonify.app import (
    AudioEngine,
    SonifyController,
    SyntheticPoseSource,
    _open_source,
    _print_devices,
)
from kineticcomputing.sonify.kinematics import (
    GRAPH_NAMES,
    GRAPH_VOICE_PRESETS,
    SPECTRAL_PRESETS,
    PitchConfig,
)
from kineticcomputing.sonify.synth import TIMBRE_MODES, list_output_devices

TABS: tuple[tuple[str, str], ...] = (
    ("pitch", "Pitch"),
    ("diffusion", "Diffusion"),
    ("voices", "Voices"),
    ("source", "Band"),
    ("outputs", "Outputs"),
)

_HEAT_STOPS = np.array(
    [
        [10, 14, 16],
        [45, 16, 78],
        [165, 38, 76],
        [242, 145, 42],
        [255, 244, 196],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class Control:
    """Bounded parameter row modeled on AudioViz's `audioviz.tui.mixer.Control`."""

    name: str
    category: str
    low: float
    high: float
    get: Callable[[Any], Any]
    set: Callable[[Any, Any], None]
    log: bool = False
    toggle: bool = False
    choices: Callable[[Any], tuple[Any, ...]] | tuple[Any, ...] | None = None
    step: float | None = None
    description: str = ""

    def _choices(self, target: Any) -> tuple[Any, ...] | None:
        if callable(self.choices):
            return tuple(self.choices(target))
        return self.choices

    def position(self, target: Any) -> float:
        choices = self._choices(target)
        val = self.get(target)
        if choices:
            idx = choices.index(val) if val in choices else 0
            return idx / max(len(choices) - 1, 1)
        if self.toggle:
            return 1.0 if val else 0.0
        v = float(val)
        if self.log:
            lo = math.log10(max(self.low, 1e-6))
            hi = math.log10(max(self.high, 1e-6))
            vv = math.log10(max(v, max(self.low, 1e-6)))
            return min(max((vv - lo) / max(hi - lo, 1e-9), 0.0), 1.0)
        return min(max((v - self.low) / max(self.high - self.low, 1e-9), 0.0), 1.0)

    def nudge(self, target: Any, direction: int) -> None:
        step_dir = 1 if direction > 0 else -1
        choices = self._choices(target)
        if choices:
            val = self.get(target)
            idx = choices.index(val) if val in choices else 0
            next_idx = (idx + step_dir) % len(choices)
            self.set(target, choices[next_idx])
            return
        if self.toggle:
            cur = bool(self.get(target))
            self.set(target, not cur if direction == 0 else (direction > 0))
            return
        if self.step is not None:
            v = round(float(self.get(target)) + step_dir * self.step, 4)
            self.set(target, min(max(v, self.low), self.high))
            return
        pos = min(max(self.position(target) + step_dir / 32.0, 0.0), 1.0)
        if self.log:
            lo = math.log10(max(self.low, 1e-6))
            hi = math.log10(max(self.high, 1e-6))
            self.set(target, round(10 ** (lo + pos * (hi - lo)), 2))
        else:
            self.set(target, round(self.low + pos * (self.high - self.low), 3))

    def format(self, target: Any) -> str:
        val = self.get(target)
        choices = self._choices(target)
        if choices:
            return str(val)
        if self.toggle:
            return "on" if val else "off"
        return f"{float(val):.3g}"


def _set_spectral_preset(ctrl: SonifyController, name: str) -> None:
    if name in SPECTRAL_PRESETS:
        ctrl.spectral_preset = name
        ctrl.pitch_cfg.f_min, ctrl.pitch_cfg.f_max = SPECTRAL_PRESETS[name]


def _set_voice_preset(ctrl: SonifyController, name: str) -> None:
    presets = GRAPH_VOICE_PRESETS[ctrl.graph]
    if name in presets:
        ctrl.voice_preset = name


def _set_diffusivity(ctrl: SonifyController, val: float) -> None:
    ctrl.diffuser.diffusivity = round(float(np.clip(val, 0.0, 2.5)), 2)
    if ctrl.diffuser.diffusivity == 0.0:
        ctrl.diffuser.reset()


def build_sonify_controls() -> tuple[Control, ...]:
    """All adjustable parameters of `SonifyController`, grouped into tabs."""
    return (
        # --- Pitch & Space ---
        Control(
            "timbre",
            "pitch",
            0,
            0,
            lambda c: c.bank.timbre,
            lambda c, v: setattr(c.bank, "timbre", v),
            choices=TIMBRE_MODES,
            description="Synthesis voice: pure sine, bowed cello string, or cello modal IR.",
        ),
        Control(
            "pitch mode",
            "pitch",
            0,
            0,
            lambda c: c.pitch_cfg.mode,
            lambda c, v: setattr(c.pitch_cfg, "mode", v),
            choices=("continuous", "edo", "harmonic"),
            description="Continuous glide, equal-division octave (EDO), or harmonic series.",
        ),
        Control(
            "edo steps",
            "pitch",
            2,
            36,
            lambda c: c.pitch_cfg.edo_steps,
            lambda c, v: setattr(c.pitch_cfg, "edo_steps", int(round(v))),
            step=1,
            description="Number of equal steps per octave in EDO mode.",
        ),
        Control(
            "quant strength",
            "pitch",
            0.0,
            1.0,
            lambda c: c.pitch_cfg.quant_strength,
            lambda c, v: setattr(c.pitch_cfg, "quant_strength", round(float(v), 2)),
            step=0.05,
            description="0 = continuous pitch, 1 = hard snap to EDO / harmonic grid.",
        ),
        Control(
            "height anchor",
            "pitch",
            0.0,
            1.0,
            lambda c: c.pitch_cfg.height_anchor,
            lambda c, v: setattr(c.pitch_cfg, "height_anchor", round(float(v), 2)),
            step=0.05,
            description="How strongly each node's 3D height centers its spectral window (reduces mud).",
        ),
        Control(
            "node span (oct)",
            "pitch",
            0.2,
            3.0,
            lambda c: c.pitch_cfg.node_span_oct,
            lambda c, v: setattr(c.pitch_cfg, "node_span_oct", round(float(v), 2)),
            step=0.05,
            description="Per-node frequency bandwidth in octaves around its height center.",
        ),
        Control(
            "gravity bias",
            "pitch",
            0.0,
            1.0,
            lambda c: c.pitch_cfg.gravity_bias,
            lambda c, v: setattr(c.pitch_cfg, "gravity_bias", round(float(v), 2)),
            step=0.05,
            description="Upward acceleration (against gravity) lifts pitch & injection; descent lowers it.",
        ),
        # --- Diffusion ---
        Control(
            "diffusivity D",
            "diffusion",
            0.0,
            2.5,
            lambda c: c.diffuser.diffusivity,
            _set_diffusivity,
            step=0.05,
            description="Graph Laplacian flow speed (0 = Phase 1 independent voices).",
        ),
        Control(
            "diffusion play",
            "diffusion",
            0,
            1,
            lambda c: not c.diffuser.paused,
            lambda c, v: setattr(c.diffuser, "paused", not bool(v)),
            toggle=True,
            description="Play or pause energy diffusion across the skeleton (hotkey: P).",
        ),
        Control(
            "gravity beta",
            "diffusion",
            -3.0,
            4.0,
            lambda c: c.diffuser.gravity_beta,
            lambda c, v: setattr(c.diffuser, "gravity_beta", round(float(v), 2)),
            step=0.1,
            description="Directed gravity drift: >0 cascades downward from hands to feet.",
        ),
        Control(
            "energy decay",
            "diffusion",
            0.05,
            2.0,
            lambda c: c.diffuser.decay,
            lambda c, v: setattr(c.diffuser, "decay", round(float(v), 2)),
            step=0.05,
            description="Dissipation rate of diffused node energy during stillness.",
        ),
        Control(
            "reverb decay",
            "diffusion",
            0.0,
            0.9,
            lambda c: c.bank.reverb_decay,
            lambda c, v: setattr(c.bank, "reverb_decay", round(float(v), 2)),
            step=0.05,
            description="Acoustic reverb tail length.",
        ),
        # --- Graph & Voices ---
        Control(
            "graph",
            "voices",
            0,
            0,
            lambda c: c.graph,
            lambda c, v: c.set_graph(v),
            choices=GRAPH_NAMES,
            description="Active kinematic graph (full body, hand, or face).",
        ),
        Control(
            "voice preset",
            "voices",
            0,
            0,
            lambda c: c.voice_preset,
            _set_voice_preset,
            choices=lambda c: tuple(GRAPH_VOICE_PRESETS[c.graph].keys()),
            description="Subset of nodes routed to audio oscillators.",
        ),
        Control(
            "max people",
            "voices",
            1,
            4,
            lambda c: c.max_people,
            lambda c, v: c.set_max_people(int(round(v))),
            step=1,
            description="Maximum simultaneous people/graphs tracked in view (1..4).",
        ),
        Control(
            "mute",
            "voices",
            0,
            1,
            lambda c: c.muted,
            lambda c, v: setattr(c, "muted", bool(v)),
            toggle=True,
            description="Mute or unmute all audio output (hotkey: Space).",
        ),
        # --- Band & Source ---
        Control(
            "spectral band",
            "source",
            0,
            0,
            lambda c: c.spectral_preset,
            _set_spectral_preset,
            choices=tuple(SPECTRAL_PRESETS.keys()),
            description="Global frequency range preset (mid, bass, sub-wide, wide).",
        ),
        Control(
            "f_min (Hz)",
            "source",
            5.0,
            440.0,
            lambda c: c.pitch_cfg.f_min,
            lambda c, v: setattr(c.pitch_cfg, "f_min", round(min(float(v), c.pitch_cfg.f_max - 10.0), 1)),
            log=True,
            description="Lowest global frequency (assigned to lowest spatial height).",
        ),
        Control(
            "f_max (Hz)",
            "source",
            220.0,
            4000.0,
            lambda c: c.pitch_cfg.f_max,
            lambda c, v: setattr(c.pitch_cfg, "f_max", round(max(float(v), c.pitch_cfg.f_min + 20.0), 1)),
            log=True,
            description="Highest global frequency (assigned to highest spatial height).",
        ),
    )


class HalfBlockImage:
    """Rich renderable: packs 2 RGB pixel rows per terminal cell using `▀`."""

    def __init__(self, rgb: np.ndarray) -> None:
        self.rgb = np.asarray(rgb, dtype=np.uint8)

    def __rich_console__(self, console, options):
        h, w, _ = self.rgb.shape
        if h % 2 == 1:
            pad = np.zeros((1, w, 3), dtype=np.uint8)
            img = np.concatenate([self.rgb, pad], axis=0)
        else:
            img = self.rgb
        top = img[0::2]
        bot = img[1::2]
        rows = top.shape[0]
        for r in range(rows):
            t_row = top[r]
            b_row = bot[r]
            for c in range(w):
                tr, tg, tb = int(t_row[c, 0]), int(t_row[c, 1]), int(t_row[c, 2])
                br, bg, bb = int(b_row[c, 0]), int(b_row[c, 1]), int(b_row[c, 2])
                yield Segment(
                    "▀",
                    Style(color=Color.from_rgb(tr, tg, tb), bgcolor=Color.from_rgb(br, bg, bb)),
                )
            yield Segment.line()


def _heat_to_rgb(unit: np.ndarray) -> np.ndarray:
    pos = np.clip(unit, 0.0, 1.0) * (len(_HEAT_STOPS) - 1)
    lo = np.minimum(pos.astype(int), len(_HEAT_STOPS) - 2)
    frac = (pos - lo)[..., None]
    return (_HEAT_STOPS[lo] * (1.0 - frac) + _HEAT_STOPS[lo + 1] * frac).astype(np.uint8)


def _draw_line(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    h, w, _ = img.shape
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.round(np.linspace(x0, x1, steps + 1)).astype(int)
    ys = np.round(np.linspace(y0, y1, steps + 1)).astype(int)
    valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    img[ys[valid], xs[valid]] = color


def _draw_disk(img: np.ndarray, cx: int, cy: int, rad: int, color: tuple[int, int, int]) -> None:
    h, w, _ = img.shape
    y_lo, y_hi = max(0, cy - rad), min(h, cy + rad + 1)
    x_lo, x_hi = max(0, cx - rad), min(w, cx + rad + 1)
    if y_lo >= y_hi or x_lo >= x_hi:
        return
    yy, xx = np.ogrid[y_lo:y_hi, x_lo:x_hi]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= rad * rad
    img[y_lo:y_hi, x_lo:x_hi][mask] = color


def render_pose_rgb(
    X: np.ndarray,
    ok: np.ndarray,
    gains: np.ndarray,
    edges: tuple[tuple[int, int], ...],
    rows: int,
    cols: int,
) -> np.ndarray:
    """Render skeleton + glowing node energy into an RGB buffer of shape `(rows, cols, 3)`."""
    img = np.full((rows, cols, 3), (12, 18, 20), dtype=np.uint8)
    # Subtle ground line and vertical center axis
    img[rows - 2, :] = (28, 38, 40)
    img[:, cols // 2] = (20, 28, 30)

    def to_px(pt: np.ndarray) -> tuple[int, int]:
        px = int(round((0.5 + 0.42 * float(pt[0])) * (cols - 1)))
        py = int(round((0.52 - 0.44 * float(pt[1])) * (rows - 1)))
        return px, py

    for i, j in edges:
        if i < len(ok) and j < len(ok) and ok[i] and ok[j]:
            x0, y0 = to_px(X[i])
            x1, y1 = to_px(X[j])
            e_edge = 0.5 * (float(gains[i]) + float(gains[j]))
            col = (
                int(65 + 175 * e_edge),
                int(105 + 85 * e_edge),
                int(95 - 35 * e_edge),
            )
            _draw_line(img, x0, y0, x1, y1, col)

    for i in range(len(ok)):
        if not ok[i]:
            continue
        px, py = to_px(X[i])
        g = float(np.clip(gains[i], 0.0, 1.0))
        rad = 2 if g > 0.35 else 1
        col = (
            int(80 + 175 * g),
            int(150 + 60 * g),
            int(120 - 60 * g),
        )
        _draw_disk(img, px, py, rad, col)
    return img


class SonifyTUI(App):
    """AudioViz-inspired Textual TUI for Kinetic Sonify."""

    TITLE = "Kinetic Sonify — TUI"
    CSS = """
    Screen {
        background: #0d1214;
        color: #d8e2dc;
    }
    #main {
        height: 1fr;
    }
    #left-col {
        width: 1fr;
        height: 1fr;
    }
    #right-col {
        width: 56;
        height: 1fr;
    }
    .tile {
        border: round #2e5d6b;
        padding: 0 1;
        margin: 0;
        background: #10171a;
    }
    #pose-tile {
        height: 3fr;
        border-title-color: #7cc4d9;
    }
    #spec-tile {
        height: 2fr;
        border-title-color: #e8a849;
    }
    #controls-tile {
        height: 3fr;
        border: round #d99b38;
        border-title-color: #f0b857;
    }
    #voices-tile {
        height: 2fr;
        border-title-color: #82c49b;
    }
    #status-bar {
        height: 1;
        background: #183440;
        color: #e8f1f2;
        padding: 0 1;
    }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("tab", "next_tab", "Next tab", priority=True),
        Binding("shift+tab", "prev_tab", "Prev tab", priority=True),
        Binding("j,down", "row_down", "Next control", show=False),
        Binding("k,up", "row_up", "Prev control", show=False),
        Binding("l,right,plus,equals_sign", "nudge_up", "Increase", show=False),
        Binding("h,left,minus", "nudge_down", "Decrease", show=False),
        Binding("enter", "activate_row", "Toggle/Cycle", show=False),
        Binding("space", "toggle_mute", "Mute"),
        Binding("p", "toggle_pause", "Pause diffusion"),
        Binding("1", "select_tab(0)", show=False),
        Binding("2", "select_tab(1)", show=False),
        Binding("3", "select_tab(2)", show=False),
        Binding("4", "select_tab(3)", show=False),
        Binding("5", "select_tab(4)", show=False),
    ]

    def __init__(
        self,
        *,
        synthetic: bool = True,
        camera: int = 0,
        graph: str = "mp_pose33",
        timbre: str = "sine",
        diffusivity: float = 0.4,
        gravity_beta: float = 1.5,
        gravity_bias: float = 0.6,
        height_anchor: float = 0.8,
        max_people: int = 1,
        no_audio: bool = False,
        audio_device: int | str | None = None,
    ) -> None:
        super().__init__()
        self.use_synthetic = synthetic
        self.camera_index = camera
        self.no_audio = no_audio
        self.audio_device = audio_device
        self.selected_audio_devices: list[int | None] = [audio_device] if audio_device is not None else [None]
        self._available_outputs: list[tuple[int | None, str]] = [(None, "default output")] + [
            (idx, f"[{idx}] {name}") for idx, name, _sr in list_output_devices()
        ]

        pitch_cfg = PitchConfig(
            gravity_bias=float(np.clip(gravity_bias, 0.0, 1.0)),
            height_anchor=float(np.clip(height_anchor, 0.0, 1.0)),
        )
        self.ctrl = SonifyController(
            pitch_cfg=pitch_cfg,
            graph=graph,
            timbre=timbre,
            diffusivity=diffusivity,
            diffusion_beta=gravity_beta,
            max_people=max(1, min(4, int(max_people))),
        )
        self.controls = build_sonify_controls() + self._build_output_controls()
        self.tab_idx = 0
        self.row_idx = 0

        self.source: Any = SyntheticPoseSource(graph=graph, max_people=self.ctrl.max_people)
        self.audio_engine: AudioEngine | None = None
        self.source_label = "synthetic"
        self.audio_label = "no-audio"
        self._t0 = time.monotonic()
        n_tot = self.ctrl.skeleton.n
        self._last_X = np.zeros((n_tot, 3), dtype=np.float64)
        self._last_ok = np.zeros(n_tot, dtype=bool)
        self._last_freqs = np.zeros(n_tot, dtype=np.float64)
        self._last_gains = np.zeros(n_tot, dtype=np.float64)

        self._spec_bins = 28
        self._spec_cols = 56
        self._spec = np.zeros((self._spec_bins, self._spec_cols), dtype=np.float32)

    def compose(self) -> ComposeResult:
        with Horizontal(id="main"):
            with Vertical(id="left-col"):
                pose_w = Static(id="pose-tile", classes="tile")
                pose_w.border_title = "pose graph"
                yield pose_w
                spec_w = Static(id="spec-tile", classes="tile")
                spec_w.border_title = "spectrogram (30 Hz – 4 kHz)"
                yield spec_w
            with Vertical(id="right-col"):
                ctrl_w = Static(id="controls-tile", classes="tile")
                ctrl_w.border_title = "controls"
                yield ctrl_w
                vox_w = Static(id="voices-tile", classes="tile")
                vox_w.border_title = "active voices"
                yield vox_w
        yield Static(id="status-bar")

    def _build_output_controls(self) -> tuple[Control, ...]:
        """Multi-select toggle controls for simultaneous audio output devices."""
        out: list[Control] = []
        for dev_id, label in self._available_outputs[:10]:
            short = label[:16]

            def _get(_c, d=dev_id) -> bool:
                return d in self.selected_audio_devices

            def _set(_c, v, d=dev_id) -> None:
                self.toggle_audio_device(d, bool(v))

            out.append(
                Control(
                    short,
                    "outputs",
                    0,
                    1,
                    _get,
                    _set,
                    toggle=True,
                    description=f"Toggle audio output: {label} (multiple devices play simultaneously).",
                )
            )
        return tuple(out)

    def toggle_audio_device(self, dev_id: int | None, enabled: bool) -> None:
        if enabled and dev_id not in self.selected_audio_devices:
            self.selected_audio_devices.append(dev_id)
        elif not enabled and dev_id in self.selected_audio_devices:
            self.selected_audio_devices.remove(dev_id)
        if self.audio_engine is not None and not self.no_audio:
            ok = self.audio_engine.set_devices(self.selected_audio_devices)
            self.audio_label = f"audio:{self.audio_engine.device_name}" if ok else "audio:off"

    def on_mount(self) -> None:
        if not self.use_synthetic:
            self.source = _open_source(
                synthetic=False, camera=self.camera_index, graph=self.ctrl.graph, max_people=self.ctrl.max_people
            )
            self.source_label = (
                "synthetic" if isinstance(self.source, SyntheticPoseSource) else f"cam:{self.camera_index}"
            )
        if not self.no_audio:
            self.audio_engine = AudioEngine(self.ctrl.bank, devices=self.selected_audio_devices)
            ok = bool(self.audio_engine.start())
            self.audio_label = f"audio:{self.audio_engine.device_name}" if ok else "audio:off"
        self._tick_timer = self.set_interval(1.0 / 20.0, self._tick)
        self._render_all()

    def on_unmount(self) -> None:
        if getattr(self, "_tick_timer", None) is not None:
            self._tick_timer.stop()
        if self.audio_engine is not None:
            self.audio_engine.stop()
        if hasattr(self.source, "close"):
            try:
                self.source.close()
            except Exception:
                pass

    def _active_tab_controls(self) -> list[Control]:
        cat = TABS[self.tab_idx][0]
        return [c for c in self.controls if c.category == cat]

    def _sync_source_graph(self) -> None:
        if getattr(self.source, "graph", None) != self.ctrl.graph:
            if isinstance(self.source, SyntheticPoseSource):
                self.source = SyntheticPoseSource(graph=self.ctrl.graph, max_people=self.ctrl.max_people)
            elif hasattr(self.source, "set_graph"):
                self.source.set_graph(self.ctrl.graph)
        if getattr(self.source, "max_people", 1) != self.ctrl.max_people:
            if hasattr(self.source, "set_max_people"):
                self.source.set_max_people(self.ctrl.max_people)
            if self.audio_engine is not None:
                self.audio_engine.bank = self.ctrl.bank

    def _tick(self) -> None:
        self._sync_source_graph()
        t = time.monotonic() - self._t0
        if isinstance(self.source, SyntheticPoseSource):
            X, ok = self.source.sample(t)
        else:
            res = self.source.read()
            if res is None:
                return
            X, ok = res[0], res[1]

        state, freqs, gains = self.ctrl.step(t, X, ok)
        self._last_X = state.x
        self._last_ok = state.ok
        self._last_freqs = freqs
        self._last_gains = gains

        # Update scrolling log-frequency spectrogram column
        col = np.zeros(self._spec_bins, dtype=np.float32)
        f_lo, f_hi = 30.0, 4000.0
        log_lo, log_hi = math.log2(f_lo), math.log2(f_hi)
        for f, g in zip(freqs, gains):
            if g <= 0.01 or f <= 1.0:
                continue
            pos = (math.log2(max(float(f), f_lo)) - log_lo) / (log_hi - log_lo)
            idx = int(round((1.0 - np.clip(pos, 0.0, 1.0)) * (self._spec_bins - 1)))
            col[idx] = max(col[idx], float(g))
            if idx > 0:
                col[idx - 1] = max(col[idx - 1], 0.45 * float(g))
            if idx + 1 < self._spec_bins:
                col[idx + 1] = max(col[idx + 1], 0.45 * float(g))
        self._spec = np.roll(self._spec, -1, axis=1)
        self._spec[:, -1] = col
        self._render_all()

    def _render_controls(self) -> Text:
        out = Text()
        for i, (_, title) in enumerate(TABS):
            if i == self.tab_idx:
                out.append(f" {title} ", style="bold black on #f0b857")
            else:
                out.append(f" {title} ", style="dim")
            out.append(" ")
        out.append("\n\n")

        rows = self._active_tab_controls()
        self.row_idx = min(self.row_idx, max(0, len(rows) - 1))
        bar_w = 14
        for idx, c in enumerate(rows):
            sel = idx == self.row_idx
            marker = "▸ " if sel else "  "
            name_style = "bold #f0b857" if sel else "#c8d6d0"
            pos = c.position(self.ctrl)
            filled = round(pos * bar_w)
            bar_str = "█" * filled + "─" * (bar_w - filled)
            val_str = c.format(self.ctrl)
            out.append(marker, style="bold #f0b857" if sel else "dim")
            out.append(f"{c.name:<16}", style=name_style)
            out.append(f" {bar_str} ", style="#7cc4d9" if sel else "#4b6b75")
            out.append(f" {val_str}\n", style="bold white" if sel else "#d8e2dc")

        if rows:
            out.append("\n")
            out.append(rows[self.row_idx].description, style="italic #8fa3a8")
        return out

    def _render_voices(self) -> Text:
        skel = self.ctrl.skeleton
        pairs = [
            (float(self._last_freqs[i]), float(self._last_gains[i]), skel.names[i])
            for i in range(min(len(self._last_gains), skel.n))
            if self._last_gains[i] > 0.02
        ]
        pairs.sort(key=lambda item: item[0], reverse=True)
        out = Text()
        if not pairs:
            out.append("silent (move or wait for lift)\n", style="dim")
            return out
        for freq, gain, name in pairs[:9]:
            label = name.replace("_", " ")[:15]
            filled = round(min(1.0, gain) * 16)
            bar_str = "█" * filled + "·" * (16 - filled)
            out.append(f"{label:<15} ", style="#d8e2dc")
            out.append(f"{freq:>6.0f} Hz ", style="#7cc4d9")
            out.append(f"{bar_str}\n", style="#e8a849")
        return out

    def _render_all(self) -> None:
        if not self.is_mounted:
            return
        try:
            pose_w = self.query_one("#pose-tile", Static)
        except Exception:
            return
        spec_w = self.query_one("#spec-tile", Static)
        ctrl_w = self.query_one("#controls-tile", Static)
        vox_w = self.query_one("#voices-tile", Static)
        bar_w = self.query_one("#status-bar", Static)

        pw = max(24, pose_w.content_size.width or 48)
        ph = max(16, (pose_w.content_size.height or 14) * 2)
        skel = self.ctrl.skeleton
        pose_rgb = render_pose_rgb(
            self._last_X, self._last_ok, self._last_gains, skel.edges, ph, pw
        )
        pose_w.update(HalfBlockImage(pose_rgb))

        sw = max(24, spec_w.content_size.width or 48)
        sh = max(10, (spec_w.content_size.height or 8) * 2)
        r_idx = np.linspace(0, self._spec.shape[0] - 1, sh).astype(int)
        c_idx = np.linspace(0, self._spec.shape[1] - 1, sw).astype(int)
        spec_rgb = _heat_to_rgb(self._spec[r_idx[:, None], c_idx[None, :]])
        spec_w.update(HalfBlockImage(spec_rgb))

        ctrl_w.update(self._render_controls())
        vox_w.update(self._render_voices())

        d_state = "PAUSED" if self.ctrl.diffuser.paused else f"D={self.ctrl.diffuser.diffusivity:.2f}"
        mute_tag = " [MUTED]" if self.ctrl.muted else ""
        bar_w.update(
            Text(
                f"NORMAL{mute_tag} | {self.source_label} · {self.ctrl.graph} · {d_state} · "
                f"height={self.ctrl.pitch_cfg.height_anchor:.2f} · {self.audio_label}   "
                f"[Tab] tab  [j/k] row  [h/l] adjust  [P] pause  [Spc] mute  [q] quit"
            )
        )

    # --- Actions ---
    def action_next_tab(self) -> None:
        self.tab_idx = (self.tab_idx + 1) % len(TABS)
        self.row_idx = 0
        self._render_all()

    def action_prev_tab(self) -> None:
        self.tab_idx = (self.tab_idx - 1) % len(TABS)
        self.row_idx = 0
        self._render_all()

    def action_select_tab(self, idx: int) -> None:
        self.tab_idx = idx % len(TABS)
        self.row_idx = 0
        self._render_all()

    def action_row_down(self) -> None:
        rows = self._active_tab_controls()
        if rows:
            self.row_idx = (self.row_idx + 1) % len(rows)
            self._render_all()

    def action_row_up(self) -> None:
        rows = self._active_tab_controls()
        if rows:
            self.row_idx = (self.row_idx - 1) % len(rows)
            self._render_all()

    def action_nudge_up(self) -> None:
        rows = self._active_tab_controls()
        if rows:
            rows[self.row_idx].nudge(self.ctrl, +1)
            self._render_all()

    def action_nudge_down(self) -> None:
        rows = self._active_tab_controls()
        if rows:
            rows[self.row_idx].nudge(self.ctrl, -1)
            self._render_all()

    def action_activate_row(self) -> None:
        rows = self._active_tab_controls()
        if rows:
            c = rows[self.row_idx]
            if c.toggle:
                c.nudge(self.ctrl, 0)
            else:
                c.nudge(self.ctrl, +1)
            self._render_all()

    def action_toggle_mute(self) -> None:
        self.ctrl.toggle_mute()
        self._render_all()

    def action_toggle_pause(self) -> None:
        self.ctrl.toggle_diffusion_pause()
        self._render_all()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Kinetic Sonify — AudioViz-style Textual TUI")
    p.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    p.add_argument("--synthetic", action="store_true", help="use synthetic pose trajectory instead of camera")
    p.add_argument("--graph", choices=GRAPH_NAMES, default="mp_pose33", help="pose graph (default: mp_pose33)")
    p.add_argument("--timbre", choices=TIMBRE_MODES, default="sine", help="synthesis timbre")
    p.add_argument("--diffusivity", type=float, default=0.4, help="graph Laplacian diffusivity D (default: 0.4)")
    p.add_argument("--diffusion-beta", type=float, default=1.5, help="gravity diffusion bias beta (default: 1.5)")
    p.add_argument("--gravity-bias", type=float, default=0.6, help="directional gravity bias (default: 0.6)")
    p.add_argument("--height-anchor", type=float, default=0.8, help="3D height spectral centering strength [0..1] (default: 0.8)")
    p.add_argument("--max-people", type=int, default=None, help="maximum simultaneous people/graphs in view (default: 2 camera, 1 synthetic)")
    p.add_argument("--no-audio", action="store_true", help="disable live audio output")
    p.add_argument("--audio-device", type=str, default=None, help="sounddevice output index or name")
    p.add_argument("--list-devices", action="store_true", help="list available cameras and audio devices and exit")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.list_devices:
        _print_devices()
        return 0
    audio_dev: int | str | None = args.audio_device
    if isinstance(audio_dev, str) and audio_dev.isdigit():
        audio_dev = int(audio_dev)
    max_ppl = args.max_people if args.max_people is not None else (1 if args.synthetic else 2)
    app = SonifyTUI(
        synthetic=args.synthetic,
        camera=args.camera,
        graph=args.graph,
        timbre=args.timbre,
        diffusivity=args.diffusivity,
        gravity_beta=args.diffusion_beta,
        gravity_bias=args.gravity_bias,
        height_anchor=args.height_anchor,
        max_people=max(1, min(4, int(max_ppl))),
        no_audio=args.no_audio,
        audio_device=audio_dev,
    )
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
