"""Kinetic DJ Console — AudioViz-style Textual TUI & TUI-first app launcher.

Designed for live dance/yoga class acoustic DJing and persistent tablet control:
    uv run kinetic                     # opens TUI-first console (launches visual apps)
    uv run kinetic-sonify-tui          # same console directly
    uv run kinetic-sonify-tui --synthetic --max-people 2

Controls (AudioViz-TUI & live DJ conventions):
    Tab / Shift+Tab   switch tab (Deck, Sound, Flow, People, Outputs, Apps)
    1..6              jump directly to a tab
    F1..F6            instant performance scenes (Yoga, Stillness, Dance, Hand Harp, Raw, Temple Cave)
    j / k or Up/Down  select control row
    h / l or - / +    adjust selected control (Left/Right also work)
    Enter             toggle / cycle / launch selected row
    [ / ]             master volume -5% / +5%
    Space             mute / unmute audio
    P                 freeze / play graph diffusion
    C                 calm / drain energy field smoothly
    q                 quit (stops spawned child apps)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Iterator

import numpy as np
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from kineticcomputing.sonify.app import (
    AUDIO_SPACES,
    DJ_SCENES,
    AudioEngine,
    SonifyController,
    SyntheticPoseSource,
    _open_source,
    _print_devices,
    list_rgb_cameras,
)
from kineticcomputing.sonify.kinematics import (
    GRAPH_NAMES,
    GRAPH_VOICE_PRESETS,
    SPECTRAL_PRESETS,
    TUNING_MODES,
    PitchConfig,
)
from kineticcomputing.sonify.synth import TIMBRE_MODES, list_output_devices
from kineticcomputing.tui_kit import (
    Control,
    HalfBlockRenderable as HalfBlockImage,
    ManagedApp,
    ProcessLauncher,
    render_tabbed_controls,
)

TABS: tuple[tuple[str, str], ...] = (
    ("deck", "Deck"),
    ("sound", "Sound"),
    ("flow", "Flow"),
    ("people", "People"),
    ("outputs", "Outputs"),
    ("apps", "Apps"),
)

DEFAULT_APPS: tuple[ManagedApp, ...] = (
    ManagedApp(
        "sonify-visual",
        "Sonify Visual",
        ("-m", "kineticcomputing.sonify.app"),
        "Fullscreen-capable pose & spectrogram projector window.",
    ),
    ManagedApp(
        "kinetic-pose",
        "Kinetic Pose",
        ("-m", "kineticcomputing.interface.app", "--preset", "pose"),
        "Kinetic sphere steered by full-body pose flux.",
    ),
    ManagedApp(
        "kinetic-hand",
        "Kinetic Hand",
        ("-m", "kineticcomputing.interface.app", "--preset", "hand"),
        "Kinetic sphere steered by hand flux.",
    ),
    ManagedApp(
        "kinetic-canvas",
        "Kinetic Canvas",
        ("-m", "kineticcomputing.interface.app", "--preset", "hand", "--canvas"),
        "Hand-controlled pan / rotate / zoom canvas viewport.",
    ),
    ManagedApp(
        "kinetic-calib",
        "Calibration",
        ("-m", "kineticcomputing.interface.calibview"),
        "Multi-camera calibration & intrinsics view.",
    ),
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
    """All adjustable DJ & physics parameters of `SonifyController`, grouped into tabs."""
    return (
        # --- Deck (instant live DJ tab: 80% of class performance without switching tabs) ---
        Control(
            "scene",
            "deck",
            0,
            0,
            lambda c: c.scene,
            lambda c, v: c.apply_scene(str(v)),
            choices=DJ_SCENES,
            description="One-step performance preset (hotkeys: F1..F7).",
        ),
        Control(
            "audio space",
            "deck",
            0,
            0,
            lambda c: c.audio_space,
            lambda c, v: c.set_audio_space(str(v)),
            choices=AUDIO_SPACES,
            description="Audio synthesis space: physical-synth or learned-voice (BEAT causal Vocos).",
        ),
        Control(
            "master vol",
            "deck",
            0.0,
            1.5,
            lambda c: c.master_gain,
            lambda c, v: setattr(c, "master_gain", round(float(v), 2)),
            step=0.05,
            fmt="{:.0%}",
            description="Master output level (hotkeys: [ / ], Space to mute).",
        ),
        Control(
            "timbre",
            "deck",
            0,
            0,
            lambda c: c.bank.timbre,
            lambda c, v: setattr(c.bank, "timbre", str(v)),
            choices=TIMBRE_MODES,
            description="Voice synthesis character (sine, cello-string, cello-modal).",
        ),
        Control(
            "tuning",
            "deck",
            0,
            0,
            lambda c: c.tuning,
            lambda c, v: setattr(c, "tuning", str(v)),
            choices=TUNING_MODES,
            description="Pitch lattice: continuous (raw physics) or pentatonic / harmonic / fifths.",
        ),
        Control(
            "reverb mix",
            "deck",
            0.0,
            1.0,
            lambda c: c.bank.reverb_mix,
            lambda c, v: setattr(c.bank, "reverb_mix", round(float(v), 2)),
            step=0.05,
            fmt="{:.0%}",
            description="Room / studio ambience wet mix.",
        ),
        Control(
            "diffusivity D",
            "deck",
            0.0,
            2.5,
            lambda c: c.diffuser.diffusivity,
            _set_diffusivity,
            step=0.1,
            description="Graph Laplacian flow speed (0 = local nodes; >0 = cascade in stillness).",
        ),
        Control(
            "energy decay",
            "deck",
            0.05,
            2.0,
            lambda c: c.diffuser.decay,
            lambda c, v: setattr(c.diffuser, "decay", round(float(v), 2)),
            step=0.05,
            description="How slowly sound fades during stillness (lower = longer sustain).",
        ),
        Control(
            "height anchor",
            "deck",
            0.0,
            1.0,
            lambda c: c.pitch_cfg.height_anchor,
            lambda c, v: setattr(c.pitch_cfg, "height_anchor", round(float(v), 2)),
            step=0.05,
            description="Orientation-equivariant 3D height centering (lowest potential = bass).",
        ),
        # --- Sound (spectral & harmonic shaping) ---
        Control(
            "spectral band",
            "sound",
            0,
            0,
            lambda c: c.spectral_preset,
            _set_spectral_preset,
            choices=tuple(SPECTRAL_PRESETS.keys()),
            description="Global frequency range preset (mid, bass, sub-wide, wide).",
        ),
        Control(
            "f_min (Hz)",
            "sound",
            20.0,
            440.0,
            lambda c: c.pitch_cfg.f_min,
            lambda c, v: setattr(c.pitch_cfg, "f_min", round(min(float(v), c.pitch_cfg.f_max - 10.0), 1)),
            log=True,
            description="Lowest frequency (assigned to lowest gravitational potential).",
        ),
        Control(
            "f_max (Hz)",
            "sound",
            220.0,
            4000.0,
            lambda c: c.pitch_cfg.f_max,
            lambda c, v: setattr(c.pitch_cfg, "f_max", round(max(float(v), c.pitch_cfg.f_min + 20.0), 1)),
            log=True,
            description="Highest frequency (assigned to highest gravitational potential).",
        ),
        Control(
            "node span oct",
            "sound",
            0.15,
            3.0,
            lambda c: c.pitch_cfg.node_span_oct,
            lambda c, v: setattr(c.pitch_cfg, "node_span_oct", round(float(v), 2)),
            step=0.05,
            description="Local spectral width (octaves) per joint around its height center.",
        ),
        Control(
            "root (Hz)",
            "sound",
            55.0,
            293.7,
            lambda c: c.root_hz,
            lambda c, v: setattr(c, "root_hz", round(float(v), 1)),
            log=True,
            description="Fundamental root frequency for pentatonic / harmonic / fifths tuning.",
        ),
        Control(
            "reverb decay",
            "sound",
            0.0,
            0.9,
            lambda c: c.bank.reverb_decay,
            lambda c, v: setattr(c.bank, "reverb_decay", round(float(v), 2)),
            step=0.05,
            description="Acoustic reverb tail decay.",
        ),
        Control(
            "gravity bias",
            "sound",
            0.0,
            1.0,
            lambda c: c.pitch_cfg.gravity_bias,
            lambda c, v: setattr(c.pitch_cfg, "gravity_bias", round(float(v), 2)),
            step=0.05,
            description="Upward anti-gravity lift vs downward release spectral asymmetry.",
        ),
        Control(
            "accel ref",
            "sound",
            0.5,
            12.0,
            lambda c: c.pitch_cfg.accel_ref,
            lambda c, v: setattr(c.pitch_cfg, "accel_ref", round(float(v), 2)),
            log=True,
            description="Reference acceleration sensitivity (lower = more responsive to gentle yoga).",
        ),
        # --- Flow (gravity-aware graph diffusion) ---
        Control(
            "diffusion play",
            "flow",
            0,
            1,
            lambda c: not c.diffuser.paused,
            lambda c, v: setattr(c.diffuser, "paused", not bool(v)),
            toggle=True,
            description="Play or freeze energy diffusion across the skeleton (hotkey: P).",
        ),
        Control(
            "diffusivity D",
            "flow",
            0.0,
            2.5,
            lambda c: c.diffuser.diffusivity,
            _set_diffusivity,
            step=0.1,
            description="Graph Laplacian diffusion rate.",
        ),
        Control(
            "gravity beta",
            "flow",
            -3.0,
            4.0,
            lambda c: c.diffuser.gravity_beta,
            lambda c, v: setattr(c.diffuser, "gravity_beta", round(float(v), 2)),
            step=0.1,
            description="Directed gravity drift: >0 cascades downward from hands to feet.",
        ),
        Control(
            "energy decay",
            "flow",
            0.05,
            2.0,
            lambda c: c.diffuser.decay,
            lambda c, v: setattr(c.diffuser, "decay", round(float(v), 2)),
            step=0.05,
            description="Dissipation rate of diffused node energy during stillness.",
        ),
        Control(
            "drain energy",
            "flow",
            0,
            1,
            lambda c: "calm now",
            lambda c, _v: c.drain_energy(),
            action=True,
            description="Calm / clear the current diffusion field immediately (hotkey: C).",
        ),
        # --- People & Graph ---
        Control(
            "graph",
            "people",
            0,
            0,
            lambda c: c.graph,
            lambda c, v: c.set_graph(str(v)),
            choices=GRAPH_NAMES,
            description="Active kinematic graph (mp_pose33 full body, hand21, or face10).",
        ),
        Control(
            "max people",
            "people",
            1,
            4,
            lambda c: c.max_people,
            lambda c, v: c.set_max_people(int(round(v))),
            step=1,
            description="Maximum simultaneous dancers / yogis tracked in view (1..4).",
        ),
        Control(
            "voice preset",
            "people",
            0,
            0,
            lambda c: c.voice_preset,
            _set_voice_preset,
            choices=lambda c: tuple(GRAPH_VOICE_PRESETS[c.graph].keys()),
            description="Subset of skeleton nodes routed to audio oscillators.",
        ),
        Control(
            "mute",
            "people",
            0,
            1,
            lambda c: c.muted,
            lambda c, v: setattr(c, "muted", bool(v)),
            toggle=True,
            description="Mute or unmute all audio output (hotkey: Space).",
        ),
    )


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
    """Kinetic DJ Console — AudioViz-style Textual TUI & TUI-first app launcher."""

    TITLE = "Kinetic DJ Console"
    CSS = """
    Screen {
        background: #0d1214;
        color: #d8e2dc;
    }
    #perf-bar {
        height: 1;
        background: #142228;
        color: #e8f1f2;
        padding: 0 1;
    }
    #main {
        height: 1fr;
    }
    #left-col {
        width: 1fr;
        height: 1fr;
    }
    #right-col {
        width: 58;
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
        Binding("g", "cycle_graph", "Graph"),
        Binding("p", "toggle_pause", "Freeze diffusion"),
        Binding("c", "drain_energy", "Calm/drain"),
        Binding("left_square_bracket", "vol_down", "Vol -", show=False),
        Binding("right_square_bracket", "vol_up", "Vol +", show=False),
        Binding("f1", "scene('yoga-flow')", "Yoga", show=False),
        Binding("f2", "scene('stillness-cascade')", "Stillness", show=False),
        Binding("f3", "scene('ecstatic-dance')", "Dance", show=False),
        Binding("f4", "scene('hand-harp')", "Hand Harp", show=False),
        Binding("f5", "scene('raw-physics')", "Raw", show=False),
        Binding("f6", "scene('temple-cave')", "Temple Cave", show=False),
        Binding("f7", "scene('learned-voice')", "Learned Voice", show=False),
        Binding("f8", "scene('rave-voice')", "RAVE Voice", show=False),
        Binding("1", "select_tab(0)", show=False),
        Binding("2", "select_tab(1)", show=False),
        Binding("3", "select_tab(2)", show=False),
        Binding("4", "select_tab(3)", show=False),
        Binding("5", "select_tab(4)", show=False),
        Binding("6", "select_tab(5)", show=False),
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
        scene: str | None = None,
        no_audio: bool = False,
        audio_device: int | str | None = None,
    ) -> None:
        super().__init__()
        self.use_synthetic = synthetic
        self.camera_index = camera
        self._camera_yielded = False
        self.no_audio = no_audio
        self.audio_device = audio_device
        self.selected_audio_devices: list[int | None] = [audio_device] if audio_device is not None else [None]
        self._available_outputs: list[tuple[int | None, str]] = [(None, "default output")] + [
            (idx, f"[{idx}] {name}") for idx, name, _sr in list_output_devices()
        ]
        cams = list_rgb_cameras()
        self._camera_choices: list[str] = [f"cam {idx}: {name[:14]}" for idx, name in cams] + ["synthetic"]
        self._camera_map: dict[str, int | None] = {f"cam {idx}: {name[:14]}": idx for idx, name in cams}
        self._camera_map["synthetic"] = None
        if not synthetic and camera not in [idx for idx, _ in cams]:
            lbl = f"cam {camera}"
            self._camera_choices.insert(0, lbl)
            self._camera_map[lbl] = camera
        self.launcher = ProcessLauncher(DEFAULT_APPS)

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
        if scene is not None:
            self.ctrl.apply_scene(scene)
        self.controls = (
            self._build_camera_control()
            + build_sonify_controls()
            + self._build_output_controls()
            + self._build_app_controls()
        )
        self.tab_idx = 0
        self.row_idx = 0

        self.source: Any = SyntheticPoseSource(graph=self.ctrl.graph, max_people=self.ctrl.max_people)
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
        self._tick_count = 0
        self._sync_state_path = Path(tempfile.gettempdir()) / "kinetic-dj-state.json"
        self._last_state_json: str = ""

    def _publish_sync_state(self) -> None:
        """Atomically publish live DJ deck state so Sonify Visual mirrors every TUI control."""
        try:
            payload = json.dumps(self.ctrl.export_state(), sort_keys=True)
            if payload == self._last_state_json:
                return
            self._last_state_json = payload
            tmp = self._sync_state_path.with_suffix(".tmp")
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, self._sync_state_path)
        except OSError:
            pass

    def compose(self) -> ComposeResult:
        yield Static(id="perf-bar")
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
                ctrl_w.border_title = "dj deck & controls"
                yield ctrl_w
                vox_w = Static(id="voices-tile", classes="tile")
                vox_w.border_title = "active voices"
                yield vox_w
        yield Static(id="status-bar")

    def _build_app_controls(self) -> tuple[Control, ...]:
        """TUI-first companion window launchers (TUI stays open while apps run)."""
        out: list[Control] = []
        for app_desc in self.launcher.apps:
            key = app_desc.key

            def _get(_c, k=key) -> bool:
                return self.launcher.is_running(k)

            def _set(_c, v, k=key) -> None:
                if bool(v):
                    if not self.use_synthetic:
                        self._yield_camera_to_child()
                    extra_list: list[str] = []
                    if k == "sonify-visual":
                        self._publish_sync_state()
                        if self.use_synthetic:
                            extra_list.append("--synthetic")
                        else:
                            extra_list.extend(["--camera", str(self.camera_index)])
                        if self.ctrl.scene in DJ_SCENES:
                            extra_list.extend(["--scene", self.ctrl.scene])
                        extra_list.extend(["--sync-state", str(self._sync_state_path)])
                        if self.no_audio:
                            extra_list.append("--no-audio")
                    self.launcher.start(k, extra_args=tuple(extra_list))
                else:
                    self.launcher.stop(k)
                    if not self.use_synthetic and self.launcher.running_count() == 0:
                        self._reclaim_camera()

            out.append(
                Control(
                    app_desc.label[:16],
                    "apps",
                    0,
                    1,
                    _get,
                    _set,
                    toggle=True,
                    description=f"Launch/stop {app_desc.label}: {app_desc.description}",
                )
            )
        return tuple(out)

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

    def _build_camera_control(self) -> tuple[Control, ...]:
        """Live camera / synthetic source selector in the People tab."""
        def _current_label(_c) -> str:
            if self.use_synthetic:
                return "synthetic"
            for lbl, idx in self._camera_map.items():
                if idx == self.camera_index:
                    return lbl
            return self._camera_choices[0]

        def _set_cam(_c, lbl: str) -> None:
            self.select_camera(self._camera_map.get(lbl))

        return (
            Control(
                "camera",
                "people",
                0,
                max(0, len(self._camera_choices) - 1),
                _current_label,
                _set_cam,
                choices=tuple(self._camera_choices),
                description="Switch live webcam or synthetic pose source on the fly.",
            ),
        )

    def select_camera(self, cam_index: int | None) -> None:
        """Switch active pose source between a webcam index and synthetic mode live."""
        if hasattr(self.source, "close"):
            try:
                self.source.close()
            except Exception:
                pass
        self._camera_yielded = False
        if cam_index is None:
            self.use_synthetic = True
            self.source = SyntheticPoseSource(graph=self.ctrl.graph, max_people=self.ctrl.max_people)
            self.source_label = "synthetic"
        else:
            self.use_synthetic = False
            self.camera_index = int(cam_index)
            with _silence_native_stderr():
                self.source = _open_source(
                    synthetic=False, camera=self.camera_index, graph=self.ctrl.graph, max_people=self.ctrl.max_people
                )
            self.source_label = (
                "synthetic" if isinstance(self.source, SyntheticPoseSource) else f"cam:{self.camera_index}"
            )

    def toggle_audio_device(self, dev_id: int | None, enabled: bool) -> None:
        if enabled and dev_id not in self.selected_audio_devices:
            self.selected_audio_devices.append(dev_id)
        elif not enabled and dev_id in self.selected_audio_devices:
            self.selected_audio_devices.remove(dev_id)
        if self.audio_engine is not None and not self.no_audio:
            ok = self.audio_engine.set_devices(self.selected_audio_devices)
            if ok:
                self.selected_audio_devices = list(self.audio_engine.devices)
            self.audio_label = f"audio:{self.audio_engine.device_name}" if ok else "audio:off"

    def on_mount(self) -> None:
        if not self.use_synthetic:
            with _silence_native_stderr():
                self.source = _open_source(
                    synthetic=False, camera=self.camera_index, graph=self.ctrl.graph, max_people=self.ctrl.max_people
                )
            self.source_label = (
                "synthetic" if isinstance(self.source, SyntheticPoseSource) else f"cam:{self.camera_index}"
            )
        if not self.no_audio:
            self.audio_engine = AudioEngine(
                self.ctrl.active_bank,
                blocksize=2048,
                devices=self.selected_audio_devices,
                latency="high",
            )
            ok = bool(self.audio_engine.start())
            self.audio_label = f"audio:{self.audio_engine.device_name}" if ok else "audio:off"
        self._tick_timer = self.set_interval(1.0 / 20.0, self._tick)
        self._render_all()

    def on_unmount(self) -> None:
        if getattr(self, "_tick_timer", None) is not None:
            self._tick_timer.stop()
        self.launcher.stop_all()
        if self.audio_engine is not None:
            self.audio_engine.stop()
        self.ctrl.close()
        if hasattr(self.source, "close"):
            try:
                self.source.close()
            except Exception:
                pass

    def _active_tab_controls(self) -> list[Control]:
        cat = TABS[self.tab_idx][0]
        return [c for c in self.controls if c.category == cat]

    def _yield_camera_to_child(self) -> None:
        """Release the V4L2 camera so a launched companion app can open it."""
        if self._camera_yielded or isinstance(self.source, SyntheticPoseSource):
            return
        if hasattr(self.source, "close"):
            try:
                self.source.close()
            except Exception:
                pass
        self._camera_yielded = True
        self.source_label = f"cam:{self.camera_index} (in child)"

    def _reclaim_camera(self) -> None:
        """Re-open the camera once all launched companion apps have exited."""
        if not self._camera_yielded or self.use_synthetic:
            return
        self._camera_yielded = False
        with _silence_native_stderr():
            self.source = _open_source(
                synthetic=False, camera=self.camera_index, graph=self.ctrl.graph, max_people=self.ctrl.max_people
            )
        self.source_label = (
            "synthetic" if isinstance(self.source, SyntheticPoseSource) else f"cam:{self.camera_index}"
        )

    def _sync_source_graph(self) -> None:
        if self._camera_yielded:
            if self.launcher.running_count() == 0:
                self._reclaim_camera()
            else:
                return
        if getattr(self.source, "graph", None) != self.ctrl.graph:
            if isinstance(self.source, SyntheticPoseSource):
                self.source = SyntheticPoseSource(graph=self.ctrl.graph, max_people=self.ctrl.max_people)
            elif hasattr(self.source, "set_graph"):
                self.source.set_graph(self.ctrl.graph)
        if getattr(self.source, "max_people", 1) != self.ctrl.max_people:
            if hasattr(self.source, "set_max_people"):
                self.source.set_max_people(self.ctrl.max_people)
        if self.audio_engine is not None and self.audio_engine.bank is not self.ctrl.active_bank:
            self.audio_engine.bank = self.ctrl.active_bank

    def _tick(self) -> None:
        self._sync_source_graph()
        if self._camera_yielded:
            self._render_all()
            return
        t = time.monotonic() - self._t0
        X, ok = self.source.sample(t)

        state, freqs, gains = self.ctrl.step(t, X, ok)
        self._last_X = state.x
        self._last_ok = state.ok
        self._last_freqs = freqs
        self._last_gains = gains

        # Update scrolling log-frequency spectrogram column
        if self.ctrl.audio_space in ("learned-voice", "rave-voice"):
            spec_col = self.ctrl.active_bank.compute_spectrum(
                n_fft=2048, f_min=30.0, f_max=4000.0, n_bins=self._spec_bins
            )
            col = spec_col[::-1].astype(np.float32)
        else:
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
        self._tick_count += 1
        if self._tick_count % 2 == 1:
            self._render_all()

    def _render_controls(self) -> Text:
        rows = self._active_tab_controls()
        self.row_idx = min(self.row_idx, max(0, len(rows) - 1))
        return render_tabbed_controls(TABS, self.tab_idx, rows, self.row_idx, self.ctrl, bar_w=14)

    def _render_perf_bar(self) -> Text:
        out = Text()
        scene_lbl = self.ctrl.scene.replace("-", " ").upper()
        out.append(f" {scene_lbl} ", style="bold black on #f0b857")
        out.append("  ")
        n_live = self.ctrl.active_people_count(self._last_ok)
        out.append(f" {n_live}/{self.ctrl.max_people} people ", style="bold #0d1214 on #7cc4d9")
        out.append("  ")
        if self.ctrl.muted:
            out.append(" MUTED ", style="bold white on #b83b3b")
        else:
            out.append(f" VOL {int(round(self.ctrl.master_gain * 100))}% ", style="bold #0d1214 on #82c49b")
        out.append("  ")
        if self.ctrl.audio_space == "learned-voice":
            lb = self.ctrl._learned_bank
            st = getattr(lb, "status", "init")
            if st == "ready":
                ms = getattr(lb, "last_compute_ms", 0.0)
                out.append(f"VOCOS {ms:.0f}ms", style="bold #82c49b")
            elif st == "error":
                out.append("VOCOS ERR", style="bold white on #b83b3b")
            else:
                out.append("VOCOS loading…", style="bold #e8a849")
        elif self.ctrl.audio_space == "rave-voice":
            rb = self.ctrl._rave_bank
            st = getattr(rb, "status", "init")
            if st == "ready":
                ms = getattr(rb, "last_compute_ms", 0.0)
                out.append(f"RAVE {ms:.0f}ms", style="bold #82c49b")
            elif st == "error":
                out.append("RAVE ERR", style="bold white on #b83b3b")
            else:
                out.append("RAVE loading…", style="bold #e8a849")
        else:
            out.append(f"{self.ctrl.bank.timbre} · {self.ctrl.tuning}", style="bold #d8e2dc")
        out.append("   ")
        if self.ctrl.diffuser.paused:
            out.append(" FROZEN ", style="bold black on #e8a849")
        else:
            out.append(f"FLOW D={self.ctrl.diffuser.diffusivity:.2f}", style="#7cc4d9")
        out.append("   ")
        n_out = len(self.selected_audio_devices)
        n_apps = self.launcher.running_count()
        out.append(f"out:{n_out} · apps:{n_apps}", style="dim")
        return out

    def _render_voices(self) -> Text:
        out = Text()
        if self.ctrl.audio_space == "learned-voice":
            lb = self.ctrl._learned_bank
            st = getattr(lb, "status", "init")
            out.append("audio space: ", style="dim")
            out.append("learned-voice (BEAT causal Vocos 24k)\n", style="bold #7cc4d9")
            out.append("status:      ", style="dim")
            if st == "ready":
                ms = getattr(lb, "last_compute_ms", 0.0)
                out.append(f"streaming ({ms:.1f} ms / 42.7 ms chunk)\n", style="bold #82c49b")
            elif st == "error":
                out.append(f"{getattr(lb, 'error', 'unavailable')}\n", style="bold #e06c75")
            else:
                out.append("loading body_causal_vocos.pt + Vocos…\n", style="#e8a849")
            out.append("reverb:      ", style="dim")
            out.append(
                f"{self.ctrl.bank.reverb_space} · mix {self.ctrl.bank.reverb_mix:.0%} · decay {self.ctrl.bank.reverb_decay:.0%}\n",
                style="#d8e2dc",
            )
            return out
        if self.ctrl.audio_space == "rave-voice":
            rb = self.ctrl._rave_bank
            st = getattr(rb, "status", "init")
            out.append("audio space: ", style="dim")
            out.append("rave-voice (VCTK VAE 48k, 8D)\n", style="bold #7cc4d9")
            out.append("status:      ", style="dim")
            if st == "ready":
                ms = getattr(rb, "last_compute_ms", 0.0)
                out.append(f"streaming ({ms:.1f} ms / 42.7 ms chunk)\n", style="bold #82c49b")
            elif st == "error":
                out.append(f"{getattr(rb, 'error', 'unavailable')}\n", style="bold #e06c75")
            else:
                out.append("loading data/rave/VCTK.ts…\n", style="#e8a849")
            z = getattr(rb, "last_z", None)
            if z is not None and len(z) == 8:
                labels = ("gate", "warm", "brit", "form", "lift", "cons", "open", "timb")
                for idx in range(0, 8, 2):
                    out.append(
                        f"z{idx} {labels[idx]} {z[idx]:+5.2f}   z{idx+1} {labels[idx+1]} {z[idx+1]:+5.2f}\n",
                        style="#e8a849" if idx == 0 else "#d8e2dc",
                    )
            return out
        skel = self.ctrl.skeleton
        pairs = [
            (float(self._last_freqs[i]), float(self._last_gains[i]), skel.names[i])
            for i in range(min(len(self._last_gains), skel.n))
            if self._last_gains[i] > 0.02
        ]
        pairs.sort(key=lambda item: item[0], reverse=True)
        if not pairs:
            out.append("silent (move or wait for lift)\n", style="dim")
            return out
        for freq, gain, name in pairs[:9]:
            label = name.replace("_", " ")[:17]
            filled = round(min(1.0, gain) * 16)
            bar_str = "█" * filled + "·" * (16 - filled)
            out.append(f"{label:<17} ", style="#d8e2dc")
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
        self.query_one("#perf-bar", Static).update(self._render_perf_bar())
        self._publish_sync_state()

        bar_w.update(
            Text(
                f"{self.source_label} · {self.ctrl.graph} · {self.audio_label}   "
                f"[F1-F6] scene  [G] grp  [[/]] vol  [Spc] mute  [P] freeze  [C] calm  [Tab] tab  [q] quit"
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

    def action_drain_energy(self) -> None:
        self.ctrl.drain_energy()
        self._render_all()

    def action_vol_up(self) -> None:
        self.ctrl.master_gain = round(min(1.5, self.ctrl.master_gain + 0.05), 2)
        self._render_all()

    def action_vol_down(self) -> None:
        self.ctrl.master_gain = round(max(0.0, self.ctrl.master_gain - 0.05), 2)
        self._render_all()

    def action_scene(self, name: str) -> None:
        self.ctrl.apply_scene(name)
        self._render_all()

    def action_cycle_graph(self) -> None:
        self.ctrl.cycle_graph()
        self._sync_source_graph()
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
    p.add_argument("--scene", choices=DJ_SCENES, default=None, help="initial DJ performance scene (e.g. yoga-flow, ecstatic-dance)")
    p.add_argument("--max-people", type=int, default=None, help="maximum simultaneous people/graphs in view (default: 2 camera, 1 synthetic)")
    p.add_argument("--no-audio", action="store_true", help="disable live audio output")
    p.add_argument("--audio-device", type=str, default=None, help="sounddevice output index or name")
    p.add_argument("--list-devices", action="store_true", help="list available cameras and audio devices and exit")
    return p.parse_args(argv)


@contextlib.contextmanager
def _silence_native_stderr() -> Iterator[None]:
    """Redirect OS fd 2 (C/C++ LiteRT/MediaPipe/ALSA logs) to /dev/null while keeping Python sys.stderr."""
    os.environ.setdefault("GLOG_minloglevel", "3")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")
    saved_fd: int | None = None
    orig_stderr = sys.stderr
    py_stderr = None
    try:
        saved_fd = os.dup(2)
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull_fd, 2)
        finally:
            os.close(devnull_fd)
        py_stderr = os.fdopen(saved_fd, "w", buffering=1, closefd=False)
        sys.stderr = py_stderr
    except OSError:
        if saved_fd is not None:
            os.close(saved_fd)
            saved_fd = None
    try:
        yield
    finally:
        if saved_fd is not None:
            try:
                if py_stderr is not None:
                    py_stderr.flush()
                    py_stderr.close()
                os.dup2(saved_fd, 2)
            finally:
                os.close(saved_fd)
            sys.stderr = orig_stderr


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
        scene=args.scene,
        no_audio=args.no_audio,
        audio_device=audio_dev,
    )
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
