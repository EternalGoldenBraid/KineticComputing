"""Kinetic Sonify — Phase 1 live viewer, synthetic pose source, controller, and CLI."""

from __future__ import annotations

import argparse
from dataclasses import replace
import math
import os
from pathlib import Path
import sys
import time
from typing import Sequence

import numpy as np

from kineticcomputing.interface import theme as T
from kineticcomputing.interface.graph import MP_POSE33
from kineticcomputing.sonify.kinematics import (
    KinematicState,
    KinematicTracker,
    PitchConfig,
    SPECTRAL_PRESETS,
    VOICE_PRESETS,
    map_kinematics_to_voices,
)
from kineticcomputing.sonify.synth import AudioEngine, VoiceBank, list_output_devices

WIDTH = 960
HEIGHT = 540
MODES: tuple[str, ...] = ("continuous", "edo", "harmonic")
VOICE_PRESET_ORDER: tuple[str, ...] = ("major13", "upper7", "all33")
SPECTRAL_PRESET_ORDER: tuple[str, ...] = ("mid", "bass", "sub-wide", "wide")


def list_rgb_cameras() -> list[tuple[int, str]]:
    """Return available non-grey RGB camera devices as (index, name)."""
    try:
        from kineticcomputing.interface import cameras

        return [(d.index, d.name) for d in cameras.list_devices() if not d.grey]
    except Exception:  # noqa: BLE001
        return []


def _smoothstep5(u: float) -> float:
    """C2-continuous quintic smoothstep on [0, 1]."""
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


class SyntheticPoseSource:
    """Smooth, physically plausible MP_POSE33 3D pose generator for testing/auditioning.

    Phases within each 8.0 s cycle:
      [0.0, 1.0)  still  — standing at rest (verifiable silence)
      [1.0, 3.0)  raise  — Urdhva Hastasana wide arm-raise sweep
      [3.0, 4.5)  hold   — overhead hold (reverb tail into silence)
      [4.5, 6.5)  lower  — smooth return sweep with gentle forward arc
      [6.5, 8.0)  still  — rest hold
    """

    def __init__(self, period: float = 8.0):
        self.period = float(period)
        self.label = "SYNTHETIC"

    def phase_name(self, t: float) -> str:
        tm = float(t) % self.period
        if tm < 1.0:
            return "still"
        if tm < 3.0:
            return "raise"
        if tm < 4.5:
            return "hold"
        if tm < 6.5:
            return "lower"
        return "still"

    def _progress(self, t: float) -> tuple[float, float]:
        """Return (alpha in [0, 1], forward_arc in [0, 1])."""
        tm = float(t) % self.period
        if tm < 1.0:
            return 0.0, 0.0
        if tm < 3.0:
            a = _smoothstep5((tm - 1.0) / 2.0)
            return a, 0.6 * math.sin(math.pi * a)
        if tm < 4.5:
            return 1.0, 0.0
        if tm < 6.5:
            a = 1.0 - _smoothstep5((tm - 4.5) / 2.0)
            return a, 1.0 * math.sin(math.pi * a)
        return 0.0, 0.0

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (X (33, 3), ok (33,)) in body-relative coords (x right, y up, z forward)."""
        alpha, arc = self._progress(t)
        X = np.zeros((MP_POSE33.n, 3), dtype=float)
        ok = np.ones(MP_POSE33.n, dtype=bool)

        # Subtle whole-body lift and breath expansion during the arm sweep
        lift = 0.03 * alpha
        chest_z = 0.025 * arc
        knee_bend = 0.035 * arc

        # Head & face (0..10)
        head_y = 0.64 + lift * 1.1
        head_z = 0.02 + 0.015 * alpha
        X[0] = (0.0, head_y, head_z + 0.07)                     # nose
        X[1] = (0.025, head_y + 0.03, head_z + 0.055)           # left_eye_inner
        X[2] = (0.042, head_y + 0.03, head_z + 0.05)            # left_eye
        X[3] = (0.058, head_y + 0.028, head_z + 0.04)           # left_eye_outer
        X[4] = (-0.025, head_y + 0.03, head_z + 0.055)          # right_eye_inner
        X[5] = (-0.042, head_y + 0.03, head_z + 0.05)           # right_eye
        X[6] = (-0.058, head_y + 0.028, head_z + 0.04)          # right_eye_outer
        X[7] = (0.085, head_y + 0.015, head_z - 0.01)           # left_ear
        X[8] = (-0.085, head_y + 0.015, head_z - 0.01)          # right_ear
        X[9] = (0.028, head_y - 0.04, head_z + 0.06)            # mouth_left
        X[10] = (-0.028, head_y - 0.04, head_z + 0.06)          # mouth_right

        # Shoulders (11, 12) and hips (23, 24)
        sh_y = 0.40 + lift
        sh_x = 0.19
        X[11] = (sh_x, sh_y, chest_z)                           # left_shoulder
        X[12] = (-sh_x, sh_y, chest_z)                          # right_shoulder

        hip_y = -0.04 + 0.5 * lift
        hip_x = 0.125
        X[23] = (hip_x, hip_y, -0.01 * arc)                     # left_hip
        X[24] = (-hip_x, hip_y, -0.01 * arc)                    # right_hip

        # Legs & feet (25..32)
        knee_y = -0.47 - 0.5 * knee_bend
        X[25] = (0.135, knee_y, knee_bend)                      # left_knee
        X[26] = (-0.135, knee_y, knee_bend)                     # right_knee
        X[27] = (0.135, -0.88, 0.0)                             # left_ankle
        X[28] = (-0.135, -0.88, 0.0)                            # right_ankle
        X[29] = (0.135, -0.92, -0.05)                           # left_heel
        X[30] = (-0.135, -0.92, -0.05)                          # right_heel
        X[31] = (0.145, -0.93, 0.11)                            # left_foot_index
        X[32] = (-0.145, -0.93, 0.11)                           # right_foot_index

        # Arms (13..22): wide coronal sweep from relaxed sides to overhead
        l_upper = 0.28
        l_fore = 0.26
        for side, idx_sh, idx_el, idx_wr, idx_pk, idx_ix, idx_th in (
            (1.0, 11, 13, 15, 17, 19, 21),
            (-1.0, 12, 14, 16, 18, 20, 22),
        ):
            # Elevation angle from straight down: 0.14 rad at rest -> 0.90*pi overhead
            theta_u = 0.14 + alpha * (0.89 * math.pi - 0.14)
            # Slight natural elbow bend peaking mid-sweep
            elbow_flex = 0.06 + 0.18 * math.sin(math.pi * alpha)
            theta_f = theta_u + elbow_flex * (1.0 - 0.35 * alpha)

            sh = X[idx_sh]
            # Upper arm vector (outward along side*x, vertical along -cos(theta), gentle z arc)
            du = np.array([
                side * l_upper * math.sin(theta_u),
                -l_upper * math.cos(theta_u),
                0.10 * arc,
            ])
            el = sh + du

            df = np.array([
                side * l_fore * math.sin(theta_f),
                -l_fore * math.cos(theta_f),
                0.16 * arc,
            ])
            wr = el + df

            # Hand direction unit vector for pinky, index, thumb
            hand_dir = df / max(float(np.linalg.norm(df)), 1e-6)
            ortho = np.array([-hand_dir[1] * side, hand_dir[0] * side, 0.0])
            ortho /= max(float(np.linalg.norm(ortho)), 1e-6)

            X[idx_el] = el
            X[idx_wr] = wr
            X[idx_pk] = wr + 0.065 * hand_dir - 0.020 * ortho
            X[idx_ix] = wr + 0.075 * hand_dir + 0.015 * ortho
            X[idx_th] = wr + 0.045 * hand_dir + 0.032 * ortho

        return X, ok

    def close(self) -> None:
        pass


def normalise_pose2d(
    pts: np.ndarray,
    ok: np.ndarray,
    aspect: float = 4 / 3,
    mirror: bool = True,
    clip_to_frame: bool = True,
    frame_margin: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert MediaPipe 2D normalised image landmarks (33, 2) to body-relative 3D coords (33, 3).

    When `clip_to_frame` is True, landmarks outside `[frame_margin, 1 - frame_margin]` in image space
    are masked out (`ok = False`) so hallucinated off-screen limbs do not inject noise.
    """
    pts = np.asarray(pts, dtype=float)
    ok_b = np.asarray(ok, dtype=bool).copy()
    if clip_to_frame:
        m = float(frame_margin)
        in_frame = (pts[:, 0] >= m) & (pts[:, 0] <= 1.0 - m) & (pts[:, 1] >= m) & (pts[:, 1] <= 1.0 - m)
        ok_b &= in_frame
    X = np.zeros((MP_POSE33.n, 3), dtype=float)
    scale_x = 2.0 * min(float(aspect), 1.5)
    x = (0.5 - pts[:, 0] if mirror else pts[:, 0] - 0.5) * scale_x
    y = (0.5 - pts[:, 1]) * 2.0
    X[:, 0] = np.where(ok_b, x, 0.0)
    X[:, 1] = np.where(ok_b, y, 0.0)
    X[:, 2] = 0.0
    return X, ok_b


class LivePoseSource:
    """Thin wrapper around `CameraWorker` with `graphs=("mp_pose33",)`."""

    def __init__(self, camera_index: int = 0, mirror: bool = True, clip_to_frame: bool = True):
        from kineticcomputing.interface.sources import Cam, CameraWorker

        self.camera_index = int(camera_index)
        self.mirror = bool(mirror)
        self.clip_to_frame = bool(clip_to_frame)
        self.label = f"LIVE CAM {self.camera_index}"
        self._worker = CameraWorker(Cam(self.camera_index), time.perf_counter())
        self._worker.graphs = ("mp_pose33",)
        self._last_seq = 0
        self._last_X = np.zeros((MP_POSE33.n, 3), dtype=float)
        self._last_ok = np.zeros(MP_POSE33.n, dtype=bool)

    def sample_observation(self, t: float) -> tuple[np.ndarray, np.ndarray] | None:
        """Return (X, ok) only when a new camera capture has arrived; None between captures."""
        del t
        seq, _wt, gmap = self._worker.latest_graphs()
        if seq == self._last_seq:
            return None
        self._last_seq = seq
        poses = gmap.get("mp_pose33") or []
        if poses:
            pts, ok, _score = max(poses, key=lambda p: p[2])
            self._last_X, self._last_ok = normalise_pose2d(
                pts, ok, aspect=self._worker.aspect, mirror=self.mirror, clip_to_frame=self.clip_to_frame
            )
        else:
            self._last_ok = np.zeros(MP_POSE33.n, dtype=bool)
        return self._last_X.copy(), self._last_ok.copy()

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        obs = self.sample_observation(t)
        if obs is not None:
            return obs
        return self._last_X.copy(), self._last_ok.copy()

    def close(self) -> None:
        self._worker.close()


class SonifyController:
    """Coordinates kinematic tracking, voice mapping, synth targets, and runtime controls."""

    def __init__(
        self,
        tracker: KinematicTracker | None = None,
        pitch_cfg: PitchConfig | None = None,
        bank: VoiceBank | None = None,
        voice_preset: str = "major13",
        spectral_preset: str = "mid",
        muted: bool = False,
        paused: bool = False,
    ):
        self.tracker = tracker if tracker is not None else KinematicTracker(MP_POSE33.n)
        self.pitch_cfg = pitch_cfg if pitch_cfg is not None else PitchConfig()
        self.bank = bank if bank is not None else VoiceBank(MP_POSE33.n)
        if voice_preset not in VOICE_PRESETS:
            raise ValueError(f"Unknown voice_preset {voice_preset!r}; expected one of {tuple(VOICE_PRESETS)}")
        if spectral_preset not in SPECTRAL_PRESETS:
            raise ValueError(f"Unknown spectral_preset {spectral_preset!r}; expected one of {tuple(SPECTRAL_PRESETS)}")
        self.voice_preset = voice_preset
        self.spectral_preset = spectral_preset
        self.muted = bool(muted)
        self.paused = bool(paused)
        self._last_state: KinematicState | None = None
        self._last_freqs = np.full(MP_POSE33.n, self.pitch_cfg.f_min, dtype=float)
        self._last_gains = np.zeros(MP_POSE33.n, dtype=float)

    def _apply_state(self, state: KinematicState) -> tuple[KinematicState, np.ndarray, np.ndarray]:
        active = VOICE_PRESETS[self.voice_preset]
        freqs, gains = map_kinematics_to_voices(state, self.pitch_cfg, active_nodes=active)
        out_gains = np.zeros_like(gains) if self.muted else gains
        self.bank.set_targets(freqs, out_gains)
        self._last_state = state
        self._last_freqs = freqs.copy()
        self._last_gains = out_gains.copy()
        return state, freqs, out_gains

    def step(self, t: float, X: np.ndarray, ok: np.ndarray) -> tuple[KinematicState, np.ndarray, np.ndarray]:
        if self.paused and self._last_state is not None:
            zeros = np.zeros(MP_POSE33.n, dtype=float)
            self.bank.set_targets(self._last_freqs, zeros)
            return self._last_state, self._last_freqs.copy(), zeros
        state = self.tracker.update(t, X, ok)
        return self._apply_state(state)

    def predict(self, t: float) -> tuple[KinematicState, np.ndarray, np.ndarray]:
        """Advance pose graph and voices smoothly between camera pose captures."""
        if self.paused and self._last_state is not None:
            zeros = np.zeros(MP_POSE33.n, dtype=float)
            self.bank.set_targets(self._last_freqs, zeros)
            return self._last_state, self._last_freqs.copy(), zeros
        state = self.tracker.predict(t)
        return self._apply_state(state)

    def cycle_spectral(self) -> str:
        idx = SPECTRAL_PRESET_ORDER.index(self.spectral_preset) if self.spectral_preset in SPECTRAL_PRESET_ORDER else -1
        self.spectral_preset = SPECTRAL_PRESET_ORDER[(idx + 1) % len(SPECTRAL_PRESET_ORDER)]
        f_min, f_max = SPECTRAL_PRESETS[self.spectral_preset]
        self.pitch_cfg = replace(self.pitch_cfg, f_min=f_min, f_max=f_max)
        return self.spectral_preset

    def cycle_mode(self) -> str:
        idx = MODES.index(self.pitch_cfg.mode) if self.pitch_cfg.mode in MODES else -1
        new_mode = MODES[(idx + 1) % len(MODES)]
        self.pitch_cfg = replace(self.pitch_cfg, mode=new_mode)
        return new_mode

    def step_edo(self, delta: int) -> int:
        new_steps = int(np.clip(self.pitch_cfg.edo_steps + int(delta), 2, 36))
        self.pitch_cfg = replace(self.pitch_cfg, edo_steps=new_steps)
        return new_steps

    def step_quant(self, delta: float) -> float:
        new_q = round(float(np.clip(self.pitch_cfg.quant_strength + float(delta), 0.0, 1.0)), 2)
        self.pitch_cfg = replace(self.pitch_cfg, quant_strength=new_q)
        return new_q

    def cycle_voices(self) -> str:
        idx = VOICE_PRESET_ORDER.index(self.voice_preset) if self.voice_preset in VOICE_PRESET_ORDER else -1
        self.voice_preset = VOICE_PRESET_ORDER[(idx + 1) % len(VOICE_PRESET_ORDER)]
        return self.voice_preset

    def step_reverb_decay(self, delta: float) -> float:
        new_decay = round(float(np.clip(self.bank.reverb_decay + float(delta), 0.0, 0.9)), 2)
        self.bank.reverb_decay = new_decay
        return new_decay

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.muted:
            self.bank.set_targets(self._last_freqs, np.zeros_like(self._last_gains))
        return self.muted

    def handle_key(self, key: int, unicode: str = "", mods: int = 0) -> bool:
        """Handle a pygame key press. Returns True if the key was consumed."""
        import pygame as pg

        shift = bool(mods & pg.KMOD_SHIFT)
        if key == pg.K_m:
            self.cycle_mode()
            return True
        if key == pg.K_LEFTBRACKET or unicode == "[":
            self.step_edo(-1)
            return True
        if key == pg.K_RIGHTBRACKET or unicode == "]":
            self.step_edo(1)
            return True
        if key == pg.K_q:
            self.step_quant(0.1 if (unicode == "Q" or shift) else -0.1)
            return True
        if key == pg.K_v:
            self.cycle_voices()
            return True
        if key == pg.K_b:
            self.cycle_spectral()
            return True
        if key == pg.K_r:
            self.step_reverb_decay(0.05 if (unicode == "R" or shift) else -0.05)
            return True
        if key == pg.K_SPACE:
            self.toggle_mute()
            return True
        return False


def _freq_colour(freq_hz: float, f_min: float, f_max: float) -> T.Colour:
    """Map frequency smoothly along the forest palette: MIST (low) -> SAGE -> ACCENT -> GOLD (high)."""
    lo = math.log2(max(f_min, 1.0))
    hi = math.log2(max(f_max, f_min + 1.0))
    u = float(np.clip((math.log2(max(freq_hz, 1.0)) - lo) / max(hi - lo, 1e-6), 0.0, 1.0))
    if u < 0.35:
        return T.lerp(T.MIST, T.SAGE, u / 0.35)
    if u < 0.72:
        return T.lerp(T.SAGE, T.ACCENT, (u - 0.35) / 0.37)
    return T.lerp(T.ACCENT, T.GOLD, (u - 0.72) / 0.28)


def _mode_label(cfg: PitchConfig) -> str:
    if cfg.mode == "edo":
        return f"{cfg.edo_steps}-EDO"
    return cfg.mode


class SonifyViewer:
    """Minimal, crisp 960x540 pygame viewer for Kinetic Sonify."""

    def __init__(self, headless: bool = False):
        if headless and "SDL_VIDEODRIVER" not in os.environ:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
        import pygame as pg

        self.pg = pg
        pg.init()
        if headless:
            self.screen = pg.Surface((WIDTH, HEIGHT))
        else:
            self.screen = pg.display.set_mode((WIDTH, HEIGHT))
            pg.display.set_caption("Kinetic Sonify — Phase 1")

        self.font_title = pg.font.SysFont("dejavusans", 18, bold=True)
        self.font_label = pg.font.SysFont("dejavusans", 13, bold=True)
        self.font_body = pg.font.SysFont("dejavusans", 13)
        self.font_mono = pg.font.SysFont("dejavusansmono", 12)
        self.font_small = pg.font.SysFont("dejavusans", 11)

    def _project_point(self, x: float, y: float, rect) -> tuple[int, int]:
        cx = rect.centerx
        cy = rect.centery + 8
        scale = min(rect.width / 2.1, rect.height / 2.25)
        px = int(round(cx + x * scale))
        py = int(round(cy - y * scale))
        return px, py

    def draw(
        self,
        controller: SonifyController,
        state: KinematicState,
        freqs: np.ndarray,
        gains: np.ndarray,
        source_label: str,
        audio_status: str,
        phase_text: str = "",
    ) -> None:
        pg = self.pg
        surf = self.screen
        surf.fill(T.BG)

        left = pg.Rect(16, 16, 548, HEIGHT - 32)
        right = pg.Rect(580, 16, WIDTH - 596, HEIGHT - 32)

        pg.draw.rect(surf, T.PANEL, left, border_radius=10)
        pg.draw.rect(surf, T.BARK, left, width=1, border_radius=10)
        pg.draw.rect(surf, T.PANEL, right, border_radius=10)
        pg.draw.rect(surf, T.BARK, right, width=1, border_radius=10)

        self._draw_skeleton(left, controller, state, freqs, gains, phase_text)
        self._draw_hud(right, controller, state, freqs, gains, source_label, audio_status)

    def _draw_skeleton(
        self,
        rect,
        controller: SonifyController,
        state: KinematicState,
        freqs: np.ndarray,
        gains: np.ndarray,
        phase_text: str,
    ) -> None:
        pg = self.pg
        surf = self.screen
        active_set = set(VOICE_PRESETS[controller.voice_preset])
        cfg = controller.pitch_cfg

        # Subtle reference floor & vertical centerline
        floor_y = self._project_point(0.0, -0.95, rect)[1]
        pg.draw.line(surf, T.FAINT, (rect.left + 28, floor_y), (rect.right - 28, floor_y), 1)
        pg.draw.line(surf, T.FAINT, (rect.centerx, rect.top + 28), (rect.centerx, floor_y), 1)

        pts = [self._project_point(float(state.x[i, 0]), float(state.x[i, 1]), rect) for i in range(MP_POSE33.n)]

        # Bones
        for i, j in MP_POSE33.edges:
            if not (state.ok[i] and state.ok[j]):
                continue
            g_edge = max(float(gains[i]), float(gains[j]))
            if i in active_set or j in active_set:
                col = T.lerp(T.FAINT, T.SAGE, 0.45 + 0.55 * min(g_edge * 2.0, 1.0))
                if g_edge > 0.08:
                    col = T.lerp(col, T.ACCENT, min(g_edge, 1.0))
                width = 3 if g_edge > 0.15 else 2
            else:
                col = T.FAINT
                width = 1
            pg.draw.line(surf, col, pts[i], pts[j], width)

        # Inactive nodes first (dim)
        for i in range(MP_POSE33.n):
            if not state.ok[i] or i in active_set:
                continue
            pg.draw.circle(surf, T.FAINT, pts[i], 3)

        # Active nodes (sized & lit proportionally to gain with frequency tint/glow)
        for i in VOICE_PRESETS[controller.voice_preset]:
            if not state.ok[i]:
                continue
            g = float(np.clip(gains[i], 0.0, 1.0))
            f = float(freqs[i])
            fcol = _freq_colour(f, cfg.f_min, cfg.f_max)
            px, py = pts[i]
            if g > 0.01:
                glow_r = int(round(10 + 18 * g))
                glow = pg.Surface((glow_r * 2 + 2, glow_r * 2 + 2), pg.SRCALPHA)
                alpha = int(np.clip(45 + 150 * g, 0, 210))
                pg.draw.circle(glow, (*fcol, alpha), (glow_r + 1, glow_r + 1), glow_r)
                surf.blit(glow, (px - glow_r - 1, py - glow_r - 1))
            core_r = int(round(4 + 8 * g))
            core_col = T.lerp(T.SAGE, fcol, min(g * 1.6, 1.0))
            pg.draw.circle(surf, core_col, (px, py), core_r)
            pg.draw.circle(surf, T.BG, (px, py), core_r, 1)

        # Bottom-left subtle caption
        cap = f"MP_POSE33 · {controller.voice_preset} ({len(active_set)} voices)"
        if phase_text:
            cap += f" · {phase_text}"
        txt = self.font_small.render(cap, True, T.DIM)
        surf.blit(txt, (rect.left + 14, rect.bottom - 22))

    def _draw_hud(
        self,
        rect,
        controller: SonifyController,
        state: KinematicState,
        freqs: np.ndarray,
        gains: np.ndarray,
        source_label: str,
        audio_status: str,
    ) -> None:
        pg = self.pg
        surf = self.screen
        pad = 16
        x0 = rect.left + pad
        w = rect.width - 2 * pad
        y = rect.top + 14

        # Title
        title = self.font_title.render("Kinetic Sonify — Phase 1", True, T.TEXT)
        surf.blit(title, (x0, y))
        y += 28

        # Badges row
        src_col = T.MIST if source_label == "SYNTHETIC" else T.SAGE
        aud_col = T.SAGE if audio_status.startswith("AUDIO") else (T.ACCENT if audio_status == "MUTED" else T.DIM)
        bx = x0
        for label, col in ((source_label, src_col), (audio_status, aud_col)):
            max_pill_w = max(80, x0 + w - bx - 14)
            ts = self.font_mono.render(T.fit(self.font_mono, label, max_pill_w), True, col)
            pill = pg.Rect(bx, y, ts.get_width() + 14, 22)
            pg.draw.rect(surf, T.RAISED, pill, border_radius=5)
            pg.draw.rect(surf, col, pill, width=1, border_radius=5)
            surf.blit(ts, (pill.left + 7, pill.top + 3))
            bx = pill.right + 8
        y += 32

        # Runtime parameters (2x2 cards)
        cfg = controller.pitch_cfg
        band_lbl = f"{cfg.f_min:.0f}-{cfg.f_max:.0f} Hz"
        cards = (
            ("MODE", f"{_mode_label(cfg)} · q={cfg.quant_strength:.1f}", T.ACCENT, cfg.quant_strength),
            ("BAND", f"{controller.spectral_preset} ({band_lbl})", T.MIST, None),
            ("VOICES", f"{controller.voice_preset} ({len(VOICE_PRESETS[controller.voice_preset])})", T.SAGE, None),
            ("REVERB", f"{controller.bank.reverb_decay:.2f}", T.GOLD, controller.bank.reverb_decay / 0.9),
        )
        cw = (w - 10) // 2
        ch = 44
        for idx, (k_lbl, v_lbl, col, frac) in enumerate(cards):
            col_i = idx % 2
            row_i = idx // 2
            cx = x0 + col_i * (cw + 10)
            cy = y + row_i * (ch + 8)
            card = pg.Rect(cx, cy, cw, ch)
            pg.draw.rect(surf, T.RAISED, card, border_radius=6)
            surf.blit(self.font_small.render(k_lbl, True, T.DIM), (cx + 10, cy + 5))
            surf.blit(self.font_label.render(T.fit(self.font_label, v_lbl, cw - 20), True, col), (cx + 10, cy + 19))
            if frac is not None:
                bar = pg.Rect(cx + 10, cy + ch - 6, cw - 20, 3)
                pg.draw.rect(surf, T.BG, bar, border_radius=2)
                fw = int(round(bar.width * float(np.clip(frac, 0.0, 1.0))))
                if fw > 0:
                    pg.draw.rect(surf, col, pg.Rect(bar.left, bar.top, fw, bar.height), border_radius=2)
        y += 2 * (ch + 8) + 8

        # Active voices bar list
        surf.blit(self.font_small.render("ACTIVE VOICES", True, T.DIM), (x0, y))
        y += 18

        active_indices = list(VOICE_PRESETS[controller.voice_preset])
        ranked = sorted(active_indices, key=lambda idx: (-float(gains[idx]), idx))[:10]
        row_h = 24
        name_w = 112
        freq_w = 62
        meter_x = x0 + name_w + freq_w + 8
        meter_w = max(40, x0 + w - meter_x)

        for idx in ranked:
            g = float(np.clip(gains[idx], 0.0, 1.0))
            f = float(freqs[idx])
            jname = MP_POSE33.names[idx].replace("_", " ")
            name_col = T.TEXT if g > 0.02 else T.DIM
            surf.blit(self.font_body.render(T.fit(self.font_body, jname, name_w), True, name_col), (x0, y + 3))

            freq_txt = f"{f:5.0f} Hz" if g > 0.01 else "   ---  "
            surf.blit(self.font_mono.render(freq_txt, True, T.MIST if g > 0.01 else T.DIM), (x0 + name_w + 4, y + 4))

            track = pg.Rect(meter_x, y + 7, meter_w, 9)
            pg.draw.rect(surf, T.RAISED, track, border_radius=4)
            fw = int(round(meter_w * g))
            if fw > 0:
                fcol = _freq_colour(f, cfg.f_min, cfg.f_max)
                pg.draw.rect(surf, fcol, pg.Rect(track.left, track.top, fw, track.height), border_radius=4)
            y += row_h

        # Footer with key bindings
        fy = rect.bottom - 38
        pg.draw.line(surf, T.FAINT, (x0, fy - 6), (x0 + w, fy - 6), 1)
        f1 = "M mode · [/] K-EDO · Q/q quant · B band · F frame"
        f2 = "V voices · R/r reverb · C cam · A audio · Space mute"
        surf.blit(self.font_small.render(T.fit(self.font_small, f1, w), True, T.DIM), (x0, fy))
        surf.blit(self.font_small.render(T.fit(self.font_small, f2, w), True, T.DIM), (x0, fy + 15))

    def flip(self) -> None:
        self.pg.display.flip()

    def save_png(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.pg.image.save(self.screen, str(out))

    def close(self) -> None:
        self.pg.quit()


def _open_source(synthetic: bool, camera: int | None):
    if synthetic:
        return SyntheticPoseSource()
    if camera is not None:
        return LivePoseSource(camera_index=camera)
    try:
        return LivePoseSource(camera_index=0)
    except (SystemExit, Exception) as exc:
        print(f"[kinetic-sonify] camera 0 unavailable ({exc}); falling back to synthetic pose", file=sys.stderr)
        return SyntheticPoseSource()


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kinetic-sonify", description="Kinetic Computing — Phase 1 kinematic sonifier")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--synthetic", action="store_true", help="use synthetic Urdhva Hastasana pose generator")
    src.add_argument("--camera", type=int, default=None, help="use live webcam at given index (default: try 0, fallback synthetic)")
    p.add_argument("--audio-device", type=int, default=None, help="sounddevice output device index (see --list-devices)")
    p.add_argument("--list-devices", action="store_true", help="list available RGB cameras and audio output devices and exit")
    p.add_argument("--no-audio", action="store_true", help="run without opening an audio output stream")
    p.add_argument("--screenshot", type=str, default=None, help="render frames headlessly, save PNG to path, and exit")
    p.add_argument("--frames", type=int, default=45, help="number of frames to step before saving --screenshot (default: 45)")
    return p


def _print_devices() -> None:
    print("RGB cameras:")
    cams = list_rgb_cameras()
    if cams:
        for idx, name in cams:
            print(f"  [{idx}] {name}")
    else:
        print("  (none detected)")
    print("Audio output devices:")
    outs = list_output_devices()
    if outs:
        for idx, name, sr in outs:
            print(f"  [{idx}] {name} ({sr} Hz)")
    else:
        print("  (none detected)")


def _audio_badge(controller: SonifyController, engine: AudioEngine | None, audio_ok: bool) -> str:
    if controller.muted:
        return "MUTED"
    if not audio_ok or engine is None:
        return "NO AUDIO"
    name = engine.device_name
    return f"AUDIO: {name}"


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.list_devices:
        _print_devices()
        return 0

    headless = args.screenshot is not None
    use_synthetic = bool(args.synthetic or (headless and args.camera is None))

    source = _open_source(synthetic=use_synthetic, camera=args.camera)
    controller = SonifyController()

    engine: AudioEngine | None = None
    audio_ok = False
    if not args.no_audio and not headless:
        engine = AudioEngine(controller.bank, device=args.audio_device)
        audio_ok = bool(engine.start())
        if not audio_ok and engine.error:
            print(f"[kinetic-sonify] audio unavailable: {engine.error}", file=sys.stderr)

    # Runtime device lists for C (camera) and A (audio output) cycling
    cam_choices: list[int | None] = [idx for idx, _name in list_rgb_cameras()] + [None]
    audio_choices: list[int | None] = [None] + [idx for idx, _name, _sr in list_output_devices()]

    viewer = SonifyViewer(headless=headless)
    try:
        if headless:
            dt = 1.0 / 30.0
            n_frames = max(1, int(args.frames))
            state = None
            freqs = np.zeros(MP_POSE33.n, dtype=float)
            gains = np.zeros(MP_POSE33.n, dtype=float)
            t = 0.0
            for k in range(n_frames):
                t = k * dt
                X, ok = source.sample(t)
                state, freqs, gains = controller.step(t, X, ok)
            phase_txt = source.phase_name(t) if isinstance(source, SyntheticPoseSource) else ""
            audio_status = _audio_badge(controller, engine, audio_ok)
            assert state is not None
            viewer.draw(controller, state, freqs, gains, source.label, audio_status, phase_text=phase_txt)
            viewer.save_png(args.screenshot)
            return 0

        pg = viewer.pg
        clock = pg.time.Clock()
        t0 = time.perf_counter()
        running = True
        while running:
            for ev in pg.event.get():
                if ev.type == pg.QUIT:
                    running = False
                elif ev.type == pg.KEYDOWN:
                    if ev.key == pg.K_ESCAPE:
                        running = False
                    elif ev.key == pg.K_c:
                        cur_cam = source.camera_index if isinstance(source, LivePoseSource) else None
                        c_idx = cam_choices.index(cur_cam) if cur_cam in cam_choices else -1
                        nxt = cam_choices[(c_idx + 1) % len(cam_choices)]
                        source.close()
                        controller.tracker.reset()
                        source = _open_source(synthetic=(nxt is None), camera=nxt)
                    elif ev.key == pg.K_a and engine is not None and audio_choices:
                        a_idx = audio_choices.index(engine.device) if engine.device in audio_choices else -1
                        nxt_dev = audio_choices[(a_idx + 1) % len(audio_choices)]
                        audio_ok = engine.switch_device(nxt_dev)
                    elif ev.key == pg.K_f and isinstance(source, LivePoseSource):
                        source.clip_to_frame = not source.clip_to_frame
                        source.label = f"LIVE CAM {source.camera_index}" + ("" if source.clip_to_frame else " [RAW]")
                    else:
                        controller.handle_key(ev.key, getattr(ev, "unicode", ""), getattr(ev, "mod", 0))

            t = time.perf_counter() - t0
            if isinstance(source, LivePoseSource):
                obs = source.sample_observation(t)
                if obs is not None:
                    state, freqs, gains = controller.step(t, obs[0], obs[1])
                else:
                    state, freqs, gains = controller.predict(t)
            else:
                X, ok = source.sample(t)
                state, freqs, gains = controller.step(t, X, ok)
            phase_txt = source.phase_name(t) if isinstance(source, SyntheticPoseSource) else ""
            audio_status = _audio_badge(controller, engine, audio_ok)
            viewer.draw(controller, state, freqs, gains, source.label, audio_status, phase_text=phase_txt)
            viewer.flip()
            clock.tick(30)
        return 0
    finally:
        if engine is not None:
            engine.stop()
        source.close()
        viewer.close()


if __name__ == "__main__":
    raise SystemExit(main())
