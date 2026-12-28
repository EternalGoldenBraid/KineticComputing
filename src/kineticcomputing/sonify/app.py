"""Kinetic Sonify — Phase 1 live viewer, synthetic pose source, controller, and CLI."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

from kineticcomputing.interface import theme as T
from kineticcomputing.interface.graph import MP_POSE33, SKELETONS, Skeleton
from kineticcomputing.sonify.diffusion import (
    GraphDiffuser,
    kinematic_injection,
    map_energy_to_voices,
)
from kineticcomputing.sonify.kinematics import (
    GRAPH_NAMES,
    GRAPH_VOICE_PRESETS,
    KinematicState,
    KinematicTracker,
    PitchConfig,
    SPECTRAL_PRESETS,
    SlotMatcher,
    TUNING_MODES,
    VOICE_PRESETS,
    map_kinematics_to_voices,
    quantize_frequencies,
    replicate_skeleton,
)

AUDIO_SPACES: tuple[str, ...] = (
    "physical-synth",
    "learned-voice",
    "rave-voice",
)

DJ_SCENES: tuple[str, ...] = (
    "yoga-flow",
    "stillness-cascade",
    "ecstatic-dance",
    "hand-harp",
    "raw-physics",
    "temple-cave",
    "learned-voice",
    "rave-voice",
)
from kineticcomputing.sonify.synth import (
    AudioEngine,
    ModalBasis,
    TIMBRE_MODES,
    REVERB_SPACES,
    VoiceBank,
    default_cello_basis,
    list_output_devices,
    load_ir_wav,
)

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

    def __init__(self, period: float = 8.0, graph: str = "mp_pose33", max_people: int = 1):
        if graph not in SKELETONS:
            raise ValueError(f"Unknown graph {graph!r}; expected one of {tuple(SKELETONS)}")
        self.period = float(period)
        self.graph = graph
        self.max_people = max(1, int(max_people))
        self.label = "SYNTHETIC"

    def set_graph(self, graph: str) -> None:
        if graph not in SKELETONS:
            raise ValueError(f"Unknown graph {graph!r}")
        self.graph = graph

    def set_max_people(self, max_people: int) -> None:
        self.max_people = max(1, int(max_people))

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

    def _sample_hand(self, alpha: float, arc: float) -> tuple[np.ndarray, np.ndarray]:
        """21-node synthetic hand: wrist sway + finger spread/curl."""
        X = np.zeros((21, 3), dtype=float)
        ok = np.ones(21, dtype=bool)
        wx = 0.18 * arc
        wy = -0.50 + 0.16 * alpha
        X[0] = (wx, wy, 0.0)
        angles = (-0.75, -0.28, 0.0, 0.28, 0.56)
        lengths = (0.14, 0.18, 0.20, 0.18, 0.15)
        spread = 0.65 + 0.55 * alpha
        for f, (ang, seg) in enumerate(zip(angles, lengths)):
            a = ang * spread
            base_x = wx + 0.22 * math.sin(a)
            base_y = wy + 0.22 * math.cos(a)
            curl = (1.0 - alpha) * 0.45
            cur = np.array([base_x, base_y, 0.0])
            for j in range(4):
                idx = 1 + 4 * f + j
                if j == 0:
                    X[idx] = cur
                else:
                    ang_j = a + (0.12 * j * curl * (1.0 if f < 2 else -1.0))
                    step = seg * (0.95 ** j) * (1.0 - 0.18 * curl)
                    cur = cur + np.array([step * math.sin(ang_j), step * math.cos(ang_j), 0.05 * j * curl])
                    X[idx] = cur
        return X, ok

    def _sample_face(self, alpha: float, arc: float) -> tuple[np.ndarray, np.ndarray]:
        """10-node synthetic face (FACE10): nod, slight turn, brow raise & mouth open."""
        X = np.zeros((10, 3), dtype=float)
        ok = np.ones(10, dtype=bool)
        cx = 0.16 * arc
        cy = 0.14 * alpha
        brow_lift = 0.09 * alpha
        jaw_drop = 0.14 * arc
        # FACE10 order: nose_tip, chin, right_eye_outer, right_eye_inner, left_eye_inner,
        #               left_eye_outer, mouth_right, mouth_left, right_brow, left_brow
        X[0] = (cx, cy + 0.02, 0.12)
        X[1] = (cx, cy - 0.44 - jaw_drop, 0.04)
        X[2] = (cx - 0.34, cy + 0.20, 0.0)
        X[3] = (cx - 0.12, cy + 0.20, 0.03)
        X[4] = (cx + 0.12, cy + 0.20, 0.03)
        X[5] = (cx + 0.34, cy + 0.20, 0.0)
        X[6] = (cx - 0.18, cy - 0.20 - 0.4 * jaw_drop, 0.06)
        X[7] = (cx + 0.18, cy - 0.20 - 0.4 * jaw_drop, 0.06)
        X[8] = (cx - 0.26, cy + 0.34 + brow_lift, 0.02)
        X[9] = (cx + 0.26, cy + 0.34 + brow_lift, 0.02)
        return X, ok

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (X (K*N, 3), ok (K*N,)) in body-relative coords for `max_people` copies."""
        if self.max_people == 1:
            return self._sample_single(t)
        xs: list[np.ndarray] = []
        oks: list[np.ndarray] = []
        offsets = np.linspace(-0.48, 0.48, self.max_people)
        scale = 0.78 if self.max_people == 2 else 0.62
        for p in range(self.max_people):
            xp, okp = self._sample_single(t + 2.0 * p)
            xp = xp * scale
            xp[:, 0] += float(offsets[p])
            xs.append(xp)
            oks.append(okp)
        return np.vstack(xs), np.concatenate(oks)

    def _sample_single(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (X (N, 3), ok (N,)) in body-relative coords for one person."""
        alpha, arc = self._progress(t)
        if self.graph == "hand21":
            return self._sample_hand(alpha, arc)
        if self.graph == "face10":
            return self._sample_face(alpha, arc)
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
    """Convert MediaPipe 2D normalised image landmarks (N, 2) to body-relative 3D coords (N, 3).

    When `clip_to_frame` is True, landmarks outside `[frame_margin, 1 - frame_margin]` in image space
    are masked out (`ok = False`) so hallucinated off-screen landmarks do not inject noise.
    """
    pts = np.asarray(pts, dtype=float)
    n_nodes = pts.shape[0]
    ok_b = np.asarray(ok, dtype=bool).copy()
    if clip_to_frame:
        m = float(frame_margin)
        in_frame = (pts[:, 0] >= m) & (pts[:, 0] <= 1.0 - m) & (pts[:, 1] >= m) & (pts[:, 1] <= 1.0 - m)
        ok_b &= in_frame
    X = np.zeros((n_nodes, 3), dtype=float)
    scale_x = 2.0 * min(float(aspect), 1.5)
    x = (0.5 - pts[:, 0] if mirror else pts[:, 0] - 0.5) * scale_x
    y = (0.5 - pts[:, 1]) * 2.0
    X[:, 0] = np.where(ok_b, x, 0.0)
    X[:, 1] = np.where(ok_b, y, 0.0)
    X[:, 2] = 0.0
    return X, ok_b


class LivePoseSource:
    """Thin wrapper around `CameraWorker` supporting `mp_pose33`, `hand21`, and `face10`."""

    def __init__(
        self,
        camera_index: int = 0,
        mirror: bool = True,
        clip_to_frame: bool = True,
        graph: str = "mp_pose33",
        max_people: int = 2,
    ):
        from kineticcomputing.interface.sources import Cam, CameraWorker

        if graph not in SKELETONS:
            raise ValueError(f"Unknown graph {graph!r}; expected one of {tuple(SKELETONS)}")
        self.camera_index = int(camera_index)
        self.mirror = bool(mirror)
        self.clip_to_frame = bool(clip_to_frame)
        self.graph = graph
        self.max_people = max(1, int(max_people))
        self.show_image = True
        self.label = f"LIVE CAM {self.camera_index}"
        self._worker = CameraWorker(Cam(self.camera_index), time.perf_counter(), max_people=self.max_people)
        self._worker.graphs = (graph,)
        self._worker.want_bg_frame = True
        self._last_seq = 0
        n_base = SKELETONS[graph].n
        self._matcher = SlotMatcher(self.max_people, n_base)
        self._last_X = np.zeros((self.max_people * n_base, 3), dtype=float)
        self._last_ok = np.zeros(self.max_people * n_base, dtype=bool)

    def toggle_image(self) -> bool:
        self.show_image = not self.show_image
        self._worker.want_bg_frame = self.show_image
        return self.show_image

    def latest_image(self) -> tuple[np.ndarray, float] | None:
        """Return (RGB frame (H, W, 3) mirrored if self.mirror, aspect) or None if disabled/unavailable."""
        if not self.show_image:
            return None
        frame = self._worker.latest_bg_frame()
        if frame is None:
            return None
        if self.mirror:
            frame = frame[:, ::-1, :]
        return frame, float(self._worker.aspect)

    def set_graph(self, graph: str) -> None:
        if graph not in SKELETONS:
            raise ValueError(f"Unknown graph {graph!r}")
        self.graph = graph
        self._worker.graphs = (graph,)
        self._last_seq = 0
        n_base = SKELETONS[graph].n
        self._matcher = SlotMatcher(self.max_people, n_base)
        self._last_X = np.zeros((self.max_people * n_base, 3), dtype=float)
        self._last_ok = np.zeros(self.max_people * n_base, dtype=bool)

    def set_max_people(self, max_people: int) -> None:
        self.max_people = max(1, int(max_people))
        n_base = SKELETONS[self.graph].n
        self._matcher = SlotMatcher(self.max_people, n_base)
        self._last_X = np.zeros((self.max_people * n_base, 3), dtype=float)
        self._last_ok = np.zeros(self.max_people * n_base, dtype=bool)

    def sample_observation(self, t: float) -> tuple[np.ndarray, np.ndarray] | None:
        """Return (X (K*N, 3), ok (K*N,)) only when a new camera capture has arrived; None between captures."""
        del t
        n_base = SKELETONS[self.graph].n
        if self.graph == "hand21":
            seq, _wt, hfs = self._worker.latest()
            if seq == self._last_seq:
                return None
            self._last_seq = seq
            valid = sorted(
                [hf for hf in (hfs or ()) if hf.img is not None],
                key=lambda h: -float(getattr(h, "confidence", 1.0)),
            )
            dets = []
            for hf in valid[: self.max_people]:
                pts = np.asarray(hf.img, dtype=float)[:, :2]
                vis = np.asarray(hf.vis, dtype=float) if hf.vis is not None else np.ones(n_base, dtype=float)
                dets.append(
                    normalise_pose2d(
                        pts, vis >= 0.4, aspect=self._worker.aspect, mirror=self.mirror, clip_to_frame=self.clip_to_frame
                    )
                )
            self._last_X, self._last_ok = self._matcher.pack(dets)
            return self._last_X.copy(), self._last_ok.copy()

        seq, _wt, gmap = self._worker.latest_graphs()
        if seq == self._last_seq:
            return None
        self._last_seq = seq
        raw_dets = sorted(gmap.get(self.graph) or [], key=lambda p: -float(p[2]))
        dets = [
            normalise_pose2d(
                pts, ok, aspect=self._worker.aspect, mirror=self.mirror, clip_to_frame=self.clip_to_frame
            )
            for pts, ok, _score in raw_dets[: self.max_people]
        ]
        self._last_X, self._last_ok = self._matcher.pack(dets)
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
        graph: str = "mp_pose33",
        voice_preset: str | None = None,
        spectral_preset: str = "mid",
        timbre: str = "sine",
        modal_basis: ModalBasis | None = None,
        diffusivity: float = 0.4,
        diffusion_beta: float = 1.5,
        max_people: int = 1,
        muted: bool = False,
        paused: bool = False,
    ):
        if graph not in SKELETONS:
            raise ValueError(f"Unknown graph {graph!r}; expected one of {tuple(SKELETONS)}")
        self.graph = graph
        self.max_people = max(1, int(max_people))
        self.base_skeleton: Skeleton = SKELETONS[graph]
        self.skeleton: Skeleton = replicate_skeleton(self.base_skeleton, self.max_people)
        n = self.skeleton.n
        self.tracker = tracker if tracker is not None else KinematicTracker(n)
        self.pitch_cfg = pitch_cfg if pitch_cfg is not None else PitchConfig()
        self.modal_basis = modal_basis if modal_basis is not None else default_cello_basis()
        self.bank = (
            bank
            if bank is not None
            else VoiceBank(n, timbre=timbre, modal_basis=self.modal_basis)
        )
        self.diffuser = GraphDiffuser(
            n_nodes=n,
            edges=self.skeleton.edges,
            diffusivity=diffusivity,
            gravity_beta=diffusion_beta,
            gravity_dir=self.pitch_cfg.gravity_dir,
        )
        self._last_diff_t: float | None = None
        presets = GRAPH_VOICE_PRESETS[graph]
        if voice_preset is None:
            voice_preset = next(iter(presets))
        if voice_preset not in presets:
            raise ValueError(f"Unknown voice_preset {voice_preset!r} for {graph}; expected one of {tuple(presets)}")
        if spectral_preset not in SPECTRAL_PRESETS:
            raise ValueError(f"Unknown spectral_preset {spectral_preset!r}; expected one of {tuple(SPECTRAL_PRESETS)}")
        self.voice_preset = voice_preset
        self.spectral_preset = spectral_preset
        self.master_gain: float = 1.0
        self.tuning: str = "continuous"
        self.root_hz: float = 110.0
        self.scene: str = "raw-physics"
        self.audio_space: str = "physical-synth"
        self._learned_bank: Any | None = None
        self._rave_bank: Any | None = None
        self.muted = bool(muted)
        self.paused = bool(paused)
        self._last_state: KinematicState | None = None
        self._last_freqs = np.full(n, self.pitch_cfg.f_min, dtype=float)
        self._last_gains = np.zeros(n, dtype=float)
        self._reset_coast_state(n)

    @property
    def active_bank(self):
        """Return the currently active audio bank (`VoiceBank`, `LearnedVoiceBank`, or `RaveVoiceBank`)."""
        if self.audio_space == "learned-voice" and self._learned_bank is not None:
            return self._learned_bank
        if self.audio_space == "rave-voice" and self._rave_bank is not None:
            return self._rave_bank
        return self.bank

    def set_audio_space(self, space: str) -> str:
        """Switch between `'physical-synth'`, `'learned-voice'`, and `'rave-voice'`."""
        if space not in AUDIO_SPACES:
            return self.audio_space
        if space == "learned-voice" and self._learned_bank is None:
            from kineticcomputing.sonify.learned_voice import LearnedVoiceBank

            self._learned_bank = LearnedVoiceBank(
                sr=self.bank.sr,
                reverb_mix=self.bank.reverb_mix,
                reverb_decay=self.bank.reverb_decay,
                reverb_space=self.bank.reverb_space,
            )
        elif space == "rave-voice" and self._rave_bank is None:
            from kineticcomputing.sonify.rave_voice import RaveVoiceBank

            self._rave_bank = RaveVoiceBank(
                sr=self.bank.sr,
                reverb_mix=self.bank.reverb_mix,
                reverb_decay=self.bank.reverb_decay,
                reverb_space=self.bank.reverb_space,
            )
        self.audio_space = space
        for aux in (self._learned_bank, self._rave_bank):
            if aux is not None:
                aux.reverb_space = self.bank.reverb_space
                aux.reverb_mix = self.bank.reverb_mix
                aux.reverb_decay = self.bank.reverb_decay
                aux.set_controls(master_gain=self.master_gain, muted=self.muted)
        return self.audio_space

    def close(self) -> None:
        if self._learned_bank is not None:
            self._learned_bank.close()
            self._learned_bank = None
        if self._rave_bank is not None:
            self._rave_bank.close()
            self._rave_bank = None

    def _reset_coast_state(self, n: int) -> None:
        self._coast_x = np.zeros((n, 3), dtype=np.float64)
        self._coast_v = np.zeros((n, 3), dtype=np.float64)
        self._coast_a = np.zeros((n, 3), dtype=np.float64)
        self._coast_seen = np.zeros(n, dtype=bool)
        self._coast_last_obs_t = np.full(n, -np.inf, dtype=np.float64)
        self._coast_t: float | None = None
        self.coasting_mask = np.zeros(n, dtype=bool)

    def active_people_count(self, ok: np.ndarray | None = None) -> int:
        arr = ok if ok is not None else (self._last_state.ok if self._last_state is not None else None)
        if arr is None:
            return 0
        nb = self.base_skeleton.n
        return sum(1 for p in range(self.max_people) if bool(np.any(arr[p * nb : (p + 1) * nb])))

    def drain_energy(self) -> None:
        """Smoothly silence the diffusion energy field (DJ calm/reset)."""
        self.diffuser.reset()
        self._drain_seq = getattr(self, "_drain_seq", 0) + 1

    def export_state(self) -> dict[str, object]:
        """Snapshot live DJ deck parameters for TUI <-> Sonify Visual sync."""
        cfg = self.pitch_cfg
        return {
            "scene": self.scene,
            "audio_space": self.audio_space,
            "graph": self.graph,
            "max_people": self.max_people,
            "voice_preset": self.voice_preset,
            "timbre": self.bank.timbre,
            "tuning": self.tuning,
            "root_hz": float(self.root_hz),
            "master_gain": float(self.master_gain),
            "muted": bool(self.muted),
            "reverb_space": self.bank.reverb_space,
            "reverb_mix": float(self.bank.reverb_mix),
            "reverb_decay": float(self.bank.reverb_decay),
            "diffusivity": float(self.diffuser.diffusivity),
            "decay": float(self.diffuser.decay),
            "gravity_beta": float(self.diffuser.gravity_beta),
            "paused": bool(self.diffuser.paused),
            "f_min": float(cfg.f_min),
            "f_max": float(cfg.f_max),
            "height_anchor": float(cfg.height_anchor),
            "node_span_oct": float(cfg.node_span_oct),
            "gravity_bias": float(cfg.gravity_bias),
            "drain_seq": int(getattr(self, "_drain_seq", 0)),
        }

    def apply_state(self, data: dict[str, object]) -> tuple[bool, bool]:
        """Apply a synced DJ deck snapshot. Returns ``(graph_changed, people_changed)``."""
        graph_changed = False
        people_changed = False
        g = data.get("graph")
        if isinstance(g, str) and g in SKELETONS and g != self.graph:
            self.set_graph(g)
            graph_changed = True
        mp = data.get("max_people")
        if isinstance(mp, (int, float)) and int(mp) != self.max_people:
            self.set_max_people(int(mp))
            people_changed = True
        vp = data.get("voice_preset")
        if isinstance(vp, str) and vp in GRAPH_VOICE_PRESETS.get(self.graph, {}):
            self.voice_preset = vp
        timbre = data.get("timbre")
        if isinstance(timbre, str) and timbre in TIMBRE_MODES:
            self.bank.timbre = timbre
        tuning = data.get("tuning")
        if isinstance(tuning, str) and tuning in TUNING_MODES:
            self.tuning = tuning
        if "root_hz" in data:
            self.root_hz = float(data["root_hz"])  # type: ignore[arg-type]
        if "master_gain" in data:
            self.master_gain = float(np.clip(float(data["master_gain"]), 0.0, 1.5))  # type: ignore[arg-type]
        if "muted" in data:
            self.muted = bool(data["muted"])
            if self.muted:
                self.bank.set_targets(self._last_freqs, np.zeros_like(self._last_gains))
        if data.get("reverb_space") in REVERB_SPACES:
            self.bank.reverb_space = str(data["reverb_space"])
        if "reverb_mix" in data:
            self.bank.reverb_mix = float(data["reverb_mix"])  # type: ignore[arg-type]
        if "reverb_decay" in data:
            self.bank.reverb_decay = float(data["reverb_decay"])  # type: ignore[arg-type]
        space = data.get("audio_space")
        if isinstance(space, str) and space in AUDIO_SPACES:
            self.set_audio_space(space)
        if "diffusivity" in data:
            self.diffuser.diffusivity = float(data["diffusivity"])  # type: ignore[arg-type]
        if "decay" in data:
            self.diffuser.decay = float(data["decay"])  # type: ignore[arg-type]
        if "gravity_beta" in data:
            self.diffuser.gravity_beta = float(data["gravity_beta"])  # type: ignore[arg-type]
        if "paused" in data:
            self.diffuser.paused = bool(data["paused"])
        self.pitch_cfg = replace(
            self.pitch_cfg,
            f_min=float(data.get("f_min", self.pitch_cfg.f_min)),  # type: ignore[arg-type]
            f_max=float(data.get("f_max", self.pitch_cfg.f_max)),  # type: ignore[arg-type]
            height_anchor=float(data.get("height_anchor", self.pitch_cfg.height_anchor)),  # type: ignore[arg-type]
            node_span_oct=float(data.get("node_span_oct", self.pitch_cfg.node_span_oct)),  # type: ignore[arg-type]
            gravity_bias=float(data.get("gravity_bias", self.pitch_cfg.gravity_bias)),  # type: ignore[arg-type]
        )
        scene = data.get("scene")
        if isinstance(scene, str):
            self.scene = scene
        cur_seq = int(getattr(self, "_drain_seq", 0))
        dseq = int(data.get("drain_seq", cur_seq))  # type: ignore[arg-type]
        if dseq > cur_seq:
            self.diffuser.reset()
            self._drain_seq = dseq
        return graph_changed, people_changed

    def apply_scene(self, scene: str) -> str:
        """Apply a named dance/yoga performance preset in one step."""
        presets: dict[str, dict[str, object]] = {
            "yoga-flow": {
                "timbre": "cello-modal",
                "tuning": "pentatonic",
                "root_hz": 110.0,
                "reverb_mix": 0.55,
                "reverb_decay": 0.72,
                "diffusivity": 0.55,
                "decay": 0.35,
                "gravity_beta": 1.8,
                "f_min": 90.0,
                "f_max": 660.0,
                "height_anchor": 0.85,
                "node_span_oct": 0.65,
                "gravity_bias": 0.75,
            },
            "stillness-cascade": {
                "timbre": "cello-string",
                "tuning": "harmonic",
                "root_hz": 73.4,
                "reverb_mix": 0.62,
                "reverb_decay": 0.78,
                "diffusivity": 0.40,
                "decay": 0.25,
                "gravity_beta": 2.2,
                "f_min": 73.4,
                "f_max": 734.0,
                "height_anchor": 0.90,
                "node_span_oct": 0.70,
                "gravity_bias": 0.85,
            },
            "ecstatic-dance": {
                "timbre": "cello-string",
                "tuning": "pentatonic",
                "root_hz": 110.0,
                "reverb_mix": 0.30,
                "reverb_decay": 0.48,
                "diffusivity": 0.25,
                "decay": 0.95,
                "gravity_beta": 1.2,
                "f_min": 80.0,
                "f_max": 1320.0,
                "height_anchor": 0.70,
                "node_span_oct": 1.0,
                "gravity_bias": 0.60,
            },
            "hand-harp": {
                "graph": "hand21",
                "timbre": "cello-modal",
                "tuning": "pentatonic",
                "root_hz": 146.8,
                "reverb_mix": 0.45,
                "reverb_decay": 0.65,
                "diffusivity": 0.30,
                "decay": 0.55,
                "gravity_beta": 1.5,
                "f_min": 146.8,
                "f_max": 1760.0,
                "height_anchor": 0.90,
                "node_span_oct": 0.75,
                "gravity_bias": 0.70,
            },
            "temple-cave": {  # a stone meditation hall: long tail, low drone-like register, slow diffusion, sustained voices
                "timbre": "cello-modal",
                "tuning": "harmonic",
                "root_hz": 65.4,
                "reverb_space": "cave",
                "reverb_mix": 0.7,
                "reverb_decay": 0.8,
                "diffusivity": 0.2,
                "decay": 0.2,
                "gravity_beta": 1.0,
                "f_min": 65.4,
                "f_max": 523.0,
                "height_anchor": 0.85,
                "node_span_oct": 0.6,
                "gravity_bias": 0.6,
            },
            "raw-physics": {
                "timbre": "sine",
                "tuning": "continuous",
                "root_hz": 110.0,
                "reverb_mix": 0.35,
                "reverb_decay": 0.55,
                "diffusivity": 0.40,
                "decay": 0.45,
                "gravity_beta": 1.5,
                "f_min": 110.0,
                "f_max": 880.0,
                "height_anchor": 0.80,
                "node_span_oct": 0.75,
                "gravity_bias": 0.60,
            },
            "learned-voice": {
                "graph": "mp_pose33",
                "audio_space": "learned-voice",
                "timbre": "cello-modal",
                "tuning": "continuous",
                "root_hz": 110.0,
                "reverb_space": "room",
                "reverb_mix": 0.25,
                "reverb_decay": 0.50,
                "diffusivity": 0.35,
                "decay": 0.45,
                "gravity_beta": 1.2,
                "f_min": 90.0,
                "f_max": 880.0,
                "height_anchor": 0.80,
                "node_span_oct": 0.75,
                "gravity_bias": 0.60,
            },
            "rave-voice": {
                "audio_space": "rave-voice",
                "timbre": "cello-modal",
                "tuning": "continuous",
                "root_hz": 110.0,
                "reverb_space": "room",
                "reverb_mix": 0.25,
                "reverb_decay": 0.55,
                "diffusivity": 0.35,
                "decay": 0.45,
                "gravity_beta": 1.2,
                "f_min": 90.0,
                "f_max": 880.0,
                "height_anchor": 0.80,
                "node_span_oct": 0.75,
                "gravity_bias": 0.60,
            },
        }
        cfg = presets.get(scene)
        if cfg is None:
            return self.scene
        if "graph" in cfg and str(cfg["graph"]) != self.graph:
            self.set_graph(str(cfg["graph"]))
        self.bank.timbre = str(cfg["timbre"])
        self.bank.reverb_space = str(cfg.get("reverb_space", "room"))
        self.bank.reverb_mix = float(cfg["reverb_mix"])
        self.bank.reverb_decay = float(cfg["reverb_decay"])
        self.set_audio_space(str(cfg.get("audio_space", "physical-synth")))
        self.tuning = str(cfg["tuning"])
        self.root_hz = float(cfg["root_hz"])
        self.diffuser.diffusivity = float(cfg["diffusivity"])
        self.diffuser.decay = float(cfg["decay"])
        self.diffuser.gravity_beta = float(cfg["gravity_beta"])
        self.pitch_cfg = replace(
            self.pitch_cfg,
            f_min=float(cfg["f_min"]),
            f_max=float(cfg["f_max"]),
            height_anchor=float(cfg["height_anchor"]),
            node_span_oct=float(cfg["node_span_oct"]),
            gravity_bias=float(cfg["gravity_bias"]),
        )
        self.scene = scene
        return self.scene

    def active_nodes(self) -> tuple[int, ...]:
        base = GRAPH_VOICE_PRESETS[self.graph][self.voice_preset]
        if self.max_people == 1:
            return base
        nb = self.base_skeleton.n
        return tuple(idx + p * nb for p in range(self.max_people) for idx in base)

    def _rebuild_graph_state(self) -> None:
        self.base_skeleton = SKELETONS[self.graph]
        self.skeleton = replicate_skeleton(self.base_skeleton, self.max_people)
        n = self.skeleton.n
        self.tracker = KinematicTracker(n)
        self.bank = VoiceBank(
            n,
            sr=self.bank.sr,
            reverb_mix=self.bank.reverb_mix,
            reverb_decay=self.bank.reverb_decay,
            timbre=self.bank.timbre,
            modal_basis=self.modal_basis,
        )
        self.diffuser = GraphDiffuser(
            n_nodes=n,
            edges=self.skeleton.edges,
            diffusivity=self.diffuser.diffusivity,
            gravity_beta=self.diffuser.gravity_beta,
            decay=self.diffuser.decay,
            gravity_dir=self.pitch_cfg.gravity_dir,
            paused=self.diffuser.paused,
        )
        self._last_diff_t = None
        self._last_state = None
        self._last_freqs = np.full(n, self.pitch_cfg.f_min, dtype=float)
        self._last_gains = np.zeros(n, dtype=float)
        self._reset_coast_state(n)

    def set_graph(self, graph: str) -> str:
        """Switch active skeleton graph (`mp_pose33`, `hand21`, `face10`) cleanly."""
        if graph not in SKELETONS:
            raise ValueError(f"Unknown graph {graph!r}")
        self.graph = graph
        self.voice_preset = next(iter(GRAPH_VOICE_PRESETS[graph]))
        self._rebuild_graph_state()
        return self.graph

    def set_max_people(self, max_people: int) -> int:
        k = max(1, min(4, int(max_people)))
        if k != self.max_people:
            self.max_people = k
            self._rebuild_graph_state()
        return self.max_people

    def cycle_graph(self) -> str:
        idx = GRAPH_NAMES.index(self.graph) if self.graph in GRAPH_NAMES else -1
        return self.set_graph(GRAPH_NAMES[(idx + 1) % len(GRAPH_NAMES)])

    def cycle_timbre(self) -> str:
        idx = TIMBRE_MODES.index(self.bank.timbre) if self.bank.timbre in TIMBRE_MODES else -1
        nxt = TIMBRE_MODES[(idx + 1) % len(TIMBRE_MODES)]
        self.bank.timbre = nxt
        return nxt

    def _apply_state(
        self,
        state: KinematicState,
        obs_state: KinematicState | None = None,
    ) -> tuple[KinematicState, np.ndarray, np.ndarray]:
        active = self.active_nodes()
        dt = 0.0 if self._last_diff_t is None else max(0.0, state.t - self._last_diff_t)
        self._last_diff_t = state.t
        inj_state = obs_state if obs_state is not None else state
        if self.diffuser.diffusivity > 0.0:
            u = kinematic_injection(inj_state, self.pitch_cfg)
            e = self.diffuser.step(dt, state.x, state.ok, u)
            freqs, gains = map_energy_to_voices(
                e, state.ok, self.pitch_cfg, active_nodes=active, positions=state.x
            )
        else:
            freqs, gains = map_kinematics_to_voices(state, self.pitch_cfg, active_nodes=active)
        freqs = quantize_frequencies(freqs, tuning=self.tuning, root_hz=self.root_hz)
        scaled = np.clip(gains * float(self.master_gain), 0.0, 1.5)
        out_gains = np.zeros_like(scaled) if self.muted else scaled
        self.bank.set_targets(freqs, out_gains)
        if self.audio_space == "learned-voice" and self._learned_bank is not None:
            self._learned_bank.reverb_space = self.bank.reverb_space
            self._learned_bank.reverb_mix = self.bank.reverb_mix
            self._learned_bank.reverb_decay = self.bank.reverb_decay
            self._learned_bank.set_controls(master_gain=self.master_gain, muted=self.muted)
            if self.graph == "mp_pose33":
                self._learned_bank.push_pose(state.t, state.x[:33], state.ok[:33])
        elif self.audio_space == "rave-voice" and self._rave_bank is not None:
            self._rave_bank.reverb_space = self.bank.reverb_space
            self._rave_bank.reverb_mix = self.bank.reverb_mix
            self._rave_bank.reverb_decay = self.bank.reverb_decay
            self._rave_bank.set_controls(master_gain=self.master_gain, muted=self.muted)
            diff_e = self.diffuser.energy if self.diffuser.diffusivity > 0.0 else None
            self._rave_bank.push_state(state, diff_e)
        self._last_state = state
        self._last_freqs = freqs.copy()
        self._last_gains = out_gains.copy()
        return state, freqs, out_gains

    def _coast_unobserved(self, obs_state: KinematicState) -> KinematicState:
        """Keep Kalman-predicting unobserved graphs until their diffused energy dissipates."""
        t = float(obs_state.t)
        dt = 0.0 if self._coast_t is None else float(np.clip(t - self._coast_t, 0.0, 0.25))
        self._coast_t = t

        obs_ok = np.asarray(obs_state.ok, dtype=bool)
        if np.any(obs_ok):
            self._coast_x[obs_ok] = obs_state.x[obs_ok]
            self._coast_v[obs_ok] = obs_state.v[obs_ok]
            self._coast_a[obs_ok] = obs_state.a[obs_ok]
            self._coast_seen[obs_ok] = True
            self._coast_last_obs_t[obs_ok] = t

        unobs = self._coast_seen & ~obs_ok
        if np.any(unobs) and dt > 0.0:
            gamma = 3.0
            decay = float(np.exp(-gamma * dt))
            dt_eff = (1.0 - decay) / gamma
            self._coast_x[unobs] += (
                self._coast_v[unobs] * dt_eff + 0.5 * self._coast_a[unobs] * (dt_eff * dt_eff)
            )
            self._coast_v[unobs] *= decay
            self._coast_a[unobs] *= decay

        # Retire a person's coasting subgraph only after dropout window AND energy dissipation.
        nb = self.base_skeleton.n
        for p in range(self.max_people):
            lo, hi = p * nb, (p + 1) * nb
            if not np.any(self._coast_seen[lo:hi]) or np.any(obs_ok[lo:hi]):
                continue
            age = t - float(np.max(self._coast_last_obs_t[lo:hi]))
            has_energy = (
                self.diffuser.diffusivity > 0.0
                and float(np.max(self.diffuser.energy[lo:hi])) > 0.015
            )
            if age > 0.35 and not has_energy:
                self._coast_seen[lo:hi] = False
                self._coast_v[lo:hi] = 0.0
                self._coast_a[lo:hi] = 0.0

        coasting = self._coast_seen & ~obs_ok
        self.coasting_mask = coasting.copy()
        if not np.any(coasting):
            return obs_state

        eff_ok = obs_ok | coasting
        eff_x = np.where(obs_ok[:, None], obs_state.x, np.where(coasting[:, None], self._coast_x, 0.0))
        eff_v = np.where(obs_ok[:, None], obs_state.v, np.where(coasting[:, None], self._coast_v, 0.0))
        eff_a = np.where(obs_ok[:, None], obs_state.a, np.where(coasting[:, None], self._coast_a, 0.0))
        eff_j = np.where(obs_ok[:, None], obs_state.j, 0.0)
        return KinematicState(
            t=t,
            x=eff_x,
            v=eff_v,
            a=eff_a,
            j=eff_j,
            speed=np.linalg.norm(eff_v, axis=-1),
            accel=np.linalg.norm(eff_a, axis=-1),
            jerk=np.linalg.norm(eff_j, axis=-1),
            ok=eff_ok,
        )

    def step(self, t: float, X: np.ndarray, ok: np.ndarray) -> tuple[KinematicState, np.ndarray, np.ndarray]:
        if self.paused and self._last_state is not None:
            zeros = np.zeros(self.skeleton.n, dtype=float)
            self.bank.set_targets(self._last_freqs, zeros)
            return self._last_state, self._last_freqs.copy(), zeros
        obs_state = self.tracker.update(t, X, ok)
        eff_state = self._coast_unobserved(obs_state)
        return self._apply_state(eff_state, obs_state=obs_state)

    def predict(self, t: float) -> tuple[KinematicState, np.ndarray, np.ndarray]:
        """Advance pose graph and voices smoothly between camera pose captures."""
        if self.paused and self._last_state is not None:
            zeros = np.zeros(self.skeleton.n, dtype=float)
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
        order = tuple(GRAPH_VOICE_PRESETS[self.graph])
        idx = order.index(self.voice_preset) if self.voice_preset in order else -1
        self.voice_preset = order[(idx + 1) % len(order)]
        return self.voice_preset

    def step_reverb_decay(self, delta: float) -> float:
        new_decay = round(float(np.clip(self.bank.reverb_decay + float(delta), 0.0, 0.9)), 2)
        self.bank.reverb_decay = new_decay
        return new_decay

    def step_gravity_bias(self, delta: float) -> float:
        new_bias = round(float(np.clip(self.pitch_cfg.gravity_bias + float(delta), 0.0, 1.0)), 2)
        self.pitch_cfg = replace(self.pitch_cfg, gravity_bias=new_bias)
        return new_bias

    def step_diffusivity(self, delta: float) -> float:
        new_d = round(float(np.clip(self.diffuser.diffusivity + float(delta), 0.0, 2.5)), 2)
        self.diffuser.diffusivity = new_d
        if new_d == 0.0:
            self.diffuser.reset()
        return new_d

    def toggle_diffusion_pause(self) -> bool:
        self.diffuser.paused = not self.diffuser.paused
        return self.diffuser.paused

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
        if key == pg.K_t:
            self.cycle_timbre()
            return True
        if key == pg.K_r:
            self.step_reverb_decay(0.05 if (unicode == "R" or shift) else -0.05)
            return True
        if key == pg.K_d:
            self.step_gravity_bias(0.1 if (unicode == "D" or shift) else -0.1)
            return True
        if key == pg.K_l:
            self.step_diffusivity(0.1 if (unicode == "L" or shift) else -0.1)
            return True
        if key == pg.K_p:
            self.toggle_diffusion_pause()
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
        self.headless = bool(headless)
        self.fullscreen = False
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

        # Rolling spectrogram history (n_cols time slices x n_bins log-frequency bins)
        self._spec_cols = 144
        self._spec_bins = 56
        self._spec_fmin = 30.0
        self._spec_fmax = 4000.0
        self._spec_hist = np.zeros((self._spec_cols, self._spec_bins), dtype=np.float32)
        self._spec_lut = self._build_spec_lut()

        # Visual decay envelope & short motion trail per node so acoustic decay leaves a trace
        self._decay_env = np.zeros(MP_POSE33.n, dtype=np.float64)
        self._trails: list[list[tuple[int, int, float, T.Colour]]] = [[] for _ in range(MP_POSE33.n)]

    def toggle_fullscreen(self) -> bool:
        if self.headless:
            return False
        self.fullscreen = not self.fullscreen
        flags = (self.pg.FULLSCREEN | self.pg.SCALED) if self.fullscreen else 0
        self.screen = self.pg.display.set_mode((WIDTH, HEIGHT), flags)
        return self.fullscreen

    @staticmethod
    def _build_spec_lut() -> np.ndarray:
        """256x3 RGB lookup table along the warm forest-amber spectrogram palette."""
        stops = (
            (0.00, T.BG),
            (0.28, (26, 48, 42)),
            (0.55, T.SAGE),
            (0.80, T.ACCENT),
            (1.00, T.GOLD),
        )
        lut = np.zeros((256, 3), dtype=np.uint8)
        for i in range(256):
            u = i / 255.0
            for (u0, c0), (u1, c1) in zip(stops, stops[1:]):
                if u <= u1:
                    t = (u - u0) / max(u1 - u0, 1e-6)
                    lut[i] = T.lerp(c0, c1, t)
                    break
        return lut

    def push_spectrum(self, bank: VoiceBank) -> None:
        col = bank.compute_spectrum(
            n_fft=2048, f_min=self._spec_fmin, f_max=self._spec_fmax, n_bins=self._spec_bins
        )
        self._spec_hist[:-1] = self._spec_hist[1:]
        self._spec_hist[-1] = col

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
        bg_image: tuple[np.ndarray, float] | None = None,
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

        self._draw_skeleton(left, controller, state, freqs, gains, phase_text, bg_image=bg_image)
        self._draw_hud(right, controller, state, freqs, gains, source_label, audio_status)

    def _draw_skeleton(
        self,
        rect,
        controller: SonifyController,
        state: KinematicState,
        freqs: np.ndarray,
        gains: np.ndarray,
        phase_text: str,
        bg_image: tuple[np.ndarray, float] | None = None,
    ) -> None:
        pg = self.pg
        surf = self.screen
        sk = controller.skeleton
        active_nodes = controller.active_nodes()
        active_set = set(active_nodes)
        cfg = controller.pitch_cfg

        # Resize visual decay buffers if graph switched
        if self._decay_env.shape[0] != sk.n:
            self._decay_env = np.zeros(sk.n, dtype=np.float64)
            self._trails = [[] for _ in range(sk.n)]

        # Optional camera image underlay aligned to normalise_pose2d coordinates
        if bg_image is not None:
            frame, aspect = bg_image
            scale_x = 2.0 * min(float(aspect), 1.5)
            x0_p, y0_p = self._project_point(-0.5 * scale_x, 1.0, rect)
            x1_p, y1_p = self._project_point(0.5 * scale_x, -1.0, rect)
            iw, ih = max(4, x1_p - x0_p), max(4, y1_p - y0_p)
            cam_surf = pg.surfarray.make_surface(np.swapaxes(frame, 0, 1))
            cam_scaled = pg.transform.smoothscale(cam_surf, (iw, ih))
            cam_scaled.set_alpha(135)
            prev_clip = surf.get_clip()
            surf.set_clip(rect.inflate(-2, -2))
            surf.blit(cam_scaled, (x0_p, y0_p))
            surf.set_clip(prev_clip)

        # Subtle reference floor & vertical centerline
        floor_y = self._project_point(0.0, -0.95, rect)[1]
        pg.draw.line(surf, T.FAINT, (rect.left + 28, floor_y), (rect.right - 28, floor_y), 1)
        pg.draw.line(surf, T.FAINT, (rect.centerx, rect.top + 28), (rect.centerx, floor_y), 1)

        pts = [self._project_point(float(state.x[i, 0]), float(state.x[i, 1]), rect) for i in range(sk.n)]

        # Update per-node visual decay envelope (tracks reverb_decay so lingering sound stays visible)
        decay_factor = 0.78 + 0.19 * float(np.clip(controller.bank.reverb_decay, 0.0, 0.92))
        cur_g = np.clip(np.asarray(gains, dtype=np.float64), 0.0, 1.0)
        self._decay_env = np.maximum(cur_g, self._decay_env * decay_factor)
        self._decay_env = np.where(self._decay_env < 0.015, 0.0, self._decay_env)

        # Update & draw fading motion/decay trails behind active nodes
        for i in active_nodes:
            trail = self._trails[i]
            # Decay existing trail points
            trail[:] = [(tx, ty, lv * decay_factor, col) for (tx, ty, lv, col) in trail if lv * decay_factor > 0.025]
            if state.ok[i] and self._decay_env[i] > 0.03:
                fcol = _freq_colour(float(freqs[i]), cfg.f_min, cfg.f_max)
                trail.append((pts[i][0], pts[i][1], float(self._decay_env[i]), fcol))
                if len(trail) > 14:
                    del trail[:-14]
            for tx, ty, lv, col in trail[:-1]:
                r = max(2, int(round(2 + 5 * lv)))
                dot = pg.Surface((r * 2 + 2, r * 2 + 2), pg.SRCALPHA)
                pg.draw.circle(dot, (*col, int(np.clip(110 * lv, 10, 130))), (r + 1, r + 1), r)
                surf.blit(dot, (tx - r - 1, ty - r - 1))

        # Edges (lit by decaying energy so bones glow through the reverb tail)
        for i, j in sk.edges:
            if not (state.ok[i] and state.ok[j]):
                continue
            g_edge = max(float(self._decay_env[i]), float(self._decay_env[j]))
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
        for i in range(sk.n):
            if not state.ok[i] or i in active_set:
                continue
            pg.draw.circle(surf, T.FAINT, pts[i], 3)

        # Active nodes (instantaneous core + lingering decay halo)
        for i in active_nodes:
            if not state.ok[i]:
                continue
            g = float(cur_g[i])
            d = float(self._decay_env[i])
            f = float(freqs[i])
            fcol = _freq_colour(f, cfg.f_min, cfg.f_max)
            px, py = pts[i]
            if d > 0.02:
                glow_r = int(round(10 + 18 * d))
                glow = pg.Surface((glow_r * 2 + 2, glow_r * 2 + 2), pg.SRCALPHA)
                alpha = int(np.clip(35 + 150 * d, 0, 200))
                pg.draw.circle(glow, (*fcol, alpha), (glow_r + 1, glow_r + 1), glow_r)
                surf.blit(glow, (px - glow_r - 1, py - glow_r - 1))
                # Subtle outer decay ring when tail outlives instantaneous excitation
                if d > g + 0.04:
                    ring_r = int(round(6 + 14 * d))
                    pg.draw.circle(surf, fcol, (px, py), ring_r, 1)
            core_r = int(round(4 + 8 * max(g, 0.5 * d)))
            core_col = T.lerp(T.SAGE, fcol, min(max(g, d) * 1.5, 1.0))
            pg.draw.circle(surf, core_col, (px, py), core_r)
            pg.draw.circle(surf, T.BG, (px, py), core_r, 1)

        # Bottom-left subtle caption
        cap = f"{sk.name.upper()} · {controller.voice_preset} ({len(active_set)} voices)"
        if phase_text:
            cap += f" · {phase_text}"
        txt = self.font_small.render(cap, True, T.DIM)
        surf.blit(txt, (rect.left + 14, rect.bottom - 22))

    def _draw_spectrogram(self, rect) -> None:
        pg = self.pg
        surf = self.screen
        pg.draw.rect(surf, T.BG, rect, border_radius=5)

        # Render (cols, bins) -> RGB surface (low freq at bottom, high freq at top)
        idx = np.clip((self._spec_hist[:, ::-1] * 255.0).astype(np.uint8), 0, 255)
        rgb = self._spec_lut[idx]  # (cols, bins, 3) -> pygame surfarray expects (W, H, 3)
        raw_surf = pg.surfarray.make_surface(rgb)
        scaled = pg.transform.smoothscale(raw_surf, (rect.width - 2, rect.height - 2))
        surf.blit(scaled, (rect.left + 1, rect.top + 1))

        # Subtle log-frequency guide lines & labels
        lo_l = math.log2(self._spec_fmin)
        hi_l = math.log2(self._spec_fmax)
        for f_tick, lbl in ((65.0, "65"), (250.0, "250"), (1000.0, "1k"), (3000.0, "3k")):
            frac = (math.log2(f_tick) - lo_l) / max(hi_l - lo_l, 1e-6)
            if 0.05 < frac < 0.95:
                ty = int(round(rect.bottom - 1 - frac * (rect.height - 2)))
                pg.draw.line(surf, T.FAINT, (rect.left + 1, ty), (rect.right - 1, ty), 1)
                ly = max(rect.top + 2, ty - 11)
                surf.blit(self.font_small.render(lbl, True, T.DIM), (rect.left + 5, ly))

        pg.draw.rect(surf, T.BARK, rect, width=1, border_radius=5)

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
        phase_lbl = "Phase 2" if controller.diffuser.diffusivity > 0.0 else "Phase 1"
        title = self.font_title.render(f"Kinetic Sonify — {phase_lbl}", True, T.TEXT)
        surf.blit(title, (x0, y))
        y += 28

        # Badges row (configuration lives in the TUI; viewer shows active status)
        cfg = controller.pitch_cfg
        scene_lbl = controller.scene.replace("-", " ").upper()
        src_col = T.MIST if source_label == "SYNTHETIC" else T.SAGE
        aud_col = T.SAGE if audio_status.startswith("AUDIO") else (T.ACCENT if audio_status == "MUTED" else T.DIM)
        pills: list[tuple[str, tuple[int, int, int]]] = [
            (scene_lbl, T.GOLD),
            (source_label, src_col),
            (audio_status, aud_col),
        ]
        if bool(np.any(getattr(controller, "coasting_mask", False))):
            pills.append(("COASTING", T.ACCENT))
        bx = x0
        for label, col in pills:
            max_pill_w = max(64, x0 + w - bx - 14)
            ts = self.font_mono.render(T.fit(self.font_mono, label, max_pill_w), True, col)
            pill = pg.Rect(bx, y, ts.get_width() + 12, 22)
            if pill.right > x0 + w:
                break
            pg.draw.rect(surf, T.RAISED, pill, border_radius=5)
            pg.draw.rect(surf, col, pill, width=1, border_radius=5)
            surf.blit(ts, (pill.left + 6, pill.top + 3))
            bx = pill.right + 6
        y += 32

        # Real-time rolling log-frequency spectrogram (prominent display)
        surf.blit(self.font_small.render("SPECTROGRAM (30 Hz – 4 kHz)", True, T.DIM), (x0, y))
        y += 16
        spec_h = 168
        self._draw_spectrogram(pg.Rect(x0, y, w, spec_h))
        y += spec_h + 14

        # Active voices bar list (top 9 loudest)
        surf.blit(self.font_small.render("ACTIVE VOICES", True, T.DIM), (x0, y))
        y += 16

        sk = controller.skeleton
        active_indices = list(controller.active_nodes())
        ranked = sorted(active_indices, key=lambda idx: (-float(gains[idx]), idx))[:9]
        row_h = 21
        name_w = 116
        freq_w = 62
        meter_x = x0 + name_w + freq_w + 8
        meter_w = max(40, x0 + w - meter_x)

        for idx in ranked:
            g = float(np.clip(gains[idx], 0.0, 1.0))
            f = float(freqs[idx])
            jname = sk.names[idx].replace("_", " ")
            name_col = T.TEXT if g > 0.02 else T.DIM
            surf.blit(self.font_body.render(T.fit(self.font_body, jname, name_w), True, name_col), (x0, y + 2))

            freq_txt = f"{f:5.0f} Hz" if g > 0.01 else "   ---  "
            surf.blit(self.font_mono.render(freq_txt, True, T.MIST if g > 0.01 else T.DIM), (x0 + name_w + 4, y + 3))

            track = pg.Rect(meter_x, y + 6, meter_w, 8)
            pg.draw.rect(surf, T.RAISED, track, border_radius=4)
            fw = int(round(meter_w * g))
            if fw > 0:
                fcol = _freq_colour(f, cfg.f_min, cfg.f_max)
                pg.draw.rect(surf, fcol, pg.Rect(track.left, track.top, fw, track.height), border_radius=4)
            y += row_h

        # Minimal display footer (full config lives in TUI; quick performance keys still active)
        fy = rect.bottom - 22
        pg.draw.line(surf, T.FAINT, (x0, fy - 6), (x0 + w, fy - 6), 1)
        f1 = "G graph · F1-F8 scene · Spc mute · F full · I img · Esc quit"
        surf.blit(self.font_small.render(T.fit(self.font_small, f1, w), True, T.DIM), (x0, fy))

    def flip(self) -> None:
        self.pg.display.flip()

    def save_png(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.pg.image.save(self.screen, str(out))

    def close(self) -> None:
        self.pg.quit()


def _open_source(synthetic: bool, camera: int | None, graph: str = "mp_pose33", max_people: int = 2):
    if synthetic:
        return SyntheticPoseSource(graph=graph, max_people=max_people)
    if camera is not None:
        return LivePoseSource(camera_index=camera, graph=graph, max_people=max_people)
    try:
        return LivePoseSource(camera_index=0, graph=graph, max_people=max_people)
    except (SystemExit, Exception) as exc:
        print(f"[kinetic-sonify] camera 0 unavailable ({exc}); falling back to synthetic pose", file=sys.stderr)
        return SyntheticPoseSource(graph=graph, max_people=max_people)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kinetic-sonify", description="Kinetic Computing — Phase 1 kinematic sonifier")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--synthetic", action="store_true", help="use synthetic pose generator")
    src.add_argument("--camera", type=int, default=None, help="use live webcam at given index (default: try 0, fallback synthetic)")
    p.add_argument("--graph", choices=GRAPH_NAMES, default="mp_pose33", help="pose graph topology (default: mp_pose33)")
    p.add_argument("--timbre", choices=TIMBRE_MODES, default="sine", help="synthesizer timbre/basis (default: sine)")
    p.add_argument("--gravity-bias", type=float, default=0.6, help="directional gravity bias in [0, 1] (0 = isotropic, default: 0.6)")
    p.add_argument("--height-anchor", type=float, default=0.8, help="3D height spectral centering strength in [0, 1] (0 = shared band, default: 0.8)")
    p.add_argument("--diffusivity", type=float, default=0.4, help="graph Laplacian diffusivity D (0 = Phase 1 independent voices, default: 0.4)")
    p.add_argument("--diffusion-beta", type=float, default=1.5, help="gravity drift bias beta on graph edges (default: 1.5)")
    p.add_argument("--max-people", type=int, default=None, help="maximum simultaneous people/graphs in view (default: 2 for camera, 1 for synthetic)")
    p.add_argument("--scene", choices=DJ_SCENES, default=None, help="initial DJ scene (yoga-flow, stillness-cascade, ecstatic-dance, hand-harp, raw-physics, temple-cave)")
    p.add_argument("--sync-state", type=str, default=None, help="optional JSON state file written by Kinetic DJ TUI for live remote control")
    p.add_argument("--tui", action="store_true", help="launch the AudioViz-style Textual TUI instead of the pygame window")
    p.add_argument("--ir", type=str, default=None, help="optional WAV impulse response to extract modal basis from")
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

    if args.tui:
        from kineticcomputing.sonify.tui import SonifyTUI

        max_ppl = args.max_people if args.max_people is not None else (1 if args.synthetic else 2)
        tui_app = SonifyTUI(
            synthetic=bool(args.synthetic),
            camera=0 if args.camera is None else int(args.camera),
            graph=args.graph,
            timbre=args.timbre,
            diffusivity=max(0.0, float(args.diffusivity)),
            gravity_beta=float(args.diffusion_beta),
            gravity_bias=float(np.clip(args.gravity_bias, 0.0, 1.0)),
            height_anchor=float(np.clip(args.height_anchor, 0.0, 1.0)),
            max_people=max(1, min(4, int(max_ppl))),
            no_audio=bool(args.no_audio),
            audio_device=args.audio_device,
        )
        tui_app.run()
        return 0

    headless = args.screenshot is not None
    use_synthetic = bool(args.synthetic or (headless and args.camera is None))
    max_ppl = args.max_people if args.max_people is not None else (1 if use_synthetic else 2)
    max_ppl = max(1, min(4, int(max_ppl)))

    modal_basis = load_ir_wav(args.ir) if args.ir else default_cello_basis()
    source = _open_source(synthetic=use_synthetic, camera=args.camera, graph=args.graph, max_people=max_ppl)
    pitch_cfg = PitchConfig(
        gravity_bias=float(np.clip(args.gravity_bias, 0.0, 1.0)),
        height_anchor=float(np.clip(args.height_anchor, 0.0, 1.0)),
    )
    controller = SonifyController(
        pitch_cfg=pitch_cfg,
        graph=args.graph,
        timbre=args.timbre,
        modal_basis=modal_basis,
        diffusivity=max(0.0, float(args.diffusivity)),
        diffusion_beta=float(args.diffusion_beta),
        max_people=max_ppl,
    )
    if getattr(args, "scene", None):
        controller.apply_scene(args.scene)
        source.set_graph(controller.graph)

    engine: AudioEngine | None = None
    audio_ok = False
    if not args.no_audio and not headless:
        engine = AudioEngine(controller.active_bank, device=args.audio_device)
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
            freqs = np.zeros(controller.skeleton.n, dtype=float)
            gains = np.zeros(controller.skeleton.n, dtype=float)
            t = 0.0
            hop = max(512, int(round(controller.bank.sr * dt)))
            for k in range(n_frames):
                t = k * dt
                X, ok = source.sample(t)
                state, freqs, gains = controller.step(t, X, ok)
                controller.bank.render(hop)
                viewer.push_spectrum(controller.bank)
                if k >= n_frames - 16:
                    phase_txt = source.phase_name(t) if isinstance(source, SyntheticPoseSource) else ""
                    audio_status = _audio_badge(controller, engine, audio_ok)
                    viewer.draw(controller, state, freqs, gains, source.label, audio_status, phase_text=phase_txt)
            assert state is not None
            viewer.save_png(args.screenshot)
            return 0

        pg = viewer.pg
        explicit_sync = getattr(args, "sync_state", None)
        if explicit_sync:
            sync_path: Path | None = Path(explicit_sync)
            last_sync_mtime: float = 0.0
        else:
            import tempfile

            sync_path = Path(tempfile.gettempdir()) / "kinetic-dj-state.json"
            try:
                last_sync_mtime = sync_path.stat().st_mtime
            except OSError:
                last_sync_mtime = 0.0
        scene_keys = {
            pg.K_F1: "yoga-flow",
            pg.K_F2: "stillness-cascade",
            pg.K_F3: "ecstatic-dance",
            pg.K_F4: "hand-harp",
            pg.K_F5: "raw-physics",
            pg.K_F6: "temple-cave",
            pg.K_F7: "learned-voice",
            pg.K_F8: "rave-voice",
        }
        clock = pg.time.Clock()
        t0 = time.perf_counter()
        running = True
        while running:
            if sync_path is not None:
                try:
                    st = sync_path.stat()
                    if st.st_mtime > last_sync_mtime:
                        last_sync_mtime = st.st_mtime
                        data = json.loads(sync_path.read_text(encoding="utf-8"))
                        g_chg, p_chg = controller.apply_state(data)
                        if g_chg and hasattr(source, "set_graph"):
                            source.set_graph(controller.graph)
                        if p_chg and hasattr(source, "set_max_people"):
                            source.set_max_people(controller.max_people)
                        if engine is not None and engine.bank is not controller.active_bank:
                            engine.bank = controller.active_bank
                except (OSError, ValueError):
                    pass
            for ev in pg.event.get():
                if ev.type == pg.QUIT:
                    running = False
                elif ev.type == pg.KEYDOWN:
                    if ev.key == pg.K_ESCAPE:
                        running = False
                    elif ev.key in scene_keys:
                        controller.apply_scene(scene_keys[ev.key])
                        if hasattr(source, "set_graph"):
                            source.set_graph(controller.graph)
                        if engine is not None and engine.bank is not controller.active_bank:
                            engine.bank = controller.active_bank
                    elif ev.key == pg.K_g:
                        nxt_graph = controller.cycle_graph()
                        source.set_graph(nxt_graph)
                        if engine is not None:
                            engine.bank = controller.active_bank
                    elif ev.key == pg.K_c:
                        cur_cam = source.camera_index if isinstance(source, LivePoseSource) else None
                        c_idx = cam_choices.index(cur_cam) if cur_cam in cam_choices else -1
                        nxt = cam_choices[(c_idx + 1) % len(cam_choices)]
                        source.close()
                        controller.tracker.reset()
                        source = _open_source(synthetic=(nxt is None), camera=nxt, graph=controller.graph)
                    elif ev.key == pg.K_a and engine is not None and audio_choices:
                        a_idx = audio_choices.index(engine.device) if engine.device in audio_choices else -1
                        nxt_dev = audio_choices[(a_idx + 1) % len(audio_choices)]
                        audio_ok = engine.switch_device(nxt_dev)
                    elif ev.key == pg.K_f:
                        viewer.toggle_fullscreen()
                    elif ev.key == pg.K_i and isinstance(source, LivePoseSource):
                        source.toggle_image()
                    elif ev.key == pg.K_e and isinstance(source, LivePoseSource):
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
            if not audio_ok:
                controller.active_bank.render(int(round(controller.active_bank.sr / 30.0)))
            viewer.push_spectrum(controller.active_bank)
            phase_txt = source.phase_name(t) if isinstance(source, SyntheticPoseSource) else ""
            audio_status = _audio_badge(controller, engine, audio_ok)
            bg_img = source.latest_image() if isinstance(source, LivePoseSource) else None
            viewer.draw(controller, state, freqs, gains, source.label, audio_status, phase_text=phase_txt, bg_image=bg_img)
            viewer.flip()
            clock.tick(30)
        return 0
    finally:
        if engine is not None:
            engine.stop()
        controller.close()
        source.close()
        viewer.close()


if __name__ == "__main__":
    raise SystemExit(main())
