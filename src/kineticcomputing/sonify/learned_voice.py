"""Streaming learned pose-to-voice audio space (BEAT M3 causal Transformer + Vocos 24 kHz).

Decoupled from camera and UI. Implements the same `render(n)` / `latest_samples(n)` /
`reverb_*` contract as `VoiceBank` so `AudioEngine` and `SonifyViewer` can swap between
physical synthesis and learned pose-voice seamlessly on the fly.

Heavy ML imports (`torch`, `vocos`) are deferred until `LearnedVoiceBank` is instantiated,
keeping normal physical-synth startup instant and allowing unit tests of the pose adapter
to run without PyTorch.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from kineticcomputing.interface.graph import MP_POSE33
from kineticcomputing.sonify.synth import REVERB_SPACES, SimpleReverb

VOCOS_SR = 24000
VOCOS_HOP = 256
VOCOS_HZ = VOCOS_SR / VOCOS_HOP  # 93.75 Hz (10.67 ms per mel frame)
VOCOS_MELS = 100

DEFAULT_BODY_CKPT = Path("data/beat_m3/body_causal_vocos.pt")

# MediaPipe Pose33 indices used to synthesize BEAT's 16 upper-body joints
_IDX_NOSE = MP_POSE33.idx("nose")[0]
_IDX_L_SH = MP_POSE33.idx("left_shoulder")[0]
_IDX_R_SH = MP_POSE33.idx("right_shoulder")[0]
_IDX_L_EL = MP_POSE33.idx("left_elbow")[0]
_IDX_R_EL = MP_POSE33.idx("right_elbow")[0]
_IDX_L_WR = MP_POSE33.idx("left_wrist")[0]
_IDX_R_WR = MP_POSE33.idx("right_wrist")[0]
_IDX_L_HP = MP_POSE33.idx("left_hip")[0]
_IDX_R_HP = MP_POSE33.idx("right_hip")[0]

# Canonical neutral BEAT upper-body pose (metres, Hips at origin, +Y up, +Z forward)
_BEAT16_NEUTRAL = np.array(
    [
        [+0.000, +0.000, +0.000],  # 0  Hips
        [-0.012, +0.075, -0.040],  # 1  Spine
        [-0.021, +0.194, -0.061],  # 2  Spine1
        [-0.028, +0.314, -0.072],  # 3  Spine2
        [-0.031, +0.435, -0.072],  # 4  Spine3
        [-0.029, +0.586, -0.036],  # 5  Neck
        [-0.033, +0.629, -0.018],  # 6  Neck1
        [-0.025, +0.671, +0.002],  # 7  Head
        [-0.016, +0.537, +0.000],  # 8  RightShoulder (clavicle root)
        [-0.204, +0.499, +0.014],  # 9  RightArm
        [-0.277, +0.226, +0.005],  # 10 RightForeArm
        [-0.179, +0.274, +0.223],  # 11 RightHand
        [-0.016, +0.537, +0.000],  # 12 LeftShoulder (clavicle root)
        [+0.157, +0.507, -0.077],  # 13 LeftArm
        [+0.246, +0.244, -0.146],  # 14 LeftForeArm
        [+0.232, +0.306, +0.092],  # 15 LeftHand
    ],
    dtype=np.float32,
)


# Per-joint motion delta gains calibrated to BEAT's pos_std (torso/head std ~7-9mm, hands ~80-100mm)
_JOINT_DELTA_GAIN = np.array(
    [
        0.00,  # 0  Hips (origin)
        0.25,  # 1  Spine
        0.25,  # 2  Spine1
        0.30,  # 3  Spine2
        0.30,  # 4  Spine3
        0.30,  # 5  Neck
        0.30,  # 6  Neck1
        0.35,  # 7  Head
        0.30,  # 8  RightShoulder
        0.45,  # 9  RightArm
        0.60,  # 10 RightForeArm
        0.65,  # 11 RightHand
        0.30,  # 12 LeftShoulder
        0.45,  # 13 LeftArm
        0.60,  # 14 LeftForeArm
        0.65,  # 15 LeftHand
    ],
    dtype=np.float32,
)[:, None]


def calibrate_beat16_pose(
    beat16: np.ndarray,
    ref_pose: np.ndarray,
    target_mean: np.ndarray = _BEAT16_NEUTRAL,
) -> np.ndarray:
    """Re-anchor a live user's `beat16` `(16, 3)` pose onto BEAT's training neutral mean.

    Removes static body-proportion and 2D-depth (`Z=0`) offsets by expressing motion as
    `delta = beat16 - ref_pose` and scaling each joint into BEAT's trained variance range.
    """
    delta = (np.asarray(beat16, dtype=np.float32) - np.asarray(ref_pose, dtype=np.float32)) * _JOINT_DELTA_GAIN
    out = np.asarray(target_mean, dtype=np.float32) + delta
    out[0] = 0.0
    return out.astype(np.float32)


def mp_pose33_to_beat16(X: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, bool]:
    """Map person-0 MediaPipe Pose33 `(>=33, 3)` landmarks to BEAT 16 upper-body joints `(16, 3)`.

    Coordinate alignment:
    - Origin at midpoint of left/right hips (`Hips = (0, 0, 0)`).
    - Torso height (`hips -> shoulder_mid`) normalized to BEAT's 0.50 m so camera distance
      and synthetic/live coordinate scales match the checkpoint's metric distribution.
    - `+Y` up, `+X` subject-left (screen-right), `+Z` forward toward camera (`-z_mp`).

    Returns `(joints_16x3, valid)`. When hips/shoulders are unavailable, returns neutral pose
    and `valid=False`.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    ok_arr = np.asarray(ok, dtype=bool)
    if X_arr.shape[0] < 33 or ok_arr.shape[0] < 33:
        return _BEAT16_NEUTRAL.copy(), False

    # Require at least shoulders (hips can fall back to torso offset below shoulders)
    has_l_sh = bool(ok_arr[_IDX_L_SH])
    has_r_sh = bool(ok_arr[_IDX_R_SH])
    if not (has_l_sh and has_r_sh):
        return _BEAT16_NEUTRAL.copy(), False

    l_sh = X_arr[_IDX_L_SH]
    r_sh = X_arr[_IDX_R_SH]
    sh_mid = 0.5 * (l_sh + r_sh)

    has_l_hp = bool(ok_arr[_IDX_L_HP])
    has_r_hp = bool(ok_arr[_IDX_R_HP])
    if has_l_hp and has_r_hp:
        hips = 0.5 * (X_arr[_IDX_L_HP] + X_arr[_IDX_R_HP])
    elif has_l_hp:
        hips = X_arr[_IDX_L_HP]
    elif has_r_hp:
        hips = X_arr[_IDX_R_HP]
    else:
        # Upper-body-only webcam framing: estimate hip origin 1.45× shoulder-width below shoulders
        sh_w = max(float(np.linalg.norm(l_sh - r_sh)), 0.15)
        hips = sh_mid + np.array([0.0, -1.45 * sh_w, 0.0], dtype=np.float64)

    torso_len = float(np.linalg.norm(sh_mid - hips))
    scale = 0.50 / max(torso_len, 0.12)

    def _rel(idx: int, fallback: np.ndarray) -> np.ndarray:
        if not bool(ok_arr[idx]):
            return fallback
        v = (X_arr[idx] - hips) * scale
        # Flip Z so forward toward camera is +Z (matching BEAT)
        return np.array([v[0], v[1], -v[2]], dtype=np.float64)

    sh_m = ((sh_mid - hips) * scale) * np.array([1.0, 1.0, -1.0])
    r_arm = _rel(_IDX_R_SH, _BEAT16_NEUTRAL[9].astype(np.float64))
    l_arm = _rel(_IDX_L_SH, _BEAT16_NEUTRAL[13].astype(np.float64))
    r_el = _rel(_IDX_R_EL, _BEAT16_NEUTRAL[10].astype(np.float64))
    l_el = _rel(_IDX_L_EL, _BEAT16_NEUTRAL[14].astype(np.float64))
    r_wr = _rel(_IDX_R_WR, _BEAT16_NEUTRAL[11].astype(np.float64))
    l_wr = _rel(_IDX_L_WR, _BEAT16_NEUTRAL[15].astype(np.float64))
    head = _rel(_IDX_NOSE, sh_m + np.array([0.0, 0.17, 0.02], dtype=np.float64))

    out = np.empty((16, 3), dtype=np.float32)
    out[0] = 0.0  # Hips origin
    out[1] = 0.15 * sh_m
    out[2] = 0.39 * sh_m
    out[3] = 0.63 * sh_m
    out[4] = 0.87 * sh_m
    out[5] = sh_m + 0.18 * (head - sh_m)
    out[6] = sh_m + 0.55 * (head - sh_m)
    out[7] = head
    out[8] = 0.85 * sh_m + 0.15 * r_arm
    out[9] = r_arm
    out[10] = r_el
    out[11] = r_wr
    out[12] = 0.85 * sh_m + 0.15 * l_arm
    out[13] = l_arm
    out[14] = l_el
    out[15] = l_wr
    return out, True


class LearnedVoiceBank:
    """Non-blocking streaming pose-to-voice synthesizer backed by causal Transformer + Vocos.

    Runs CPU inference in a dedicated worker thread at 42.7 ms (4 mel frames) chunks and
    feeds `AudioEngine.render(n_frames)` from a thread-safe PCM queue without blocking
    PortAudio or the TUI.
    """

    def __init__(
        self,
        ckpt_path: str | Path = DEFAULT_BODY_CKPT,
        sr: int = 48000,
        reverb_mix: float = 0.25,
        reverb_decay: float = 0.50,
        reverb_space: str = "room",
        ctx_frames: int = 64,
        chunk_frames: int = 4,
        vocos_ctx: int = 24,
        num_threads: int = 4,
        start_worker: bool = True,
    ) -> None:
        self._ckpt_path = Path(ckpt_path)
        self._sr = int(sr)
        self._ctx_frames = int(ctx_frames)
        self._chunk_frames = int(chunk_frames)
        self._vocos_ctx = int(vocos_ctx)
        self._num_threads = int(num_threads)

        self._lock = threading.Lock()
        self._reverb_space = reverb_space if reverb_space in REVERB_SPACES else "room"
        self._reverb = SimpleReverb(
            sr=self._sr,
            mix=reverb_mix,
            decay=reverb_decay,
            delay_ms=REVERB_SPACES[self._reverb_space],
        )
        self._ring = np.zeros(8192, dtype=np.float32)
        self._ring_pos = 0

        # Pose history ring at 93.75 Hz (each entry is 48D calibrated BEAT relative pos)
        self._pose_lock = threading.Lock()
        self._pose_mean_16 = _BEAT16_NEUTRAL.copy()
        self._pose_ref: np.ndarray | None = None
        self._pose_ring: deque[np.ndarray] = deque(
            (_BEAT16_NEUTRAL.reshape(-1).copy() for _ in range(self._ctx_frames + 2)),
            maxlen=self._ctx_frames + 2,
        )
        self._latest_pose = _BEAT16_NEUTRAL.reshape(-1).copy()
        self._has_live_pose = False
        self._last_pose_wall = 0.0
        self._master_gain = 1.0
        self._muted = False

        # PCM output buffer (48 kHz mono float32 chunks produced by worker thread)
        self._pcm_lock = threading.Lock()
        self._pcm_queue: deque[np.ndarray] = deque(maxlen=8)
        self._pcm_cur = np.zeros(0, dtype=np.float32)
        self._prev_tail = np.zeros(64, dtype=np.float32)

        # Runtime status & diagnostics
        self.status: str = "init"
        self.error: str | None = None
        self.last_compute_ms: float = 0.0
        self.last_mel_energy: float = 0.0

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if start_worker:
            self._thread = threading.Thread(
                target=self._worker_loop, name="kinetic-learned-voice", daemon=True
            )
            self._thread.start()

    @property
    def sr(self) -> int:
        return self._sr

    @property
    def reverb_mix(self) -> float:
        return self._reverb.mix

    @reverb_mix.setter
    def reverb_mix(self, value: float) -> None:
        self._reverb.mix = value

    @property
    def reverb_decay(self) -> float:
        return self._reverb.decay

    @reverb_decay.setter
    def reverb_decay(self, value: float) -> None:
        self._reverb.decay = value

    @property
    def reverb_space(self) -> str:
        return self._reverb_space

    @reverb_space.setter
    def reverb_space(self, value: str) -> None:
        if value not in REVERB_SPACES or value == self._reverb_space:
            return
        old = self._reverb
        new = SimpleReverb(sr=self._sr, mix=old.mix, decay=old.decay, delay_ms=REVERB_SPACES[value])
        with self._lock:
            self._reverb, self._reverb_space = new, value

    def set_controls(self, *, master_gain: float, muted: bool) -> None:
        self._master_gain = float(np.clip(master_gain, 0.0, 2.0))
        self._muted = bool(muted)

    def push_pose(self, t: float, X: np.ndarray, ok: np.ndarray) -> None:
        """Accept a live pose frame `(N, 3)` at camera rate (~30 Hz)."""
        _ = t
        beat16, valid = mp_pose33_to_beat16(X, ok)
        with self._pose_lock:
            if valid:
                if self._pose_ref is None:
                    self._pose_ref = beat16.copy()
                else:
                    # Gentle EMA tracks posture/framing drift while preserving active gestures
                    self._pose_ref = (0.992 * self._pose_ref + 0.008 * beat16).astype(np.float32)
                calibrated = calibrate_beat16_pose(beat16, self._pose_ref, self._pose_mean_16)
                self._latest_pose = calibrated.reshape(-1).astype(np.float32)
                self._has_live_pose = True
                self._last_pose_wall = time.monotonic()

    def _build_pose_window(self, pose_mean: np.ndarray, pose_std: np.ndarray) -> np.ndarray:
        """Advance the 93.75 Hz ring by `chunk_frames` and return standardized `(ctx_frames, 96)`."""
        with self._pose_lock:
            target = self._latest_pose.copy()
            # Smoothly blend toward the latest camera pose across the 4 sub-frames
            prev = self._pose_ring[-1]
            for k in range(1, self._chunk_frames + 1):
                alpha = k / float(self._chunk_frames)
                self._pose_ring.append(((1.0 - alpha) * prev + alpha * target).astype(np.float32))
            seq = np.stack(list(self._pose_ring), axis=0)  # (ctx+2, 48)

        pos = seq[-self._ctx_frames :]  # (ctx, 48)
        prev_pos = seq[-self._ctx_frames - 1 : -1]
        # Causal velocity scaled to 50 Hz diff convention used in pose_voice.build_pose_features
        vel = (pos - prev_pos) * np.float32(50.0)
        feat = np.concatenate([pos, vel], axis=-1)  # (ctx, 96)
        z = (feat - pose_mean) / np.maximum(pose_std, 1e-5)
        # Keep Hips (dims 0..2, 48..50) pinned at 0 and smoothly bound all other dims inside manifold
        z[:, 0:3] = 0.0
        z[:, 48:51] = 0.0
        return (2.5 * np.tanh(z / 2.5)).astype(np.float32)

    def _worker_loop(self) -> None:
        self.status = "loading"
        if not self._ckpt_path.exists():
            self.status = "error"
            self.error = f"Checkpoint not found: {self._ckpt_path}"
            return
        try:
            import torch
            from vocos import Vocos

            from kineticcomputing.sonify.pose_voice_train import (
                MaskedPoseVoiceTransformer,
                ModelConfig,
            )

            torch.set_num_threads(self._num_threads)
            ckpt: dict[str, Any] = torch.load(self._ckpt_path, map_location="cpu", weights_only=False)
            cfg = ModelConfig(**ckpt["config"])
            model = MaskedPoseVoiceTransformer(cfg).eval()
            model.load_state_dict(ckpt["state_dict"])
            pose_mean = np.asarray(ckpt["pose_std"]["mean"], dtype=np.float32)
            pose_std = np.asarray(ckpt["pose_std"]["std"], dtype=np.float32)
            with self._pose_lock:
                self._pose_mean_16 = pose_mean[:48].reshape(16, 3).copy()
            mel_mean = np.asarray(ckpt["mel_std"]["mean"], dtype=np.float32)
            mel_std = np.asarray(ckpt["mel_std"]["std"], dtype=np.float32)
            vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").cpu().eval()
        except Exception as exc:
            self.status = "error"
            self.error = f"Learned voice unavailable: {exc}"
            return

        self.status = "ready"
        chunk_s = self._chunk_frames / VOCOS_HZ  # 0.04267 s
        mel_hist = np.repeat(mel_mean[None, :], self._vocos_ctx, axis=0).astype(np.float32)
        p_mask = torch.zeros(1, self._ctx_frames, dtype=torch.bool)
        m_mask = torch.ones(1, self._ctx_frames, dtype=torch.bool)
        mel_zero = torch.zeros(1, self._ctx_frames, VOCOS_MELS, dtype=torch.float32)
        # Warm up JIT/BLAS kernels once so the first live chunk is fast
        with torch.no_grad():
            _ = model(torch.zeros(1, self._ctx_frames, 96), mel_zero, p_mask, m_mask)
            _ = vocos.decode(torch.zeros(1, VOCOS_MELS, self._vocos_ctx + self._chunk_frames))
        fade_n = 64
        fade_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        fade_out = 1.0 - fade_in

        while not self._stop.is_set():
            with self._pcm_lock:
                q_len = len(self._pcm_queue)
            if q_len >= 4:
                self._stop.wait(0.01)
                continue

            t0 = time.perf_counter()
            try:
                pose_z = self._build_pose_window(pose_mean, pose_std)
                with torch.no_grad():
                    p_t = torch.from_numpy(pose_z).unsqueeze(0)
                    _pose_z_pred, mel_z_pred = model(p_t, mel_zero, p_mask, m_mask)
                    new_mels_z = mel_z_pred[0, -self._chunk_frames :].cpu().numpy()
                    new_mels = new_mels_z * mel_std[None, :] + mel_mean[None, :]
                    mel_win = np.concatenate([mel_hist, new_mels], axis=0)  # (vocos_ctx + chunk, 100)
                    mel_hist = mel_win[-self._vocos_ctx :]

                    # Decode with lookback context and slice the newly synthesized tail
                    m_in = torch.from_numpy(mel_win.T.astype(np.float32)).unsqueeze(0)
                    wav_24k = vocos.decode(m_in)[0].cpu().numpy().astype(np.float32)
            except Exception as exc:
                self.status = "error"
                self.error = f"Inference error: {exc}"
                return

            self.last_compute_ms = (time.perf_counter() - t0) * 1000.0
            self.last_mel_energy = float(np.mean(new_mels))

            n_new_24k = self._chunk_frames * VOCOS_HOP  # 1024 samples @ 24 kHz
            seg_24k = wav_24k[-n_new_24k:] if len(wav_24k) >= n_new_24k else np.pad(wav_24k, (0, n_new_24k - len(wav_24k)))

            # Upsample 24 kHz -> target sr (typically 48 kHz = exact 2x linear/cubic)
            if self._sr == VOCOS_SR:
                seg = seg_24k
            else:
                n_out = int(round(len(seg_24k) * (self._sr / float(VOCOS_SR))))
                xp = np.linspace(0.0, 1.0, len(seg_24k), dtype=np.float32)
                xq = np.linspace(0.0, 1.0, n_out, dtype=np.float32)
                seg = np.interp(xq, xp, seg_24k).astype(np.float32)

            # Smooth 64-sample cosine crossfade with previous chunk tail to prevent clicks
            if len(seg) >= fade_n:
                seg[:fade_n] = self._prev_tail * fade_out + seg[:fade_n] * fade_in
                self._prev_tail = seg[-fade_n:].copy()

            # Gate quietly if no pose has been observed recently (> 1.5 s)
            stale = (not self._has_live_pose) or ((time.monotonic() - self._last_pose_wall) > 1.5)
            if stale:
                seg = seg * np.float32(0.05)

            with self._pcm_lock:
                self._pcm_queue.append(seg)

            elapsed = time.perf_counter() - t0
            if elapsed < chunk_s * 0.5:
                self._stop.wait(min(0.015, chunk_s * 0.5 - elapsed))

    def _push_ring(self, samples: np.ndarray) -> None:
        n = samples.shape[0]
        rlen = self._ring.shape[0]
        if n >= rlen:
            self._ring[:] = samples[-rlen:]
            self._ring_pos = 0
            return
        end = self._ring_pos + n
        if end <= rlen:
            self._ring[self._ring_pos : end] = samples
            self._ring_pos = 0 if end == rlen else end
        else:
            first = rlen - self._ring_pos
            self._ring[self._ring_pos :] = samples[:first]
            self._ring[: n - first] = samples[first:]
            self._ring_pos = n - first

    def latest_samples(self, n: int = 2048) -> np.ndarray:
        with self._lock:
            rlen = self._ring.shape[0]
            k = min(max(1, int(n)), rlen)
            pos = self._ring_pos
            if pos >= k:
                return self._ring[pos - k : pos].copy()
            return np.concatenate((self._ring[rlen - (k - pos) :], self._ring[:pos]))

    def compute_spectrum(
        self,
        n_fft: int = 2048,
        f_min: float = 30.0,
        f_max: float = 4000.0,
        n_bins: int = 72,
    ) -> np.ndarray:
        """Compute a log-frequency magnitude column in [0, 1] from the recent Vocos PCM buffer."""
        sig = self.latest_samples(n_fft).astype(np.float64)
        if sig.size < n_fft:
            sig = np.pad(sig, (n_fft - sig.size, 0))
        win = np.hanning(n_fft)
        spec = np.abs(np.fft.rfft(sig * win)) / (0.5 * n_fft)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(self._sr))
        edges = np.geomspace(max(f_min, 1.0), min(f_max, 0.45 * self._sr), n_bins + 1)
        out = np.zeros(n_bins, dtype=np.float32)
        for i in range(n_bins):
            lo = int(np.searchsorted(freqs, edges[i], side="left"))
            hi = int(np.searchsorted(freqs, edges[i + 1], side="right"))
            if hi <= lo:
                hi = min(lo + 1, spec.size)
            peak = float(np.max(spec[lo:hi])) if lo < spec.size else 0.0
            db = 20.0 * np.log10(max(peak, 1e-6))
            out[i] = float(np.clip((db + 65.0) / 59.0, 0.0, 1.0))
        return out

    def render(self, n_frames: int) -> np.ndarray:
        """Pop `n_frames` mono float32 samples for PortAudio without ever blocking."""
        n = int(n_frames)
        if n <= 0:
            return np.zeros(0, dtype=np.float32)

        out = np.zeros(n, dtype=np.float32)
        filled = 0
        with self._pcm_lock:
            while filled < n:
                if self._pcm_cur.size == 0:
                    if not self._pcm_queue:
                        break
                    self._pcm_cur = self._pcm_queue.popleft()
                take = min(n - filled, self._pcm_cur.size)
                out[filled : filled + take] = self._pcm_cur[:take]
                self._pcm_cur = self._pcm_cur[take:]
                filled += take

        if self._muted:
            out.fill(0.0)
        else:
            out = np.tanh(out * np.float32(self._master_gain * 1.4)).astype(np.float32)

        with self._lock:
            out = self._reverb.process(out.astype(np.float64)).astype(np.float32)
            self._push_ring(out)
        return out

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
