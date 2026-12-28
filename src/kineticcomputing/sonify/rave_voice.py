"""Streaming RAVE VAE speech-latent audio space (`VCTK.ts`, 48 kHz native).

Track A of pretrained speech-latent sonification: samples directly from RAVE's
8-dimensional continuous Gaussian VAE prior `z ~ N(0, I)` using live pose-graph
geometry and kinematics, decoded in real time via `torch.jit.load` on a dedicated
worker thread (sliding window `ctx=8`, 42.7 ms native 48 kHz chunks, zero resampling).

Implements the same `render(n)` / `latest_samples(n)` / `compute_spectrum(...)` /
`reverb_*` contract as `VoiceBank` and `LearnedVoiceBank`.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import threading
import time

import numpy as np

from kineticcomputing.sonify.kinematics import KinematicState
from kineticcomputing.sonify.synth import REVERB_SPACES, SimpleReverb

RAVE_SR = 48000
RAVE_HOP = 2048  # 42.67 ms per latent frame (matches AudioEngine blocksize=2048)
RAVE_Z_DIM = 8
DEFAULT_RAVE_CKPT = Path("data/rave/VCTK.ts")

# Neutral resting latent: z[0] = -2.0 cleanly gates VCTK.ts to silence (RMS ~ 0.000)
_RAVE_REST_Z = np.array([-2.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0], dtype=np.float32)


def pose_state_to_rave_z(
    state: KinematicState,
    energy: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Map any kinematic pose graph (`mp_pose33`, `hand21`, `face10`) to RAVE VCTK `z ∈ ℝ^8`.

    Latent roles calibrated from RAVE `VCTK.ts` axis sweeps:
    - `z[0]`: voicing / silence gate (`-2.0` silent at rest -> `+1.9` voiced in motion)
    - `z[1]`: vocal warmth / register (mean vertical elevation & lift)
    - `z[2]`: brightness / secondary voicing (peak node speed & upward velocity)
    - `z[3]`: vowel / formant horizontal colour (left/right horizontal balance)
    - `z[4]`: subtle articulation drift (vertical velocity / acceleration)
    - `z[5]`: consonant / breath energy (jerk & upper-limb activity)
    - `z[6]`: open-vs-closed formant spread (spatial wingspan / dispersion)
    - `z[7]`: timbre / speaker colour (depth & lateral velocity asymmetry)
    """
    ok = np.asarray(state.ok, dtype=bool)
    if not np.any(ok):
        return _RAVE_REST_Z.copy(), False

    x = np.asarray(state.x, dtype=np.float64)[ok]
    v = np.asarray(state.v, dtype=np.float64)[ok]
    a = np.asarray(state.a, dtype=np.float64)[ok]
    spd = np.asarray(state.speed, dtype=np.float64)[ok]
    acc = np.asarray(state.accel, dtype=np.float64)[ok]

    # Motion & diffused energy drive the voicing gate z[0]
    peak_spd = float(np.percentile(spd, 90))
    mean_spd = float(np.mean(spd))
    diff_e = float(np.max(energy[ok])) if (energy is not None and len(energy) == len(ok)) else 0.0
    activity = float(np.clip(0.85 * peak_spd + 0.45 * mean_spd + 1.15 * diff_e, 0.0, 2.5))

    # Smooth voicing gate: stillness -> -2.0 (silent), active motion -> up to +2.0 (voiced)
    voicing_u = float(np.tanh(max(0.0, activity - 0.06) * 1.45))
    z0 = -2.0 + 3.9 * voicing_u

    # Vertical height / lift -> z[1] (negative = brighter/higher, positive = deeper/warmer)
    y_mean = float(np.mean(x[:, 1]))
    y_top = float(np.percentile(x[:, 1], 90))
    z1 = float(np.clip(1.6 * np.tanh(-(y_mean + 0.5 * y_top)), -2.2, 2.2))

    # Upward velocity & speed -> z[2] (brightness / voicing harmonic richness)
    vy_mean = float(np.mean(v[:, 1]))
    z2 = float(np.clip(-1.2 + 2.8 * voicing_u + 0.9 * np.tanh(vy_mean * 1.5), -2.2, 2.2))

    # Left/right posture asymmetry -> z[3] (formant colour)
    x_com = float(np.mean(x[:, 0]))
    vx_mean = float(np.mean(v[:, 0]))
    z3 = float(np.clip(1.8 * np.tanh(2.2 * x_com + 0.9 * vx_mean), -2.2, 2.2))

    # Vertical acceleration -> z[4]
    ay_mean = float(np.mean(a[:, 1]))
    z4 = float(np.clip(1.4 * np.tanh(0.45 * ay_mean), -2.0, 2.0))

    # High-frequency acceleration / consonant energy -> z[5]
    peak_acc = float(np.percentile(acc, 90))
    z5 = float(np.clip(-1.4 + 2.9 * np.tanh(0.45 * peak_acc + 0.6 * voicing_u), -2.2, 2.2))

    # Spatial wingspan / openness -> z[6] (formant spread)
    span_x = float(np.max(x[:, 0]) - np.min(x[:, 0]))
    span_y = float(np.max(x[:, 1]) - np.min(x[:, 1]))
    openness = (span_x + 0.5 * span_y) - 0.95
    z6 = float(np.clip(1.8 * np.tanh(1.6 * openness), -2.2, 2.2))

    # Depth / lateral swirl -> z[7] (speaker timbre colour)
    z_mean = float(np.mean(x[:, 2]))
    z7 = float(np.clip(1.7 * np.tanh(2.0 * z_mean + 1.1 * vx_mean), -2.2, 2.2))

    z = np.array([z0, z1, z2, z3, z4, z5, z6, z7], dtype=np.float32)
    return z, True


class RaveVoiceBank:
    """Non-blocking streaming RAVE VAE synthesizer (`VCTK.ts`, 48 kHz native).

    Decodes an 8-frame sliding latent window on a dedicated daemon worker thread and
    emits interior 2048-sample (42.7 ms) chunks with a 128-sample cosine crossfade,
    eliminating 1-frame padding clicks while keeping CPU load around ~22 ms / 42.7 ms.
    """

    def __init__(
        self,
        ckpt_path: str | Path = DEFAULT_RAVE_CKPT,
        sr: int = RAVE_SR,
        reverb_mix: float = 0.25,
        reverb_decay: float = 0.50,
        reverb_space: str = "room",
        ctx_frames: int = 8,
        step_frames: int = 1,
        num_threads: int = 4,
        start_worker: bool = True,
    ) -> None:
        self._ckpt_path = Path(ckpt_path)
        self._sr = int(sr)
        self._ctx_frames = max(4, int(ctx_frames))
        self._step_frames = max(1, int(step_frames))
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

        self._z_lock = threading.Lock()
        self._z_ring: deque[np.ndarray] = deque(
            (_RAVE_REST_Z.copy() for _ in range(self._ctx_frames)),
            maxlen=self._ctx_frames,
        )
        self._target_z = _RAVE_REST_Z.copy()
        self._has_live_pose = False
        self._last_pose_wall = 0.0
        self._master_gain = 1.0
        self._muted = False

        self._pcm_lock = threading.Lock()
        self._pcm_queue: deque[np.ndarray] = deque(maxlen=8)
        self._pcm_cur = np.zeros(0, dtype=np.float32)
        self._prev_tail = np.zeros(128, dtype=np.float32)

        self.status: str = "init"
        self.error: str | None = None
        self.last_compute_ms: float = 0.0
        self.last_z: np.ndarray = _RAVE_REST_Z.copy()

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if start_worker:
            self._thread = threading.Thread(
                target=self._worker_loop, name="kinetic-rave-voice", daemon=True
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

    def push_state(self, state: KinematicState, energy: np.ndarray | None = None) -> None:
        """Accept a live kinematic state (works for mp_pose33, hand21, or face10)."""
        z, valid = pose_state_to_rave_z(state, energy)
        with self._z_lock:
            if valid:
                # Light temporal smoothing prevents abrupt latent jumps between camera frames
                self._target_z = (0.65 * self._target_z + 0.35 * z).astype(np.float32)
                self._has_live_pose = True
                self._last_pose_wall = time.monotonic()
            else:
                self._target_z = (0.85 * self._target_z + 0.15 * _RAVE_REST_Z).astype(np.float32)

    def _next_z_window(self) -> np.ndarray:
        """Advance latent ring by `step_frames` and return `(1, 8, ctx_frames + 1)` padded tensor."""
        with self._z_lock:
            stale = (not self._has_live_pose) or ((time.monotonic() - self._last_pose_wall) > 1.5)
            goal = _RAVE_REST_Z if stale else self._target_z
            prev = self._z_ring[-1]
            for k in range(1, self._step_frames + 1):
                alpha = k / float(self._step_frames)
                nxt = ((1.0 - alpha) * prev + alpha * goal).astype(np.float32)
                self._z_ring.append(nxt)
            self.last_z = self._z_ring[-1].copy()
            seq = np.stack(list(self._z_ring), axis=1)  # (8, ctx)
        # Repeat newest frame once as 1-frame right pad so emitted samples are strictly interior
        seq_pad = np.concatenate([seq, seq[:, -1:]], axis=1)
        return seq_pad[None, :, :].astype(np.float32)

    def _worker_loop(self) -> None:
        self.status = "loading"
        if not self._ckpt_path.exists():
            self.status = "error"
            self.error = f"RAVE checkpoint not found: {self._ckpt_path}"
            return
        try:
            import torch

            torch.set_num_threads(self._num_threads)
            model = torch.jit.load(str(self._ckpt_path), map_location="cpu").eval()
            with torch.no_grad():
                _ = model.decode(torch.zeros(1, RAVE_Z_DIM, self._ctx_frames + 1))
        except Exception as exc:
            self.status = "error"
            self.error = f"RAVE unavailable: {exc}"
            return

        self.status = "ready"
        chunk_s = (self._step_frames * RAVE_HOP) / float(RAVE_SR)
        fade_n = 128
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
                z_win = self._next_z_window()
                with torch.no_grad():
                    wav = model.decode(torch.from_numpy(z_win))[0, 0].cpu().numpy().astype(np.float32)
            except Exception as exc:
                self.status = "error"
                self.error = f"RAVE decode error: {exc}"
                return

            self.last_compute_ms = (time.perf_counter() - t0) * 1000.0
            n_emit = self._step_frames * RAVE_HOP
            seg = wav[-(n_emit + RAVE_HOP) : -RAVE_HOP].copy()

            if self._sr != RAVE_SR:
                n_out = int(round(len(seg) * (self._sr / float(RAVE_SR))))
                xp = np.linspace(0.0, 1.0, len(seg), dtype=np.float32)
                xq = np.linspace(0.0, 1.0, n_out, dtype=np.float32)
                seg = np.interp(xq, xp, seg).astype(np.float32)

            if len(seg) >= fade_n:
                seg[:fade_n] = self._prev_tail * fade_out + seg[:fade_n] * fade_in
                self._prev_tail = seg[-fade_n:].copy()

            with self._pcm_lock:
                self._pcm_queue.append(seg)

            elapsed = time.perf_counter() - t0
            if elapsed < chunk_s * 0.45:
                self._stop.wait(min(0.012, chunk_s * 0.45 - elapsed))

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
            out = np.tanh(out * np.float32(self._master_gain * 1.5)).astype(np.float32)

        with self._lock:
            out = self._reverb.process(out.astype(np.float64)).astype(np.float32)
            self._push_ring(out)
        return out

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
