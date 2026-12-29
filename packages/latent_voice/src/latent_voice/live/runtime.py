"""Live sensorimotor runtime: streaming RAVE plant + SensorimotorPCN cortex.

Owns the turn state machine (`IDLE`, `LISTENING`, `THINKING`, `SPEAKING`),
knot compression/interpolation for compact LLM belief I/O, internal reafference
aligned by the codec's causal `roundtrip_lag`, and 23.4375 Hz telemetry broadcast.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable

import numpy as np
import torch

from latent_voice.pcn import SensorimotorPCN


def load_pcn_checkpoint(path: str | Path) -> SensorimotorPCN:
    """Load a `SensorimotorPCN` saved by Act IV/V (`pcn_beat_m1.pt`)."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    pcn = SensorimotorPCN(
        latent_dim=int(ckpt.get("latent_dim", 8)),
        hidden_dim=int(ckpt.get("hidden_dim", 16)),
    )
    pcn.load_state_dict(ckpt["state_dict"], strict=True)
    pcn.eval()
    return pcn


def compress_knots(
    traj: np.ndarray,
    hz: float,
    target_hz: float = 5.0,
    max_knots: int = 24,
) -> list[dict[str, Any]]:
    """Downsample a `(T, D)` trajectory into compact `[{"t": sec, "v": [...]}]` knots."""
    arr = np.asarray(traj, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return []
    T = arr.shape[0]
    if T == 1:
        return [{"t": 0.0, "v": [round(float(x), 4) for x in arr[0]]}]

    dur = (T - 1) / float(hz)
    n_knots = max(2, min(T, max_knots, int(round(dur * target_hz)) + 1))
    idxs = np.unique(np.round(np.linspace(0, T - 1, n_knots)).astype(int))
    return [
        {
            "t": round(float(i) / float(hz), 3),
            "v": [round(float(x), 4) for x in arr[i]],
        }
        for i in idxs
    ]


def interpolate_knots(
    knots: list[dict[str, Any]],
    duration_s: float,
    hz: float,
    dim: int,
) -> np.ndarray:
    """Linearly interpolate `[{"t": sec, "v": [...]}]` (or `x` key) to `(T, dim)`."""
    T = max(2, int(round(float(duration_s) * float(hz))))
    if not knots:
        return np.zeros((T, dim), dtype=np.float32)

    parsed: list[tuple[float, np.ndarray]] = []
    for k in knots:
        vec_raw = k["v"] if "v" in k else k["x"]
        vec = np.asarray(vec_raw, dtype=np.float32).reshape(-1)
        if vec.size != dim:
            raise ValueError(f"Knot vector dim {vec.size} != expected {dim}")
        parsed.append((float(k["t"]), vec))
    parsed.sort(key=lambda item: item[0])

    ts = np.array([p[0] for p in parsed], dtype=np.float64)
    vs = np.stack([p[1] for p in parsed], axis=0)  # (K, dim)
    grid = np.linspace(0.0, max(float(duration_s), 1.0 / hz), T, dtype=np.float64)
    out = np.empty((T, dim), dtype=np.float32)
    for d in range(dim):
        out[:, d] = np.interp(grid, ts, vs[:, d])
    return out


def _block_telemetry(block: np.ndarray) -> tuple[float, float, list[float], list[float]]:
    """Compute `(rms, rms_db, wave_32, spec_32)` from one 2048-sample mono block."""
    w = np.asarray(block, dtype=np.float32).reshape(-1)
    rms = float(np.sqrt(np.mean(w * w))) if w.size else 0.0
    rms_db = float(20.0 * np.log10(max(rms, 1e-6)))

    # 32-bin peak-signed waveform preview
    if w.size >= 32:
        chunks = w[: (w.size // 32) * 32].reshape(32, -1)
        idx = np.argmax(np.abs(chunks), axis=1)
        wave_32 = [round(float(chunks[i, idx[i]]), 4) for i in range(32)]
    else:
        wave_32 = [0.0] * 32

    # 32 log-spaced spectral bins (0..1 normalized for canvas)
    if w.size >= 64:
        win = np.hanning(w.size).astype(np.float32)
        mag = np.abs(np.fft.rfft(w * win)) + 1e-6
        log_mag = np.log10(mag)
        edges = np.unique(
            np.geomspace(1, len(log_mag) - 1, 33).astype(int)
        )
        bins: list[float] = []
        for a, b in zip(edges[:-1], edges[1:]):
            val = float(np.mean(log_mag[a : max(a + 1, b)]))
            # Map roughly [-3.5, +1.5] -> [0, 1]
            bins.append(round(float(np.clip((val + 3.5) / 5.0, 0.0, 1.0)), 3))
        while len(bins) < 32:
            bins.append(0.0)
        spec_32 = bins[:32]
    else:
        spec_32 = [0.0] * 32

    return rms, rms_db, wave_32, spec_32


@dataclass
class UtteranceRecord:
    """Compact structured record of a heard human turn or spoken agent turn."""

    id: int
    kind: str  # "human" | "agent" | "imitation"
    created_at: float
    duration_s: float
    n_frames: int
    rms_db: float
    pred_error_mse: float
    cycle_mse: float
    free_energy: float
    x_knots: list[dict[str, Any]]
    z_knots: list[dict[str, Any]]
    z_heard_knots: list[dict[str, Any]] = field(default_factory=list)
    x_traj: np.ndarray | None = field(default=None, repr=False)
    z_traj: np.ndarray | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "created_at": round(self.created_at, 3),
            "duration_s": round(self.duration_s, 3),
            "n_frames": self.n_frames,
            "rms_db": round(self.rms_db, 2),
            "pred_error_mse": round(self.pred_error_mse, 5),
            "cycle_mse": round(self.cycle_mse, 5),
            "free_energy": round(self.free_energy, 5),
            "x_knots": self.x_knots,
            "z_knots": self.z_knots,
            "z_heard_knots": self.z_heard_knots,
        }


class LiveLatentEngine:
    """Real-time RAVE + SensorimotorPCN duplex engine."""

    def __init__(
        self,
        codec: Any,
        pcn: SensorimotorPCN,
        audio: Any,
        vad_enabled: bool = False,
        vad_threshold_db: float = -36.0,
        vad_hangover_frames: int = 12,
        perceive_steps: int = 20,
        acoustic_cortex: Any | None = None,
        acoustic_cortex_path: str | Path | None = None,
    ) -> None:
        self.codec = codec
        self.pcn = pcn
        self.acoustic_cortex = acoustic_cortex
        self.acoustic_cortex_path = str(acoustic_cortex_path) if acoustic_cortex_path else None
        self.audio = audio
        self.sr = int(codec.sr)
        self.hop = int(codec.hop)
        self.hz = float(self.sr) / float(self.hop)
        self.latent_dim = int(codec.latent_dim)
        self.hidden_dim = int(pcn.hidden_dim)

        self.vad_enabled = vad_enabled
        self.vad_threshold_db = float(vad_threshold_db)
        self.vad_hangover_frames = int(vad_hangover_frames)
        self.perceive_steps = int(perceive_steps)

        self._mode = "IDLE"
        self._ptt_active = False
        self._vad_silence = 0
        self._state_lock = threading.Lock()
        self._codec_lock = threading.Lock()

        # Live streaming belief state
        self._x_live = torch.zeros(1, self.hidden_dim, dtype=torch.float32)
        self._cap_z: list[np.ndarray] = []
        self._cap_rms: list[float] = []
        self._speak_meta: deque[tuple[np.ndarray, np.ndarray]] = deque()
        self._last_out_block = np.zeros(self.hop, dtype=np.float32)
        self._last_out_playing = False

        # Utterance history + waiters for MCP `listen()`
        self._next_id = 1
        self._utterances: deque[UtteranceRecord] = deque(maxlen=50)
        self._human_cond = threading.Condition()

        # Subscribers for 23.44 Hz telemetry frames & utterance events
        self._subs_lock = threading.Lock()
        self._subs: list[Callable[[dict[str, Any]], None]] = []

        self._running = False
        self._worker: threading.Thread | None = None
        self._last_frame: dict[str, Any] | None = None
        self.audio.set_out_observer(self._on_out_block)

    def _on_out_block(self, blk: np.ndarray, playing: bool) -> None:
        self._last_out_block = blk
        self._last_out_playing = playing

    def subscribe(self, cb: Callable[[dict[str, Any]], None]) -> None:
        with self._subs_lock:
            self._subs.append(cb)

    def unsubscribe(self, cb: Callable[[dict[str, Any]], None]) -> None:
        with self._subs_lock:
            if cb in self._subs:
                self._subs.remove(cb)

    def _emit(self, payload: dict[str, Any]) -> None:
        with self._subs_lock:
            subs = list(self._subs)
        for cb in subs:
            try:
                cb(payload)
            except Exception:
                pass

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self.audio.start()
        self._worker = threading.Thread(
            target=self._loop, name="latent-voice-engine", daemon=True
        )
        self._worker.start()

    def stop(self) -> None:
        self._running = False
        self.audio.stop()
        if self._worker is not None:
            self._worker.join(timeout=1.5)
            self._worker = None

    def set_ptt(self, active: bool) -> dict[str, Any]:
        finalize = False
        with self._state_lock:
            if active and not self._ptt_active:
                self.audio.clear_playback()
                self._speak_meta.clear()
                self._cap_z.clear()
                self._cap_rms.clear()
                self._ptt_active = True
                self._mode = "LISTENING"
            elif not active and self._ptt_active:
                self._ptt_active = False
                finalize = True
        if finalize:
            self._finalize_human_utterance()
        return self.get_state()

    def set_vad(self, enabled: bool, threshold_db: float | None = None) -> dict[str, Any]:
        with self._state_lock:
            self.vad_enabled = bool(enabled)
            if threshold_db is not None:
                self.vad_threshold_db = float(threshold_db)
            if not self.vad_enabled and not self._ptt_active and self._mode == "LISTENING":
                self._mode = "IDLE"
        return self.get_state()

    def _loop(self) -> None:
        while self._running:
            try:
                block = self.audio.mic_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            self.process_mic_block(block)

    def process_mic_block(self, block: np.ndarray) -> dict[str, Any]:
        """Process one 2048-sample mic frame (23.4375 Hz) and emit telemetry."""
        mic_rms, mic_db, mic_wave, mic_spec = _block_telemetry(block)
        playing = self.audio.is_playing or self._last_out_playing

        finalize_vad = False
        with self._state_lock:
            if playing and not self._ptt_active:
                self._mode = "SPEAKING"
            elif self._mode == "SPEAKING" and not playing:
                self._mode = "IDLE"
                self._speak_meta.clear()

            if self.vad_enabled and not self._ptt_active and self._mode != "SPEAKING":
                if mic_db >= self.vad_threshold_db:
                    if self._mode != "LISTENING":
                        self._cap_z.clear()
                        self._cap_rms.clear()
                        self._mode = "LISTENING"
                    self._vad_silence = 0
                elif self._mode == "LISTENING":
                    self._vad_silence += 1
                    if self._vad_silence >= self.vad_hangover_frames:
                        finalize_vad = True
            mode = self._mode

        z_in_vec = np.zeros(self.latent_dim, dtype=np.float32)
        z_hat_vec = np.zeros(self.latent_dim, dtype=np.float32)
        z_heard_vec = np.zeros(self.latent_dim, dtype=np.float32)
        fe = 0.0

        if mode == "SPEAKING":
            out_rms, out_db, out_wave, out_spec = _block_telemetry(self._last_out_block)
            if self._speak_meta:
                zh, zr = self._speak_meta.popleft()
                z_hat_vec = zh
                z_heard_vec = zr
                fe = float(0.5 * np.mean((zr - zh) ** 2))
            frame = {
                "kind": "frame",
                "t": round(time.time(), 3),
                "mode": mode,
                "rms_db": round(out_db, 2),
                "mic_db": round(mic_db, 2),
                "wave": out_wave,
                "spec": out_spec,
                "z_in": [0.0] * min(4, self.latent_dim),
                "z_hat": [round(float(v), 3) for v in z_hat_vec[:4]],
                "z_heard": [round(float(v), 3) for v in z_heard_vec[:4]],
                "free_energy": round(fe, 4),
            }
        else:
            # Encode live mic frame through RAVE ear under lock
            with self._codec_lock:
                z_blk = self.codec.encode(block)
            if z_blk.ndim == 2 and z_blk.shape[0] > 0:
                z_in_vec = np.asarray(z_blk[-1], dtype=np.float32)

            # Fast 3-step incremental PCN belief tracking for live visual trace
            z_t = torch.as_tensor(z_in_vec, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                for _ in range(3):
                    z_hat_t = self.pcn.predict(self._x_live)
                    e_s = self.pcn.precision_sensory * (z_t - z_hat_t)
                    h = torch.tanh(self._x_live)
                    dx = (e_s @ self.pcn.W_g) * (1.0 - h * h) - self.pcn.precision_prior * self._x_live
                    self._x_live = self._x_live + self.pcn.lr_x * dx
                z_hat_t = self.pcn.predict(self._x_live)
                z_hat_vec = z_hat_t[0].numpy()
                fe = float(0.5 * (z_t - z_hat_t).pow(2).mean())

            if mode == "LISTENING":
                self._cap_z.append(z_in_vec.copy())
                self._cap_rms.append(mic_rms)

            frame = {
                "kind": "frame",
                "t": round(time.time(), 3),
                "mode": mode,
                "rms_db": round(mic_db, 2),
                "mic_db": round(mic_db, 2),
                "wave": mic_wave,
                "spec": mic_spec,
                "z_in": [round(float(v), 3) for v in z_in_vec[:4]],
                "z_hat": [round(float(v), 3) for v in z_hat_vec[:4]],
                "z_heard": [0.0] * min(4, self.latent_dim),
                "free_energy": round(fe, 4),
            }

        self._last_frame = frame
        self._emit(frame)
        if finalize_vad:
            self._finalize_human_utterance()
        return frame

    def _finalize_human_utterance(self) -> UtteranceRecord | None:
        with self._state_lock:
            zs = list(self._cap_z)
            rmss = list(self._cap_rms)
            self._cap_z.clear()
            self._cap_rms.clear()
            self._vad_silence = 0
            self._mode = "THINKING" if len(zs) >= 2 else "IDLE"

        if len(zs) < 2:
            return None

        z_arr = np.stack(zs, axis=0).astype(np.float32)  # (T, D)
        z_t = torch.as_tensor(z_arr, dtype=torch.float32)
        x_settled, z_hat, mse_hist = self.pcn.perceive(
            z_t, n_steps=self.perceive_steps, learn_weights=False, trim=1
        )
        x_np = x_settled.detach().cpu().numpy().astype(np.float32)
        final_mse = float(mse_hist[-1]) if mse_hist else 0.0
        mean_rms = float(np.sqrt(np.mean(np.square(rmss)))) if rmss else 0.0
        rms_db = float(20.0 * np.log10(max(mean_rms, 1e-6)))

        with self._human_cond:
            rec = UtteranceRecord(
                id=self._next_id,
                kind="human",
                created_at=time.time(),
                duration_s=len(zs) / self.hz,
                n_frames=len(zs),
                rms_db=rms_db,
                pred_error_mse=final_mse,
                cycle_mse=0.0,
                free_energy=0.5 * self.pcn.precision_sensory * final_mse,
                x_knots=compress_knots(x_np, self.hz),
                z_knots=compress_knots(z_arr, self.hz),
                x_traj=x_np,
                z_traj=z_arr,
            )
            self._next_id += 1
            self._utterances.append(rec)
            with self._state_lock:
                if self._mode == "THINKING":
                    self._mode = "IDLE"
            self._human_cond.notify_all()

        self._emit({"kind": "utterance", "utterance": rec.to_dict()})
        return rec

    def wait_for_utterance(
        self, timeout_s: float = 15.0, after_id: int | None = None
    ) -> UtteranceRecord | None:
        """Block until a human utterance with `id > after_id` completes (or timeout)."""
        deadline = time.monotonic() + float(timeout_s)
        with self._human_cond:
            if after_id is None:
                latest_human = self._latest_human_unlocked()
                after_id = latest_human.id if latest_human is not None else 0
            while True:
                latest = self._latest_human_unlocked()
                if latest is not None and latest.id > after_id:
                    return latest
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                self._human_cond.wait(timeout=rem)

    def _latest_human_unlocked(self) -> UtteranceRecord | None:
        for rec in reversed(self._utterances):
            if rec.kind == "human":
                return rec
        return None

    def speak_knots(
        self,
        x_knots: list[dict[str, Any]],
        duration_s: float = 1.5,
        settle_steps: int = 0,
        learn_weights: bool = False,
    ) -> UtteranceRecord:
        """Synthesize latent belief knots via PCN + RAVE, play live, and self-hear."""
        target_dim = (
            int(self.acoustic_cortex.x_dim)
            if self.acoustic_cortex is not None
            else self.hidden_dim
        )
        norm_knots: list[dict[str, Any]] = []
        for k in x_knots:
            vec_raw = k["v"] if "v" in k else k["x"]
            vec = np.asarray(vec_raw, dtype=np.float32).reshape(-1)
            if vec.size > target_dim:
                vec = vec[:target_dim]
            elif vec.size < target_dim:
                vec = np.pad(vec, (0, target_dim - vec.size))
            norm_knots.append({"t": k["t"], "x": vec.tolist()})
        x_np = interpolate_knots(norm_knots, duration_s, self.hz, target_dim)
        x_t = torch.as_tensor(x_np, dtype=torch.float32)
        x_prior = x_t.clone()
        motor = torch.zeros(x_t.shape[0], self.latent_dim, dtype=torch.float32)

        with self._codec_lock:
            if self.acoustic_cortex is not None:
                ac_dim = int(self.acoustic_cortex.x_dim)
                x_ac = x_np[:, :ac_dim] if x_np.shape[1] >= ac_dim else np.pad(
                    x_np, ((0, 0), (0, ac_dim - x_np.shape[1]))
                )
                z_hat_np = self.acoustic_cortex.predict_z(x_ac)
                z_out_np = np.clip(z_hat_np, -3.5, 3.5).astype(np.float32)
            else:
                for s in range(int(settle_steps)):
                    x_t, motor, _ = self.pcn.settle_step(
                        step=s,
                        x=x_t,
                        x_prior=x_prior,
                        motor_offset=motor,
                        plant_fn=self.codec.plant,
                        learn_weights=learn_weights,
                    )
                z_hat_t = self.pcn.predict(x_t)
                z_out_t = torch.clamp(z_hat_t + motor, -3.5, 3.5)
                z_out_np = z_out_t.detach().cpu().numpy().astype(np.float32)
                z_hat_np = z_hat_t.detach().cpu().numpy().astype(np.float32)

            T_orig = len(z_out_np)
            if hasattr(self.codec, "decode_clean") and hasattr(self.codec, "encode_clean"):
                wav = self.codec.decode_clean(z_out_np)
                z_heard_full = self.codec.encode_clean(wav)
                z_heard_np = np.asarray(z_heard_full[:T_orig], dtype=np.float32)
            else:
                lag = int(getattr(self.codec, "roundtrip_lag", 0))
                if lag > 0:
                    z_pad = np.concatenate(
                        [z_out_np, np.repeat(z_out_np[-1:], lag, axis=0)], axis=0
                    )
                else:
                    z_pad = z_out_np
                wav_full = self.codec.decode(z_pad)
                z_heard_full = self.codec.encode(wav_full)
                z_heard_np = np.asarray(z_heard_full[lag : lag + T_orig], dtype=np.float32)
                wav = wav_full[: T_orig * self.hop]

        T = min(T_orig, len(z_heard_np))
        if self.acoustic_cortex is not None and getattr(self.acoustic_cortex, "has_trained_ear", False):
            x_heard_np = self.acoustic_cortex.predict_x(z_heard_np[:T])
            x_ref = x_np[:T, : x_heard_np.shape[1]]
            pred_mse = float(np.mean((x_heard_np[:T] - x_ref) ** 2))
        else:
            pred_mse = float(np.mean((z_heard_np[:T] - z_hat_np[:T]) ** 2))
        cyc_mse = float(np.mean((z_heard_np[:T] - z_out_np[:T]) ** 2))
        fe = float(0.5 * self.pcn.precision_sensory * pred_mse)
        rms = float(np.sqrt(np.mean(wav * wav))) if wav.size else 0.0
        rms_db = float(20.0 * np.log10(max(rms, 1e-6)))

        with self._state_lock:
            self._speak_meta.clear()
            for i in range(T):
                self._speak_meta.append((z_hat_np[i], z_heard_np[i]))
            self._mode = "SPEAKING"
        self.audio.enqueue_playback(wav)

        with self._human_cond:
            rec = UtteranceRecord(
                id=self._next_id,
                kind="agent",
                created_at=time.time(),
                duration_s=T / self.hz,
                n_frames=T,
                rms_db=rms_db,
                pred_error_mse=pred_mse,
                cycle_mse=cyc_mse,
                free_energy=fe,
                x_knots=compress_knots(x_t.detach().cpu().numpy(), self.hz),
                z_knots=compress_knots(z_out_np[:T], self.hz),
                z_heard_knots=compress_knots(z_heard_np[:T], self.hz),
                x_traj=x_t.detach().cpu().numpy().astype(np.float32),
                z_traj=z_out_np[:T],
            )
            self._next_id += 1
            self._utterances.append(rec)

        self._emit({"kind": "utterance", "utterance": rec.to_dict()})
        return rec

    def imitate_last(
        self,
        steps: int = 5,
        use_jacobian: bool = True,
    ) -> UtteranceRecord:
        """Actively imitate the most recent heard human utterance via `PCN.imitate_step`."""
        with self._human_cond:
            src = self._latest_human_unlocked()
        if src is None or src.x_traj is None or src.z_traj is None:
            raise ValueError("No human utterance recorded yet to imitate")

        x_intent = torch.as_tensor(src.x_traj, dtype=torch.float32)
        z_target = torch.as_tensor(src.z_traj, dtype=torch.float32)
        motor = torch.zeros_like(z_target)

        last_res = None
        with self._codec_lock:
            for s in range(max(1, int(steps))):
                motor, last_res = self.pcn.imitate_step(
                    step=s,
                    x_intent=x_intent,
                    z_target=z_target,
                    motor_offset=motor,
                    plant_fn=self.codec.plant,
                    trim=1,
                    use_jacobian=use_jacobian,
                )
            assert last_res is not None
            z_out_np = last_res.z_out.detach().cpu().numpy().astype(np.float32)
            z_hat_np = last_res.z_hat.detach().cpu().numpy().astype(np.float32)
            z_heard_np = last_res.z_heard.detach().cpu().numpy().astype(np.float32)
            wav = self.codec.decode(z_out_np)[: len(z_out_np) * self.hop]

        rms = float(np.sqrt(np.mean(wav * wav))) if wav.size else 0.0
        rms_db = float(20.0 * np.log10(max(rms, 1e-6)))
        T = min(len(z_out_np), len(z_heard_np))

        with self._state_lock:
            self._speak_meta.clear()
            for i in range(T):
                self._speak_meta.append((z_hat_np[i], z_heard_np[i]))
            self._mode = "SPEAKING"
        self.audio.enqueue_playback(wav)

        with self._human_cond:
            rec = UtteranceRecord(
                id=self._next_id,
                kind="imitation",
                created_at=time.time(),
                duration_s=T / self.hz,
                n_frames=T,
                rms_db=rms_db,
                pred_error_mse=last_res.pred_error_mse,
                cycle_mse=last_res.cycle_mse,
                free_energy=last_res.free_energy,
                x_knots=compress_knots(src.x_traj, self.hz),
                z_knots=compress_knots(z_out_np[:T], self.hz),
                z_heard_knots=compress_knots(z_heard_np[:T], self.hz),
                x_traj=src.x_traj,
                z_traj=z_out_np[:T],
            )
            self._next_id += 1
            self._utterances.append(rec)

        self._emit({"kind": "utterance", "utterance": rec.to_dict()})
        return rec

    def recent_utterances(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._human_cond:
            items = list(self._utterances)[-int(limit) :]
        return [u.to_dict() for u in items]

    def get_state(self) -> dict[str, Any]:
        with self._state_lock:
            mode = self._mode
            ptt = self._ptt_active
            vad = self.vad_enabled
            vad_db = self.vad_threshold_db
        with self._human_cond:
            n_utt = len(self._utterances)
            last_utt = self._utterances[-1].to_dict() if self._utterances else None
        return {
            "mode": mode,
            "ptt_active": ptt,
            "vad_enabled": vad,
            "vad_threshold_db": vad_db,
            "audio": {
                "sr": self.sr,
                "hop": self.hop,
                "hz": round(self.hz, 4),
                "running": self.audio.is_running,
                "playing": self.audio.is_playing,
                "dummy": self.audio.cfg.dummy,
            },
            "live_frame": self._last_frame,
            "codec": {
                "latent_dim": self.latent_dim,
                "roundtrip_lag": int(getattr(self.codec, "roundtrip_lag", 0)),
            },
            "acoustic_cortex": {
                "loaded": self.acoustic_cortex is not None,
                "x_dim": int(self.acoustic_cortex.x_dim) if self.acoustic_cortex is not None else None,
                "model_name": str(getattr(self.acoustic_cortex, "model_name", ""))
                if self.acoustic_cortex is not None
                else "",
                "has_trained_ear": bool(getattr(self.acoustic_cortex, "has_trained_ear", False))
                if self.acoustic_cortex is not None
                else False,
                "words": list(getattr(self.acoustic_cortex, "calibrated_words", []))
                if self.acoustic_cortex is not None
                else [],
                "path": self.acoustic_cortex_path,
            },
            "pcn": {
                "hidden_dim": self.hidden_dim,
                "W_g_norm": round(float(self.pcn.W_g.norm()), 4),
                "J_plant_diag": [
                    round(float(v), 3) for v in torch.diag(self.pcn.J_plant).tolist()
                ],
            },
            "utterance_count": n_utt,
            "last_utterance": last_utt,
        }
