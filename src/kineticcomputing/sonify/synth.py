"""Minimal sine-bank synthesizer with a simple multi-tap feedback delay tail."""

from __future__ import annotations

import threading
import numpy as np


_DEFAULT_DELAY_MS: tuple[float, ...] = (53.0, 79.0, 113.0, 151.0)
_MAX_DECAY = 0.92
_MIN_FREQ_HZ = 0.5
_GAIN_ZERO_EPS = 1e-6


def list_output_devices() -> list[tuple[int, str, int]]:
    """Return available audio output devices as (index, name, default_samplerate)."""
    try:
        import sounddevice as sd

        devices = sd.query_devices()
    except Exception:  # noqa: BLE001
        return []
    out: list[tuple[int, str, int]] = []
    for idx, dev in enumerate(devices):
        if int(dev.get("max_output_channels", 0)) > 0:
            out.append((idx, str(dev.get("name", f"Device {idx}")), int(dev.get("default_samplerate", 48000))))
    return out


class SimpleReverb:
    """Minimal parallel feedback delay lines with uniform scalar decay and mix."""

    def __init__(
        self,
        sr: int = 48000,
        mix: float = 0.35,
        decay: float = 0.55,
        delay_ms: tuple[float, ...] = _DEFAULT_DELAY_MS,
    ) -> None:
        if sr <= 0:
            raise ValueError(f"sr must be positive, got {sr}")
        if not delay_ms:
            raise ValueError("delay_ms must be non-empty")

        self._sr = int(sr)
        self._mix = float(np.clip(mix, 0.0, 1.0))
        self._decay = float(np.clip(decay, 0.0, _MAX_DECAY))

        lengths = [max(1, int(round(ms * self._sr / 1000.0))) for ms in delay_ms]
        self._buffers = [np.zeros(length, dtype=np.float32) for length in lengths]
        self._positions = [0 for _ in lengths]
        self._min_delay = min(lengths)

    @property
    def mix(self) -> float:
        return self._mix

    @mix.setter
    def mix(self, value: float) -> None:
        self._mix = float(np.clip(value, 0.0, 1.0))

    @property
    def decay(self) -> float:
        return self._decay

    @decay.setter
    def decay(self, value: float) -> None:
        self._decay = float(np.clip(value, 0.0, _MAX_DECAY))

    def reset(self) -> None:
        for buf in self._buffers:
            buf.fill(0.0)
        for i in range(len(self._positions)):
            self._positions[i] = 0

    def process(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float32)
        n_frames = x_arr.shape[0]
        if n_frames == 0:
            return np.zeros(0, dtype=np.float32)

        mix = np.float32(self._mix)
        dry_gain = np.float32(1.0 - self._mix)
        decay = np.float32(self._decay)
        inv_taps = np.float32(1.0 / len(self._buffers))

        if n_frames <= self._min_delay:
            return self._process_chunk(x_arr, mix, dry_gain, decay, inv_taps)

        out = np.empty(n_frames, dtype=np.float32)
        step = self._min_delay
        for start in range(0, n_frames, step):
            end = min(start + step, n_frames)
            out[start:end] = self._process_chunk(
                x_arr[start:end], mix, dry_gain, decay, inv_taps
            )
        return out

    def _process_chunk(
        self,
        chunk: np.ndarray,
        mix: np.float32,
        dry_gain: np.float32,
        decay: np.float32,
        inv_taps: np.float32,
    ) -> np.ndarray:
        m = chunk.shape[0]
        wet = np.zeros(m, dtype=np.float32)

        for i, buf in enumerate(self._buffers):
            length = buf.shape[0]
            pos = self._positions[i]
            end = pos + m

            if end <= length:
                delayed = buf[pos:end].copy()
                buf[pos:end] = chunk + decay * delayed
                self._positions[i] = 0 if end == length else end
            else:
                first = length - pos
                second = m - first
                delayed = np.empty(m, dtype=np.float32)
                delayed[:first] = buf[pos:]
                delayed[first:] = buf[:second]
                updated = chunk + decay * delayed
                buf[pos:] = updated[:first]
                buf[:second] = updated[first:]
                self._positions[i] = second

            wet += delayed

        wet *= inv_taps
        return dry_gain * chunk + mix * wet


class VoiceBank:
    """Thread-safe bank of phase-continuous sine oscillators with simple reverb."""

    def __init__(
        self,
        n_voices: int,
        sr: int = 48000,
        slew_ms: float = 15.0,
        reverb_mix: float = 0.35,
        reverb_decay: float = 0.55,
    ) -> None:
        if n_voices <= 0:
            raise ValueError(f"n_voices must be positive, got {n_voices}")
        if sr <= 0:
            raise ValueError(f"sr must be positive, got {sr}")
        if slew_ms < 0.0:
            raise ValueError(f"slew_ms must be non-negative, got {slew_ms}")

        self._n_voices = int(n_voices)
        self._sr = int(sr)
        self._max_freq = self._sr * 0.45
        self._slew_samples = slew_ms * self._sr / 1000.0
        self._norm_scale = float(1.0 / np.sqrt(self._n_voices))

        self._lock = threading.Lock()
        self._target_freqs = np.full(self._n_voices, 220.0, dtype=np.float64)
        self._target_gains = np.zeros(self._n_voices, dtype=np.float64)

        self._cur_freqs = np.full(self._n_voices, 220.0, dtype=np.float64)
        self._cur_gains = np.zeros(self._n_voices, dtype=np.float64)
        self._phases = np.zeros(self._n_voices, dtype=np.float64)

        self._reverb = SimpleReverb(sr=self._sr, mix=reverb_mix, decay=reverb_decay)

    @property
    def n_voices(self) -> int:
        return self._n_voices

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

    def set_targets(self, freqs_hz: np.ndarray, gains: np.ndarray) -> None:
        freqs = np.asarray(freqs_hz, dtype=np.float64)
        g = np.asarray(gains, dtype=np.float64)
        if freqs.shape != (self._n_voices,) or g.shape != (self._n_voices,):
            raise ValueError(
                f"Expected arrays of shape ({self._n_voices},), "
                f"got {freqs.shape} and {g.shape}"
            )

        freqs = np.nan_to_num(
            freqs, nan=_MIN_FREQ_HZ, posinf=self._max_freq, neginf=_MIN_FREQ_HZ
        )
        freqs = np.clip(freqs, _MIN_FREQ_HZ, self._max_freq)

        g = np.nan_to_num(g, nan=0.0, posinf=1.0, neginf=0.0)
        g = np.clip(g, 0.0, 1.0)

        with self._lock:
            self._target_freqs = freqs
            self._target_gains = g

    def reset(self) -> None:
        with self._lock:
            self._target_freqs.fill(220.0)
            self._target_gains.fill(0.0)
            self._cur_freqs.fill(220.0)
            self._cur_gains.fill(0.0)
            self._phases.fill(0.0)
            self._reverb.reset()

    def render(self, n_frames: int) -> np.ndarray:
        if n_frames <= 0:
            return np.zeros(0, dtype=np.float32)

        with self._lock:
            target_freqs = self._target_freqs.copy()
            target_gains = self._target_gains.copy()

        # Snap silent voices directly to their target pitch before fading in.
        silent = self._cur_gains == 0.0
        cur_freqs = np.where(silent, target_freqs, self._cur_freqs)
        cur_gains = self._cur_gains

        if self._slew_samples <= 0.0:
            ramp = np.ones(n_frames, dtype=np.float64)
        else:
            ramp = np.minimum(
                1.0,
                np.arange(1, n_frames + 1, dtype=np.float64) / self._slew_samples,
            )

        freqs_block = cur_freqs[:, None] + (target_freqs - cur_freqs)[:, None] * ramp[None, :]
        gains_block = cur_gains[:, None] + (target_gains - cur_gains)[:, None] * ramp[None, :]

        end_freqs = freqs_block[:, -1]
        end_gains = gains_block[:, -1]
        end_gains = np.where(
            (target_gains == 0.0) & (end_gains < _GAIN_ZERO_EPS), 0.0, end_gains
        )

        self._cur_freqs = end_freqs
        self._cur_gains = end_gains

        dphi = (2.0 * np.pi / self._sr) * freqs_block
        phases = self._phases[:, None] + np.cumsum(dphi, axis=1)
        self._phases = np.mod(phases[:, -1], 2.0 * np.pi)

        dry = np.sum(np.sin(phases) * gains_block, axis=0) * self._norm_scale
        wet_dry = self._reverb.process(dry.astype(np.float32))
        return np.tanh(wet_dry * np.float32(0.9)).astype(np.float32, copy=False)


class AudioEngine:
    """Thin sounddevice output stream wrapper around a VoiceBank."""

    def __init__(
        self,
        bank: VoiceBank,
        blocksize: int = 512,
        device: int | None = None,
    ) -> None:
        self.bank = bank
        self.blocksize = int(blocksize)
        self.device = device
        self.error: str | None = None
        self._stream = None

    @property
    def device_name(self) -> str:
        if self.device is None:
            return "default"
        for idx, name, _sr in list_output_devices():
            if idx == self.device:
                return name
        return f"dev {self.device}"

    def switch_device(self, device: int | None) -> bool:
        """Switch output device live (stops current stream and starts on the new device)."""
        self.stop()
        self.device = device
        return self.start()

    def start(self) -> bool:
        if self._stream is not None:
            return True

        try:
            import sounddevice as sd

            def _callback(outdata, frames, _time_info, _status) -> None:
                outdata[:, 0] = self.bank.render(frames)

            stream = sd.OutputStream(
                samplerate=self.bank.sr,
                blocksize=self.blocksize,
                device=self.device,
                channels=1,
                dtype="float32",
                callback=_callback,
            )
            stream.start()
            self._stream = stream
            self.error = None
            return True
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)
            self._stream = None
            return False

    def stop(self) -> None:
        stream = self._stream
        if stream is None:
            return
        try:
            stream.stop()
            stream.close()
        finally:
            self._stream = None

    def __enter__(self) -> AudioEngine:
        self.start()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.stop()
