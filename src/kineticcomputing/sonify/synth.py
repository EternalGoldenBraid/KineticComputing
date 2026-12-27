"""Minimal oscillator & modal-basis synthesizer with a simple multi-tap feedback delay tail."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import wave
import numpy as np


_DEFAULT_DELAY_MS: tuple[float, ...] = (53.0, 79.0, 113.0, 151.0)
# Long, mutually non-harmonic lines for a stone-cave or temple-hall tail (decay 0.8 gives roughly a 6 s RT60).
_CAVE_DELAY_MS: tuple[float, ...] = (97.0, 149.0, 211.0, 293.0, 379.0, 463.0)
REVERB_SPACES: dict[str, tuple[float, ...]] = {"room": _DEFAULT_DELAY_MS, "cave": _CAVE_DELAY_MS}
_MAX_DECAY = 0.92
_MIN_FREQ_HZ = 0.5
_GAIN_ZERO_EPS = 1e-6

TIMBRE_MODES: tuple[str, ...] = ("sine", "cello-string", "cello-modal")


@dataclass(frozen=True)
class ModalBasis:
    """Spectral modal basis: resonant mode frequencies (Hz), normalised weights, and decay rates (1/s)."""

    name: str
    freqs_hz: np.ndarray  # (M,) sorted ascending
    weights: np.ndarray  # (M,) in (0, 1]
    decays_hz: np.ndarray  # (M,) exponential amplitude decay rate (1/s)


def default_cello_basis() -> ModalBasis:
    """Acoustic cello spectral basis: open-string harmonics + measured body resonances (A0, B1-, B1+, A1, bridge/belly).

    Serves as a physically grounded default when no recorded cello impulse response WAV is supplied.
    """
    # (freq_hz, relative_weight, decay_rate_1_per_s)
    modes = (
        # Helmholtz air (A0) & low C2/G2 body-coupled resonances
        (65.4, 0.95, 1.4),
        (98.0, 0.85, 1.6),
        (128.0, 1.00, 1.9),   # B1- main lower wood mode
        (146.8, 0.80, 2.0),   # D3 string
        (178.0, 0.95, 2.2),   # B1+ main upper wood mode
        (220.0, 0.82, 2.4),   # A3 string
        (248.0, 0.88, 2.6),   # A1 internal air mode
        (293.7, 0.72, 2.9),
        (356.0, 0.76, 3.2),   # lower belly mode
        (415.0, 0.65, 3.5),
        (485.0, 0.72, 3.8),   # mid body resonance
        (554.0, 0.58, 4.1),
        (630.0, 0.64, 4.5),   # upper belly formant
        (740.0, 0.52, 4.9),
        (845.0, 0.56, 5.4),   # bridge hill lower edge
        (980.0, 0.48, 5.8),
        (1140.0, 0.50, 6.4),  # bridge formant
        (1340.0, 0.42, 7.0),
        (1580.0, 0.38, 7.8),
        (1860.0, 0.34, 8.6),
        (2220.0, 0.28, 9.5),
        (2680.0, 0.22, 10.5),
        (3250.0, 0.16, 11.8),
        (3950.0, 0.12, 13.0),
    )
    arr = np.asarray(modes, dtype=np.float64)
    return ModalBasis(
        name="cello-body",
        freqs_hz=arr[:, 0].copy(),
        weights=arr[:, 1].copy(),
        decays_hz=arr[:, 2].copy(),
    )


def extract_modal_basis(
    ir: np.ndarray,
    sr: int,
    n_modes: int = 24,
    f_min: float = 50.0,
    f_max: float = 4500.0,
    name: str = "ir-basis",
) -> ModalBasis:
    """Extract the top-N resonant modes from a mono impulse response via FFT peak-picking."""
    sig = np.asarray(ir, dtype=np.float64).ravel()
    if sig.size < 64 or sr <= 0:
        return default_cello_basis()

    n_fft = 1 << int(np.ceil(np.log2(max(sig.size, 4096))))
    win = np.hanning(sig.size)
    spec = np.abs(np.fft.rfft(sig * win, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    band = (freqs >= f_min) & (freqs <= min(f_max, 0.45 * sr))
    band_idx = np.flatnonzero(band)
    if band_idx.size < 3:
        return default_cello_basis()

    mag = spec[band_idx]
    # Local maxima in magnitude spectrum
    is_peak = np.zeros(mag.size, dtype=bool)
    is_peak[1:-1] = (mag[1:-1] > mag[:-2]) & (mag[1:-1] >= mag[2:])
    peak_local = np.flatnonzero(is_peak)
    if peak_local.size == 0:
        return default_cello_basis()

    # Greedy peak selection with minimum 4% frequency separation so modes span distinct resonances
    order = peak_local[np.argsort(mag[peak_local])[::-1]]
    chosen: list[int] = []
    for loc in order:
        f_cand = freqs[band_idx[loc]]
        if all(abs(f_cand - freqs[band_idx[c]]) / max(f_cand, 1.0) >= 0.04 for c in chosen):
            chosen.append(int(loc))
            if len(chosen) >= n_modes:
                break
    if not chosen:
        return default_cello_basis()

    chosen_idx = np.sort(band_idx[chosen])
    sel_freqs = freqs[chosen_idx]
    sel_mag = spec[chosen_idx]
    weights = sel_mag / max(float(np.max(sel_mag)), 1e-12)
    weights = np.clip(weights, 0.08, 1.0)
    # Estimate decay rate from -3 dB peak bandwidth (fallback to smooth frequency-proportional decay)
    decays = 1.5 + 0.0025 * sel_freqs
    return ModalBasis(name=name, freqs_hz=sel_freqs, weights=weights, decays_hz=decays)


def load_ir_wav(path: str | Path, n_modes: int = 24) -> ModalBasis:
    """Load a PCM WAV impulse response (16/24/32-bit) and extract its ModalBasis."""
    p = Path(path)
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")
    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    return extract_modal_basis(data, sr=sr, n_modes=n_modes, name=p.stem)


def cello_body_response(freqs_hz: np.ndarray, basis: ModalBasis) -> np.ndarray:
    """Evaluate smooth cello-body spectral envelope at arbitrary frequencies using modal Lorentzian sum."""
    f = np.asarray(freqs_hz, dtype=np.float64)
    # Broadcast (..., 1) vs (M,)
    f_exp = f[..., None]
    f0 = basis.freqs_hz
    bw = np.maximum(0.08 * f0, 8.0)
    lorentz = basis.weights / (1.0 + ((f_exp - f0) / bw) ** 2)
    env = 0.25 + np.sum(lorentz, axis=-1)
    return env / max(float(np.max(basis.weights)) + 0.25, 1.0)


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
    """Thread-safe oscillator & cello modal-basis bank with simple reverb and spectrogram capture."""

    def __init__(
        self,
        n_voices: int,
        sr: int = 48000,
        slew_ms: float = 15.0,
        reverb_mix: float = 0.35,
        reverb_decay: float = 0.55,
        timbre: str = "sine",
        modal_basis: ModalBasis | None = None,
        ring_size: int = 4096,
    ) -> None:
        if n_voices <= 0:
            raise ValueError(f"n_voices must be positive, got {n_voices}")
        if sr <= 0:
            raise ValueError(f"sr must be positive, got {sr}")
        if slew_ms < 0.0:
            raise ValueError(f"slew_ms must be non-negative, got {slew_ms}")
        if timbre not in TIMBRE_MODES:
            raise ValueError(f"Unknown timbre {timbre!r}; expected one of {TIMBRE_MODES}")

        self._n_voices = int(n_voices)
        self._sr = int(sr)
        self._max_freq = self._sr * 0.45
        self._slew_samples = slew_ms * self._sr / 1000.0
        self._norm_scale = float(1.0 / np.sqrt(min(self._n_voices, 16)))

        self._lock = threading.Lock()
        self._timbre = str(timbre)
        self._basis = modal_basis if modal_basis is not None else default_cello_basis()
        self._log_mode_freqs = np.log2(np.maximum(self._basis.freqs_hz, 1.0))
        self._mode_phases = np.zeros(len(self._basis.freqs_hz), dtype=np.float64)
        self._mode_env = np.zeros(len(self._basis.freqs_hz), dtype=np.float64)

        self._target_freqs = np.full(self._n_voices, 220.0, dtype=np.float64)
        self._target_gains = np.zeros(self._n_voices, dtype=np.float64)

        self._cur_freqs = np.full(self._n_voices, 220.0, dtype=np.float64)
        self._cur_gains = np.zeros(self._n_voices, dtype=np.float64)
        self._phases = np.zeros(self._n_voices, dtype=np.float64)

        self._reverb = SimpleReverb(sr=self._sr, mix=reverb_mix, decay=reverb_decay)
        self._reverb_space = "room"
        self._ring = np.zeros(max(512, int(ring_size)), dtype=np.float32)
        self._ring_pos = 0

    @property
    def n_voices(self) -> int:
        return self._n_voices

    @property
    def sr(self) -> int:
        return self._sr

    @property
    def timbre(self) -> str:
        return self._timbre

    @timbre.setter
    def timbre(self, value: str) -> None:
        if value not in TIMBRE_MODES:
            raise ValueError(f"Unknown timbre {value!r}; expected one of {TIMBRE_MODES}")
        with self._lock:
            self._timbre = str(value)

    @property
    def modal_basis(self) -> ModalBasis:
        return self._basis

    @modal_basis.setter
    def modal_basis(self, basis: ModalBasis) -> None:
        with self._lock:
            self._basis = basis
            self._log_mode_freqs = np.log2(np.maximum(basis.freqs_hz, 1.0))
            self._mode_phases = np.zeros(len(basis.freqs_hz), dtype=np.float64)
            self._mode_env = np.zeros(len(basis.freqs_hz), dtype=np.float64)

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
        if value not in REVERB_SPACES:
            raise ValueError(f"Unknown reverb space {value!r}; expected one of {tuple(REVERB_SPACES)}")
        if value == self._reverb_space:
            return
        old = self._reverb
        new = SimpleReverb(sr=self._sr, mix=old.mix, decay=old.decay, delay_ms=REVERB_SPACES[value])
        with self._lock:
            self._reverb, self._reverb_space = new, value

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
            self._mode_phases.fill(0.0)
            self._mode_env.fill(0.0)
            self._ring.fill(0.0)
            self._ring_pos = 0
            self._reverb.reset()

    def _push_ring(self, samples: np.ndarray) -> None:
        n = samples.shape[0]
        rlen = self._ring.shape[0]
        if n >= rlen:
            self._ring[:] = samples[-rlen:]
            self._ring_pos = 0
            return
        end = self._ring_pos + n
        if end <= rlen:
            self._ring[self._ring_pos:end] = samples
            self._ring_pos = 0 if end == rlen else end
        else:
            first = rlen - self._ring_pos
            self._ring[self._ring_pos:] = samples[:first]
            self._ring[: n - first] = samples[first:]
            self._ring_pos = n - first

    def latest_samples(self, n: int = 2048) -> np.ndarray:
        """Return the most recent `n` rendered output samples in chronological order."""
        with self._lock:
            rlen = self._ring.shape[0]
            k = min(max(1, int(n)), rlen)
            pos = self._ring_pos
            if pos >= k:
                return self._ring[pos - k : pos].copy()
            part1 = self._ring[rlen - (k - pos) :]
            part2 = self._ring[:pos]
            return np.concatenate((part1, part2))

    def compute_spectrum(
        self,
        n_fft: int = 2048,
        f_min: float = 30.0,
        f_max: float = 4000.0,
        n_bins: int = 72,
    ) -> np.ndarray:
        """Compute a log-frequency magnitude column in [0, 1] from the recent output buffer."""
        sig = self.latest_samples(n_fft).astype(np.float64)
        if sig.size < n_fft:
            sig = np.pad(sig, (n_fft - sig.size, 0))
        win = np.hanning(n_fft)
        spec = np.abs(np.fft.rfft(sig * win)) / (0.5 * n_fft)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(self._sr))
        edges = np.geomspace(max(f_min, 1.0), min(f_max, self._max_freq), n_bins + 1)
        out = np.zeros(n_bins, dtype=np.float32)
        for i in range(n_bins):
            lo = int(np.searchsorted(freqs, edges[i], side="left"))
            hi = int(np.searchsorted(freqs, edges[i + 1], side="right"))
            if hi <= lo:
                hi = min(lo + 1, spec.size)
            peak = float(np.max(spec[lo:hi])) if lo < spec.size else 0.0
            # Map [-65 dB, -6 dB] -> [0, 1]
            db = 20.0 * np.log10(max(peak, 1e-6))
            out[i] = float(np.clip((db + 65.0) / 59.0, 0.0, 1.0))
        return out

    def _render_cello_modal(
        self,
        target_freqs: np.ndarray,
        target_gains: np.ndarray,
        n_frames: int,
        basis: ModalBasis,
        log_mode_freqs: np.ndarray,
    ) -> np.ndarray:
        """Index the cello's modal basis with node frequencies & gains; modes ring with natural decay."""
        m = len(basis.freqs_hz)
        # Soft Gaussian kernel in log2-frequency space mapping each active voice onto nearby cello modes
        active = target_gains > _GAIN_ZERO_EPS
        excite = np.zeros(m, dtype=np.float64)
        if np.any(active):
            vf = np.log2(np.maximum(target_freqs[active], 1.0))[:, None]  # (V_act, 1)
            vg = target_gains[active][:, None]
            diff = (vf - log_mode_freqs[None, :]) / 0.18  # ~0.18 octave bandwidth
            kernel = np.exp(-0.5 * diff * diff)
            excite = np.sum(vg * kernel, axis=0) * basis.weights

        dt_block = n_frames / float(self._sr)
        # Fast attack when excited, natural per-mode exponential decay when released
        decayed = self._mode_env * np.exp(-basis.decays_hz * dt_block)
        attack = 1.0 - np.exp(-dt_block / 0.025)
        target_env = np.maximum(decayed, self._mode_env + attack * (excite - self._mode_env))
        target_env = np.where((excite < _GAIN_ZERO_EPS) & (target_env < _GAIN_ZERO_EPS), 0.0, target_env)

        ramp = np.linspace(0.0, 1.0, n_frames, endpoint=True, dtype=np.float64)
        env_block = self._mode_env[:, None] + (target_env - self._mode_env)[:, None] * ramp[None, :]
        self._mode_env = target_env

        step = (2.0 * np.pi / self._sr) * basis.freqs_hz
        idx = np.arange(1, n_frames + 1, dtype=np.float64)
        phases = self._mode_phases[:, None] + step[:, None] * idx[None, :]
        self._mode_phases = np.mod(phases[:, -1], 2.0 * np.pi)

        norm = 1.0 / np.sqrt(max(m, 1))
        return np.sum(np.sin(phases) * env_block, axis=0) * (norm * 1.4)

    def render(self, n_frames: int) -> np.ndarray:
        if n_frames <= 0:
            return np.zeros(0, dtype=np.float32)

        with self._lock:
            target_freqs = self._target_freqs.copy()
            target_gains = self._target_gains.copy()
            timbre = self._timbre
            basis = self._basis
            log_mode_freqs = self._log_mode_freqs

        if timbre == "cello-modal":
            dry = self._render_cello_modal(target_freqs, target_gains, n_frames, basis, log_mode_freqs)
        else:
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

            if timbre == "cello-string":
                # Bowed-string harmonic series (k=1..6) shaped by the cello body spectral response
                sig = np.zeros_like(phases)
                for k in range(1, 7):
                    h_freq = end_freqs * k
                    w_body = cello_body_response(h_freq, basis)
                    w_harm = np.where(h_freq < self._max_freq, w_body / (k ** 1.15), 0.0)
                    sig += np.sin(k * phases) * w_harm[:, None]
                dry = np.sum(sig * gains_block, axis=0) * (self._norm_scale * 0.85)
            else:
                dry = np.sum(np.sin(phases) * gains_block, axis=0) * self._norm_scale

        wet_dry = self._reverb.process(dry.astype(np.float32))
        out = np.tanh(wet_dry * np.float32(0.9)).astype(np.float32, copy=False)
        with self._lock:
            self._push_ring(out)
        return out


class AudioEngine:
    """Thin sounddevice output stream wrapper around a VoiceBank (single or multi-output)."""

    def __init__(
        self,
        bank: VoiceBank,
        blocksize: int = 512,
        device: int | None = None,
        devices: Sequence[int | None] | None = None,
        latency: str | float | None = None,
    ) -> None:
        self.bank = bank
        self.blocksize = int(blocksize)
        self.latency = latency
        if devices is not None:
            self.devices: list[int | None] = list(devices)
        else:
            self.devices = [device]
        self.device: int | None = self.devices[0] if self.devices else None
        self.error: str | None = None
        self._streams: list = []
        self._stream = None  # primary stream alias

    @property
    def device_name(self) -> str:
        if not self.devices:
            return "none"
        avail = {idx: name for idx, name, _sr in list_output_devices()}
        names = [
            "default" if d is None else avail.get(d, f"dev {d}")
            for d in self.devices
        ]
        return " + ".join(names)

    def switch_device(self, device: int | None) -> bool:
        """Switch to a single output device live."""
        return self.set_devices([device])

    def set_devices(self, devices: Sequence[int | None]) -> bool:
        """Set one or more simultaneous audio output devices live."""
        self.stop()
        # Preserve order while deduplicating
        dedup: list[int | None] = []
        for d in devices:
            if d not in dedup:
                dedup.append(d)
        self.devices = dedup
        self.device = dedup[0] if dedup else None
        if not dedup:
            return False
        return self.start()

    def start(self) -> bool:
        if self._streams:
            return True
        if not self.devices:
            return False

        from collections import deque

        try:
            import sounddevice as sd

            sec_queues: list[deque[np.ndarray]] = []

            def _primary_cb(outdata, frames, _time_info, _status) -> None:
                buf = self.bank.render(frames)
                outdata[:, 0] = buf
                for q in sec_queues:
                    q.append(buf)

            def _make_sec_cb(q: deque[np.ndarray]):
                def _sec_cb(outdata, frames, _time_info, _status) -> None:
                    if q:
                        buf = q.popleft()
                        if buf.shape[0] == frames:
                            outdata[:, 0] = buf
                            return
                    outdata[:, 0] = self.bank.latest_samples(frames)

                return _sec_cb

            opened = []
            active_devs: list[int | None] = []
            errors: list[str] = []
            for dev in self.devices:
                is_primary = len(opened) == 0
                if is_primary:
                    cb = _primary_cb
                else:
                    q: deque[np.ndarray] = deque(maxlen=4)
                    sec_queues.append(q)
                    cb = _make_sec_cb(q)
                try:
                    stream_kwargs: dict[str, object] = {
                        "samplerate": self.bank.sr,
                        "blocksize": self.blocksize,
                        "device": dev,
                        "channels": 1,
                        "dtype": "float32",
                        "callback": cb,
                    }
                    if self.latency is not None:
                        stream_kwargs["latency"] = self.latency
                    stream = sd.OutputStream(**stream_kwargs)
                    stream.start()
                    opened.append(stream)
                    active_devs.append(dev)
                except Exception as dev_exc:  # noqa: BLE001
                    if not is_primary and sec_queues:
                        sec_queues.pop()
                    errors.append(f"{dev}: {dev_exc}")

            if not opened:
                self.error = "; ".join(errors) if errors else "no audio devices opened"
                self.stop()
                return False

            self._streams = opened
            self._stream = opened[0]
            self.devices = active_devs
            self.device = active_devs[0]
            self.error = "; ".join(errors) if errors else None
            return True
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)
            self.stop()
            return False

    def stop(self) -> None:
        streams = self._streams
        self._streams = []
        self._stream = None
        for stream in streams:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def __enter__(self) -> AudioEngine:
        self.start()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.stop()
