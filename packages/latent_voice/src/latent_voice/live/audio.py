"""Full-duplex 48 kHz / 2048-hop PortAudio stream with non-blocking queues.

One 2048-sample hop at 48 kHz is 42.667 ms — an exact 1-frame match for RAVE VCTK
(23.4375 Hz latent rate). The PortAudio callback never acquires heavy locks or runs
neural inference; it simply copies mic blocks into a bounded queue and drains
pre-rendered speaker blocks from a deque.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import queue
import threading
import time
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class AudioConfig:
    sr: int = 48000
    hop: int = 2048
    channels: int = 1
    input_device: int | str | None = None
    output_device: int | str | None = None
    dummy: bool = False


class DuplexAudioStream:
    """Thread-safe full-duplex audio I/O (or deterministic dummy clock when `dummy=True`)."""

    def __init__(self, cfg: AudioConfig | None = None) -> None:
        self.cfg = cfg or AudioConfig()
        self.mic_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=32)
        self._out_blocks: deque[np.ndarray] = deque()
        self._out_lock = threading.Lock()
        self._stream = None
        self._running = False
        self._dummy_thread: threading.Thread | None = None
        self._last_out_block = np.zeros(self.cfg.hop, dtype=np.float32)
        self._on_out_block: Callable[[np.ndarray, bool], None] | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_playing(self) -> bool:
        with self._out_lock:
            return len(self._out_blocks) > 0

    @property
    def queued_out_blocks(self) -> int:
        with self._out_lock:
            return len(self._out_blocks)

    def set_out_observer(self, fn: Callable[[np.ndarray, bool], None] | None) -> None:
        self._on_out_block = fn

    def enqueue_playback(self, wav: np.ndarray) -> int:
        """Split mono float32 waveform into `hop`-sized blocks and queue for playback."""
        w = np.asarray(wav, dtype=np.float32).reshape(-1)
        if w.size == 0:
            return 0
        peak = float(np.max(np.abs(w)))
        if peak > 0.95:
            w = w * (0.92 / peak)
        hop = self.cfg.hop
        n_blocks = (w.size + hop - 1) // hop
        padded = np.zeros(n_blocks * hop, dtype=np.float32)
        padded[: w.size] = w
        blocks = [padded[i * hop : (i + 1) * hop] for i in range(n_blocks)]
        with self._out_lock:
            self._out_blocks.extend(blocks)
        return n_blocks

    def clear_playback(self) -> None:
        """Immediately flush queued speaker audio (e.g. on barge-in)."""
        with self._out_lock:
            self._out_blocks.clear()

    def _pop_out_block(self) -> tuple[np.ndarray, bool]:
        with self._out_lock:
            if self._out_blocks:
                blk = self._out_blocks.popleft()
                self._last_out_block = blk
                return blk, True
        zeros = np.zeros(self.cfg.hop, dtype=np.float32)
        self._last_out_block = zeros
        return zeros, False

    def _callback(self, indata, outdata, frames, _time_info, _status) -> None:
        mic = np.asarray(indata[:, 0], dtype=np.float32).copy()
        try:
            self.mic_queue.put_nowait(mic)
        except queue.Full:
            try:
                self.mic_queue.get_nowait()
                self.mic_queue.put_nowait(mic)
            except queue.Empty:
                pass

        out_blk, playing = self._pop_out_block()
        if frames == out_blk.size:
            outdata[:, 0] = out_blk
        else:
            outdata[:, 0] = 0.0
            n = min(frames, out_blk.size)
            outdata[:n, 0] = out_blk[:n]
        if self._on_out_block is not None:
            self._on_out_block(out_blk, playing)

    def _dummy_loop(self) -> None:
        dt = self.cfg.hop / float(self.cfg.sr)
        next_t = time.monotonic()
        while self._running:
            mic = np.zeros(self.cfg.hop, dtype=np.float32)
            try:
                self.mic_queue.put_nowait(mic)
            except queue.Full:
                pass
            out_blk, playing = self._pop_out_block()
            if self._on_out_block is not None:
                self._on_out_block(out_blk, playing)
            next_t += dt
            sleep_s = next_t - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                next_t = time.monotonic()

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        if self.cfg.dummy:
            self._dummy_thread = threading.Thread(
                target=self._dummy_loop, name="latent-voice-dummy-audio", daemon=True
            )
            self._dummy_thread.start()
            return

        import sounddevice as sd

        device = None
        if self.cfg.input_device is not None or self.cfg.output_device is not None:
            device = (self.cfg.input_device, self.cfg.output_device)
        self._stream = sd.Stream(
            samplerate=self.cfg.sr,
            blocksize=self.cfg.hop,
            channels=self.cfg.channels,
            dtype="float32",
            device=device,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        if self._dummy_thread is not None:
            self._dummy_thread.join(timeout=1.0)
            self._dummy_thread = None

    @staticmethod
    def list_devices() -> list[dict]:
        try:
            import sounddevice as sd

            devs = sd.query_devices()
            return [
                {
                    "index": i,
                    "name": d["name"],
                    "in": int(d["max_input_channels"]),
                    "out": int(d["max_output_channels"]),
                    "sr": float(d["default_samplerate"]),
                }
                for i, d in enumerate(devs)
            ]
        except Exception:
            return []
