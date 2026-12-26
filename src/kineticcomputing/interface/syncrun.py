"""`:sync` in the app (WP7.24a): clap three times; the HUD shows claps seen per microphone stream, then the offsets.

Audio is read from the microphone belonging to each selected camera (matched by name; cameras without a mic of their own, like
the laptop's RGB+IR module, share the laptop array, which is one clock). Blocks are stamped on the app clock
(perf_counter minus the app start, the same as the camera workers) and kept in memory only until `finish`; nothing is saved.
Video claps come from the inter-hand distance of each camera's hand track."""

import re
import threading
import time

import numpy as np

from .audio_sync import SyncSession, av_latency, detect_claps, video_claps

MIDDLE_MCP = 9
LAPTOP = "laptop"


def pick_mic(cam_name: str, mics: list[str]) -> str | None:
    """The input device whose name shares a model word (4+ characters, e.g. 'C930e', 'Trust') with the camera's name, else None (laptop array)."""
    words = {w.lower() for w in re.findall(r"[A-Za-z0-9]{4,}", cam_name) if w.lower() not in ("camera", "webcam", "integrated", "video", "usb")}
    return next((m for m in mics if words & {w.lower() for w in re.findall(r"[A-Za-z0-9]{4,}", m)}), None)


class SyncRun:
    """One clap-sync session over the cameras `cams` (objects with .tag and .name). `mics` lists input device names; `tap=False`
    skips opening audio (tests feed `feed_audio` themselves)."""

    def __init__(self, cams, t0: float, mics: list[str] | None = None, tap: bool = True):
        self.t0, self.cams, self._lock = t0, list(cams), threading.Lock()
        mics = mics or []
        self.mic_of = {c.tag: pick_mic(c.name, mics) or LAPTOP for c in self.cams}
        self.reference = self.mic_of[self.cams[0].tag]
        self.session = SyncSession(self.reference)
        self.tracks = {c.tag: ([], []) for c in self.cams}  # per camera (t, inter-hand distance)
        self.report: dict | None = None
        self._streams = []
        if tap:
            self._open(mics)

    def _open(self, mics):
        import sounddevice as sd

        for name in sorted(set(self.mic_of.values())):
            dev = next((m for m in mics if "digital" in m.lower() and "microphone" in m.lower()), None) if name == LAPTOP else name
            fs = float(sd.query_devices(dev, "input")["default_samplerate"])
            st = sd.InputStream(device=dev, channels=1, samplerate=fs, dtype="float32", callback=self._callback(name, fs))
            st.start()
            self._streams.append(st)

    def _callback(self, name, fs):
        def cb(indata, frames, time_info, status):  # stamp of the first sample: now minus the block duration
            self.feed_audio(name, indata[:, 0].copy(), fs, time.perf_counter() - self.t0 - frames / fs)

        return cb

    def feed_audio(self, name, x, fs, t0):
        with self._lock:
            self.session.add_audio(name, x, fs, t0)

    def feed_hands(self, tag, t, hands_img):
        """One camera frame: `hands_img` is a list of (21, 2) landmark arrays; two hands give a distance, otherwise NaN."""
        ts, ds = self.tracks[tag]
        pts = [np.asarray(h)[MIDDLE_MCP] for h in hands_img if h is not None]
        ts.append(float(t))
        ds.append(float(np.linalg.norm(pts[0] - pts[1])) if len(pts) >= 2 else np.nan)

    def claps(self) -> dict:
        with self._lock:
            return self.session.status()

    def status(self) -> str:
        claps = self.claps()
        audio = "  ".join(f"{n} {c}/3" for n, c in claps.items()) or "waiting for audio"
        video = "  ".join(f"{tag} {len(video_claps(*map(np.array, tr)))}" for tag, tr in self.tracks.items() if len(tr[0]) > 3)
        return f"sync: clap 3 times  audio claps {audio}" + (f"  video claps {video}" if video else "")

    def ready(self) -> bool:
        with self._lock:
            return self.session.ready()

    def finish(self) -> str:
        """Fit the clocks, store the report, close the microphones. Returns the summary line for the HUD."""
        with self._lock:
            onsets = {n: detect_claps(self.session._stream(n))[0] for n in self.session._blocks}
            result = self.session.finish()
        self.close()
        lat = {}
        for c in self.cams:
            ts, ds = self.tracks[c.tag]
            lat[c.tag] = av_latency(video_claps(np.array(ts), np.array(ds)), onsets.get(self.mic_of[c.tag], []))["mean"]
        offsets = {c.tag: float(result.offset_s(self.mic_of[c.tag])) for c in self.cams}
        self.report = {"offset_s": offsets, "av_latency_s": lat, "result": result, "mic_of": dict(self.mic_of)}
        parts = [f"{tag} offset {1000 * offsets[tag]:+.0f} ms" + ("" if np.isnan(lat[tag]) else f", picture trails sound {1000 * lat[tag]:+.0f} ms") for tag in offsets]
        return "sync done: " + "; ".join(parts)

    def close(self):
        for st in self._streams:
            st.stop()
            st.close()
        self._streams = []
