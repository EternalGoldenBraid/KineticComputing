"""Camera timing for the calibration screen (WP7.25): the per-camera delay from a clap, applied when frames are paired, kept with the calibration.

Two cameras of different make run on different pipelines, so a frame stamped `t` shows the world at `t - delay`. A clap gives each camera's
delay: its microphone's clock offset (`SyncResult.offset_s`) plus how far its picture trails the sound (`av_latency`). `Delays.to_ref` maps
a camera's stamp to the reference camera's timeline, which is what `Pairer` needs: without it, cameras are paired by arrival time and the
fused hand is a blend of two different instants. The laptop's RGB and IR module share one clock and one lag, so their delay is equal.

Only numbers are kept (seconds per camera). The sidecar `<calibration>.sync` is written next to a saved calibration and read back with it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


class Delays:
    """tag -> seconds by which that camera's stamps run late (positive = shows the past); `ref` is the camera everything is mapped to."""

    def __init__(self, delay: dict | None = None, ref: str | None = None, source: str = "none"):
        self.delay, self.ref, self.source = dict(delay or {}), ref, source

    def active(self) -> bool:
        return bool(self.delay)

    def to_ref(self, tag, t):
        """Stamp(s) of `tag` on the reference camera's timeline: t - (delay[tag] - delay[ref])."""
        base = self.delay.get(self.ref, 0.0) if self.ref is not None else 0.0
        return np.asarray(t, float) - (self.delay.get(tag, 0.0) - base)

    def text(self) -> str:
        if not self.delay:
            return "unsynced"
        return "  ".join(f"{tag} {1000 * (d - self.delay.get(self.ref, 0.0)):+.0f} ms" for tag, d in self.delay.items())

    @staticmethod
    def from_report(report: dict, ref: str | None = None) -> "Delays":
        """From `SyncRun.report`: offset_s (mic clock) plus av_latency_s (picture behind sound; NaN counts as 0)."""
        lat = {t: (0.0 if v is None or not np.isfinite(v) else float(v)) for t, v in report["av_latency_s"].items()}
        return Delays({t: float(report["offset_s"][t]) + lat.get(t, 0.0) for t in report["offset_s"]}, ref or next(iter(report["offset_s"])), "clap")

    def to_json(self) -> dict:
        return {"version": 1, "saved": time.strftime("%Y-%m-%dT%H:%M:%S"), "ref": self.ref, "delay_s": self.delay, "source": self.source}


def sidecar(calibration_path) -> Path:
    return Path(str(calibration_path)).with_suffix(".sync")


def save_delays(calibration_path, d: Delays) -> Path | None:
    if not d.active():
        return None
    p = sidecar(calibration_path)
    p.write_text(json.dumps(d.to_json(), indent=1))
    return p


def load_delays(calibration_path) -> Delays | None:
    p = sidecar(calibration_path)
    if not p.exists():
        return None
    try:
        j = json.loads(p.read_text())
        return Delays({k: float(v) for k, v in j["delay_s"].items()}, j.get("ref"), j.get("source", "loaded"))
    except (ValueError, KeyError, OSError):
        return None


def pair_gap(skew) -> tuple[float, int]:
    """(median |dt| in ms, n) of the time gaps between the paired frames (`Pairer.skew`); NaN without pairs. Measured after `to_ref`."""
    a = np.abs(np.asarray(list(skew), float))
    return (float(np.median(a) * 1000.0) if len(a) else float("nan")), int(len(a))
