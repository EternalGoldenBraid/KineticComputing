"""Apply a clap-sync result to the camera streams (WP7.24): put every camera's frame stamps on the reference timeline, subtract the
picture's lag behind its own sound, and read all cameras at one common time by interpolation (`fuse_online.Delay`), so the joint
fuser and the IR -> RGB fit pair samples of the same instant instead of the latest sample of each."""

import numpy as np

from .fuse_online import Delay


class Aligner:
    """`report` is SyncRun.report ({'result': SyncResult, 'av_latency_s': {tag: s}}); `mic_of` maps camera tag -> stream name."""

    def __init__(self, report: dict, tags: list, mic_of: dict, keep_s: float = 1.0):
        self.result, self.tags, self.mic_of = report["result"], list(tags), dict(mic_of)
        lat = report.get("av_latency_s", {})
        self.lat = {t: 0.0 if not np.isfinite(lat.get(t, np.nan)) else float(lat[t]) for t in self.tags}
        self.buf = {t: Delay(0.0, max_gap=0.15, keep_s=keep_s) for t in self.tags}

    def stamp(self, tag, t: float) -> float:
        """A camera stamp on the reference timeline, with the video lag removed."""
        return float(self.result.to_ref(self.mic_of[tag], t)) - self.lat[tag]

    def push(self, tag, t: float, x) -> float:
        ts = self.stamp(tag, t)
        self.buf[tag].push(ts, x)
        return ts

    def read(self, t_common: float) -> dict:
        """{tag: points interpolated at t_common, or None when that camera has no sample around it}."""
        return {tag: self.buf[tag].at(t_common) for tag in self.tags}
