"""Clap sync (WP7.24a): put several cameras' clocks on one timeline from a few hand claps.

A clap is a short broadband impulse in every microphone and a visible hand meeting in every camera.

* Audio: `detect_claps` finds clap onsets in a mono track; `pair_offsets` cross-correlates the
  tracks around each clap (GCC-PHAT, sub-sample) to get the offset of stream b's stamps against
  stream a's at that clap; `fit_clock` fits offset and rate from several claps.
* Video: `video_claps` finds the frame where the hands meet in an inter-hand distance track;
  `av_latency` is the lag of that visible clap behind the audio onset on the same device clock.
* `SyncSession` is the `:sync` state machine for the app: feed audio blocks per stream, show the
  clap count, finish after three claps. Stamps are host capture stamps (one clock, e.g. perf_counter);
  the offset measured is how far each device's stamps run from the reference's for the same event.

Numpy and scipy only. No audio is stored by this module; callers pass sample arrays and keep them in memory.

Stamp conventions: sample i of a stream is stamped t0 + i / fs. A stream's event times are in its own
stamps; `ClockMap.to_ref(t)` converts them to the reference stream's stamps, so a camera's frame stamps
can be corrected before they enter `fuse_online.OnlineMapping.update` (or `Delay`).
Sound travel (about 3 ms per metre between microphones) is not corrected; pass `distance_m` to do so.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy import signal

SPEED_OF_SOUND = 343.0
PAIR_WIN = 0.12  # s of audio each side of an onset used for the cross-correlation


@dataclass
class Stream:
    x: np.ndarray  # mono samples
    fs: float
    t0: float  # stamp of sample 0

    def time(self, i):
        return self.t0 + np.asarray(i, float) / self.fs

    def index(self, t):
        return (np.asarray(t, float) - self.t0) * self.fs


def _hp(x, fs, fc=1000.0):
    sos = signal.butter(4, min(fc, 0.45 * fs) / (fs / 2), "highpass", output="sos")
    return signal.sosfiltfilt(sos, x)


def detect_claps(s: Stream, k: float = 8.0, min_gap: float = 0.25, fc: float = 1000.0):
    """Clap onset stamps and strengths. A clap is an envelope peak at least `k` times the background level.

    The onset is the first point of the rise: where the envelope crosses 20 % of its peak just before it.
    """
    x = _hp(np.asarray(s.x, float), s.fs, fc)
    env = np.abs(signal.hilbert(x))
    env = np.convolve(env, np.ones(max(1, int(0.001 * s.fs))) / max(1, int(0.001 * s.fs)), "same")
    floor = np.median(env) + 1e-12
    peaks, _ = signal.find_peaks(env, height=k * floor * 4, distance=int(min_gap * s.fs))
    out, strength = [], []
    for p in peaks:
        lo = max(0, p - int(0.02 * s.fs))
        seg = env[lo:p + 1]
        above = np.where(seg >= 0.2 * env[p])[0]
        i = lo + (above[0] if len(above) else len(seg) - 1)
        out.append(s.time(i))
        strength.append(float(env[p] / floor))
    return np.array(out), np.array(strength)


def _resample(x, fs, fs_out):
    if abs(fs - fs_out) < 1e-6:
        return np.asarray(x, float)
    f = Fraction(fs_out / fs).limit_denominator(1000)
    return signal.resample_poly(np.asarray(x, float), f.numerator, f.denominator)


def pair_offsets(a: Stream, b: Stream, onsets_a, max_offset: float = 0.5, min_sharp: float = 8.0, distance_m: float = 0.0):
    """Per clap of a: (stamp in a, offset of b's stamps against a's), by cross-correlating a window around the onset with b's.

    offset > 0: b's stamp for the same event is later than a's. Claps whose correlation peak is not sharp are dropped.
    """
    fs = min(a.fs, b.fs)
    xa, xb = _hp(_resample(a.x, a.fs, fs), fs), _hp(_resample(b.x, b.fs, fs), fs)
    sa, sb = Stream(xa, fs, a.t0), Stream(xb, fs, b.t0)
    out = []
    w = int(PAIR_WIN * fs)
    for t in onsets_a:
        ia = int(round(sa.index(t)))
        wa = xa[max(0, ia - w // 4):ia + w]  # mostly after the onset
        if len(wa) < w // 2:
            continue
        ib0 = int(round(sb.index(t)))  # where b would hold the clap if the stamps agreed
        m = int(max_offset * fs)
        lo = max(0, ib0 - m - w // 4)
        wb = xb[lo:ib0 + m + w]
        if len(wb) < len(wa) + 2:
            continue
        lag, sharp = _lag_in_window(wa, wb, fs)
        if sharp < min_sharp:
            continue
        # window start difference: wa starts at ia-w//4 (stamp ta0), wb starts at lo (stamp tb0)
        ta0, tb0 = sa.time(max(0, ia - w // 4)), sb.time(lo)
        off = (tb0 - ta0) + lag - distance_m / SPEED_OF_SOUND
        out.append((float(t), float(off), sharp))
    return out


def _lag_in_window(wa, wb, fs):
    """Where wa (short) best matches inside wb (longer): normalised sliding correlation with PHAT whitening; returns (position s, sharpness)."""
    n = 1 << int(np.ceil(np.log2(len(wa) + len(wb))))
    A, B = np.fft.rfft(wa, n), np.fft.rfft(wb, n)
    R = B * np.conj(A)
    cc = np.fft.irfft(R / (np.abs(R) + 1e-12), n)[:len(wb) - len(wa) + 1]
    k = int(np.argmax(cc))
    frac = 0.0
    if 0 < k < len(cc) - 1:
        d = cc[k - 1] - 2 * cc[k] + cc[k + 1]
        frac = 0.5 * (cc[k - 1] - cc[k + 1]) / d if d != 0 else 0.0
    sharp = float(cc[k] / (np.median(np.abs(cc)) + 1e-12))
    return (k + frac) / fs, sharp


@dataclass
class ClockMap:
    """stamp_b = stamp_a + offset + rate * (stamp_a - t_ref) for the same event. `to_ref` converts b stamps to a's."""

    offset: float = 0.0
    rate: float = 0.0
    t_ref: float = 0.0
    rms: float = float("nan")  # s, residual of the fit over the claps
    n: int = 0
    span: float = 0.0  # s between first and last clap
    rate_trusted: bool = False

    def offset_at(self, t_a):
        return self.offset + self.rate * (np.asarray(t_a, float) - self.t_ref)

    def to_ref(self, t_b):
        """b stamps -> a stamps (one fixed-point step is exact to rate^2, far below a microsecond for ppm-level drift)."""
        t_b = np.asarray(t_b, float)
        return (t_b - self.offset + self.rate * self.t_ref) / (1.0 + self.rate)


def fit_clock(pairs, min_span: float = 10.0, max_resid: float = 0.003):
    """Fit offset and rate from (t_a, offset) pairs; reject one outlier clap if it spoils the fit.

    With fewer than three claps, or claps closer than `min_span` seconds, the rate is not identifiable
    (offset noise of 0.1 ms over 1 s is already 100 ppm), so it is held at 0 and `rate_trusted` is False.
    """
    p = np.array(pairs, float).reshape(-1, 3)[:, :2]
    if len(p) == 0:
        return ClockMap()
    t, o = p[:, 0], p[:, 1]
    t_ref = float(t.mean())
    span = float(t.max() - t.min())

    def solve(t, o, use_rate):
        if use_rate and len(t) >= 3:
            A = np.c_[np.ones(len(t)), t - t_ref]
            c, *_ = np.linalg.lstsq(A, o, rcond=None)
            return float(c[0]), float(c[1])
        return float(np.median(o)), 0.0

    use_rate = len(t) >= 3 and span >= min_span
    off, rate = solve(t, o, use_rate)
    res = o - (off + rate * (t - t_ref))
    if len(t) >= 4 and np.sqrt(np.mean(res**2)) > max_resid:  # one bad clap: leave each out in turn, keep the best fit
        best = None
        for j in range(len(t)):
            keep = np.arange(len(t)) != j
            o2, r2 = solve(t[keep], o[keep], use_rate)
            rms = np.sqrt(np.mean((o[keep] - (o2 + r2 * (t[keep] - t_ref))) ** 2))
            if best is None or rms < best[0]:
                best = (rms, keep, o2, r2)
        _, keep, off, rate = best
        t, o = t[keep], o[keep]
        res = o - (off + rate * (t - t_ref))
        span = float(t.max() - t.min())
    return ClockMap(off, rate, t_ref, float(np.sqrt(np.mean(res**2))), int(len(t)), span, use_rate)


def video_claps(t, dist, min_gap: float = 0.25):
    """Stamps at which the hands meet: local minima of the inter-hand distance track `dist` (NaN = hands missing).

    A meeting is reported only if the distance was at least three times its minimum at some point in the previous
    second (hands came from apart), and its stamp is refined to sub-frame by a parabola through the three lowest frames.
    """
    t, d = np.asarray(t, float), np.asarray(dist, float)
    out = []
    for i in range(1, len(d) - 1):
        if np.isnan(d[i - 1:i + 2]).any() or not (d[i] <= d[i - 1] and d[i] < d[i + 1]):
            continue
        back = d[(t > t[i] - 1.0) & (t <= t[i])]
        if np.isnan(back).all() or np.nanmax(back) < 3 * d[i] + 1e-9:
            continue
        den = d[i - 1] - 2 * d[i] + d[i + 1]
        frac = 0.5 * (d[i - 1] - d[i + 1]) / den if den > 0 else 0.0
        ti = t[i] + frac * (t[i + 1] - t[i - 1]) / 2
        if out and ti - out[-1] < min_gap:
            continue
        out.append(float(ti))
    return np.array(out)


def av_latency(video_t, audio_t, max_gap: float = 0.3):
    """Video lag behind audio, per clap: (matched stamps in the same clock) -> {mean, sd, n, per_clap}. Positive: the picture trails the sound."""
    audio_t = np.asarray(audio_t, float)
    lat = []
    for tv in np.asarray(video_t, float):
        if len(audio_t) == 0:
            break
        j = int(np.argmin(np.abs(audio_t - tv)))
        if abs(tv - audio_t[j]) <= max_gap:
            lat.append(tv - audio_t[j])
    lat = np.array(lat)
    return {"mean": float(lat.mean()) if len(lat) else float("nan"), "sd": float(lat.std(ddof=1)) if len(lat) > 1 else float("nan"),
            "n": int(len(lat)), "per_clap": lat.tolist()}


@dataclass
class SyncResult:
    reference: str
    clocks: dict  # camera -> ClockMap (that stream's stamps vs the reference's)
    av_latency_s: dict = field(default_factory=dict)  # camera -> video lag behind its own audio

    def to_ref(self, cam, t):
        """Stamps of `cam` on the reference timeline (identity for the reference)."""
        return np.asarray(t, float) if cam == self.reference else self.clocks[cam].to_ref(t)

    def offset_s(self, cam):
        """Fixed offset of `cam` against the reference (seconds), for `Delay`: the camera whose stamps run late is the one to advance."""
        return 0.0 if cam == self.reference else self.clocks[cam].offset


class SyncSession:
    """`:sync` backend. start(), add_audio(name, x, fs, t0) while the user claps, status() for the HUD, finish() after three claps.

    Streams are kept in memory only for the duration of the session; `finish()` clears them.
    """

    def __init__(self, reference: str, need: int = 3):
        self.reference, self.need = reference, need
        self._blocks: dict[str, list] = {}

    def add_audio(self, name, x, fs, t0):
        """A block of mono samples; t0 is the stamp of its first sample. Blocks must be contiguous per stream."""
        self._blocks.setdefault(name, []).append((np.asarray(x, np.float32), float(fs), float(t0)))

    def _stream(self, name):
        b = self._blocks[name]
        return Stream(np.concatenate([x for x, _, _ in b]).astype(float), b[0][1], b[0][2])

    def status(self):
        """{stream: clap count so far}. Cheap enough to call twice a second on a few seconds of audio."""
        out = {}
        for n in self._blocks:
            try:
                out[n] = int(len(detect_claps(self._stream(n))[0]))
            except ValueError:
                out[n] = 0
        return out

    def ready(self):
        s = self.status()
        return bool(s) and self.reference in s and min(s.values()) >= self.need

    def finish(self, min_span: float = 10.0) -> SyncResult:
        ref = self._stream(self.reference)
        onsets, _ = detect_claps(ref)
        clocks = {}
        for n in self._blocks:
            if n != self.reference:
                clocks[n] = fit_clock(pair_offsets(ref, self._stream(n), onsets), min_span)
        self._blocks.clear()
        return SyncResult(self.reference, clocks)
