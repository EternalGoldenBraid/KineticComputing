import numpy as np
from scipy import signal

from kineticcomputing.interface import audio_sync as au

FS = 48000


def clap(n, rng):
    t = np.arange(n) / FS
    return rng.standard_normal(n) * np.exp(-t / 0.004)


def make(true_times, dur, off, rate, seed=0, fs=FS, gain=1.0, noise=0.01):
    """A stream whose stamps are true*(1+rate)+off (t0=0 on its own stamp axis); same claps plus its own room noise and a 2-reflection tail."""
    rng = np.random.default_rng(seed)
    c = clap(int(0.05 * FS), np.random.default_rng(99))  # the physical clap waveform is shared
    if fs != FS:
        c = signal.resample_poly(c, fs, FS)
    n = int(dur * fs)
    x = noise * rng.standard_normal(n)
    for tt in true_times:
        i = int(round((tt * (1 + rate) + off) * fs))
        for d, g in ((0, 1.0), (0.004, 0.4), (0.011, 0.2)):
            j = i + int(d * fs)
            x[j:j + len(c)] += gain * g * c[:max(0, min(len(c), n - j))]
    return au.Stream(x, fs, 0.0)


def test_offset_and_drift_recovered_from_claps():
    claps = [2.0, 2.7, 3.4, 30.0, 30.7, 31.4]
    a = make(claps, 35, 0.0, 0.0, seed=1)
    b = make(claps, 35, 0.137, 50e-6, seed=2, gain=0.6)
    on, _ = au.detect_claps(a)
    assert len(on) == 6
    cm = au.fit_clock(au.pair_offsets(a, b, on))
    assert cm.n == 6 and cm.rate_trusted
    assert abs(cm.offset_at(16.0) - (0.137 + 50e-6 * 16.0)) < 0.0003
    assert abs(cm.rate - 50e-6) < 15e-6
    t_b = np.array([5.0 * (1 + 50e-6) + 0.137])
    assert abs(cm.to_ref(t_b)[0] - 5.0) < 0.0004


def test_three_claps_give_offset_only():
    claps = [2.0, 2.6, 3.2]
    a, b = make(claps, 6, 0, 0, seed=3), make(claps, 6, -0.08, 0, seed=4)
    cm = au.fit_clock(au.pair_offsets(a, b, au.detect_claps(a)[0]))
    assert not cm.rate_trusted and cm.rate == 0.0 and abs(cm.offset + 0.08) < 0.0003


def test_different_sample_rate_and_bad_clap_rejected():
    claps = [2.0, 12.0, 22.0, 32.0, 42.0]
    a = make(claps, 45, 0, 0, seed=5)
    b = make(claps, 45, 0.05, 0, seed=6, fs=16000)
    pairs = au.pair_offsets(a, b, au.detect_claps(a)[0])
    pairs[2] = (pairs[2][0], pairs[2][1] + 0.02, pairs[2][2])  # one clap mismatched
    cm = au.fit_clock(pairs)
    assert abs(cm.offset_at(22.0) - 0.05) < 0.0005 and cm.n == 4


def test_video_clap_and_av_latency():
    t = np.arange(0, 6, 1 / 30)
    true = np.array([1.0, 2.0, 3.0])
    d = np.full(len(t), 0.3)
    for tc in true:  # hands approach and meet at tc, video shows it 80 ms late
        d = np.minimum(d, 0.02 + 0.5 * np.abs(t - (tc + 0.08)) ** 1)
    vt = au.video_claps(t, d)
    assert len(vt) == 3
    lat = au.av_latency(vt, true)
    assert abs(lat["mean"] - 0.08) < 0.012 and lat["n"] == 3


def test_session_flow():
    claps = [1.0, 1.7, 2.4]
    a, b = make(claps, 4, 0, 0, seed=7), make(claps, 4, 0.06, 0, seed=8)
    s = au.SyncSession("ra")
    for st, name in ((a, "ra"), (b, "rb")):
        for k in range(0, len(st.x), 4800):  # 100 ms blocks
            s.add_audio(name, st.x[k:k + 4800], st.fs, st.t0 + k / st.fs)
    assert s.ready()
    r = s.finish()
    assert abs(r.offset_s("rb") - 0.06) < 0.0003 and r.offset_s("ra") == 0.0
