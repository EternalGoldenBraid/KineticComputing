import numpy as np

from kineticcomputing.interface.pose import (L_HIP, L_SHOULDER, R_HIP, R_SHOULDER, PoseFrame, normalise, read_log,
                                             replay, summary, synthetic_log, write_log)


def test_log_roundtrip_keeps_gaps_and_values(tmp_path):
    frames = synthetic_log(seconds=3)
    write_log(tmp_path / "a.jsonl", frames)
    _, back = read_log(tmp_path / "a.jsonl")
    assert len(back) == len(frames)
    assert [f.lm is None for f in back] == [f.lm is None for f in frames]
    k = next(i for i, f in enumerate(frames) if f.lm is not None)
    assert np.allclose(back[k].lm, frames[k].lm, atol=1e-5)


def test_normalise_is_invariant_to_shift_and_scale():
    fr = synthetic_log(seconds=1)[0]
    moved = PoseFrame(fr.t, fr.lm * 1.7 + np.array([0.3, -0.2, 2.0]), fr.vis)
    assert np.allclose(normalise(fr), normalise(moved), atol=1e-9)
    n = normalise(fr)
    assert np.allclose(0.5 * (n[L_SHOULDER] + n[R_SHOULDER]), 0) and abs(np.linalg.norm(n[L_SHOULDER] - n[R_SHOULDER]) - 1) < 1e-9
    assert n[L_HIP][1] < 0  # y up: hips below the shoulders


def test_low_visibility_core_is_missing():
    fr = synthetic_log(seconds=1)[0]
    fr.vis[L_SHOULDER] = 0.1
    assert normalise(fr) is None
    fr = synthetic_log(seconds=1)[0]
    fr.vis[[L_HIP, R_HIP]] = 0.0  # upper body only (laptop camera) is still usable
    assert normalise(fr) is not None


def test_summary_counts_the_gap_and_replay_preserves_order():
    frames = synthetic_log(seconds=6, gap=(2.0, 2.5))
    s = summary(frames)
    assert abs(s["missing_rate"] - 0.5 / 6) < 0.01 and abs(s["fps"] - 30) < 0.5
    assert [f.t for f in replay(frames, realtime=False)] == [f.t for f in frames]
