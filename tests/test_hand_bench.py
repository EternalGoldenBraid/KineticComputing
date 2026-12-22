import json

import numpy as np

from kineticcomputing.interface import hand_bench
from kineticcomputing.interface.hand import N_HAND, from_rtm


def test_from_rtm_picks_best_hand_and_normalises():
    kp = np.zeros((2, N_HAND, 2))
    kp[1] = [320, 240]
    sc = np.stack([np.full(N_HAND, 0.2), np.full(N_HAND, 0.9)])
    f = from_rtm(0.0, kp, sc, (640, 480))
    assert f.lm.shape == (N_HAND, 3) and f.per_node_vis
    assert np.allclose(f.img[0], [0.5, 0.5]) and np.all(f.vis == 0.9)
    assert from_rtm(0.0, np.zeros((0, N_HAND, 2)), np.zeros((0, N_HAND)), (640, 480)).lm is None


def test_analyse_filter_trades_jitter_for_lag(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for phase in ("still", "move"):
        for k in range(300):
            t = (0 if phase == "still" else 10) + k / 30
            x = 0.5 + (0.2 * np.sin(4 * np.pi * t) if phase == "move" else 0)
            rows.append({"phase": phase, "t": t,
                         "pose": {"latency_ms": 20, "wrists": [[x + 0.004 * rng.standard_normal(), 0.5], [0.1, 0.1]]},
                         "m": {"latency_ms": 10, "wrist": [x + 0.001 * rng.standard_normal(), 0.5], "score": 0.9}})
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps({"format": "hand-bench-v1", "width_px": 640, "models": ["m"]}) + "\n"
                 + "\n".join(map(json.dumps, rows)))
    r = hand_bench.analyse(p)["results"]
    assert r["m|OneEuro(1,3)"]["jitter_std_px"] < r["m|none"]["jitter_std_px"] < r["pose|none"]["jitter_std_px"]
    assert r["m|OneEuro(1,3)"]["lag_ms"] > r["m|none"]["lag_ms"] == 0


def test_bgr_wrapper_converts_grey_only():
    class Cap:
        def __init__(self, img):
            self.img = img

        def read(self):
            return True, self.img

    assert hand_bench._Bgr(Cap(np.zeros((4, 6), np.uint8))).read()[1].shape == (4, 6, 3)
    assert hand_bench._Bgr(Cap(np.zeros((4, 6, 3), np.uint8))).read()[1].shape == (4, 6, 3)


def _res(hands):
    from types import SimpleNamespace as N
    pt = lambda x, y: N(x=x, y=y, z=0.0)
    return N(hand_world_landmarks=[[pt(0, 0)] * 21 for _ in hands],
             hand_landmarks=[[pt(x, 0.5)] * 21 for _, x, _ in hands],
             handedness=[[N(category_name=lab, score=s)] for lab, _, s in hands])


def test_multi_hand_handedness_and_identity():
    from kineticcomputing.interface.hand import MediaPipeHand

    det = MediaPipeHand.__new__(MediaPipeHand)
    from kineticcomputing.interface.hand import HandIdentity
    det._mirrored, det.identity = False, HandIdentity(2)
    # MediaPipe "Left" on an unflipped frame is the person's right hand
    a = det.frames_from_result(0.0, _res([("Left", 0.3, 0.9), ("Right", 0.7, 0.8)]))
    assert [(f.handedness, f.raw_handedness, f.track_id) for f in a] == [("Right", "Left", 0), ("Left", "Right", 1)]
    # both labels wrong in one frame: nearest wrist keeps the ids; order of detections is irrelevant
    b = det.frames_from_result(0.03, _res([("Left", 0.69, 0.9), ("Left", 0.31, 0.8)]))
    assert [f.track_id for f in b] == [0, 1] and b[0].img[0, 0] == 0.31
    # one hand leaves: the other keeps its id
    c = det.frames_from_result(0.06, _res([("Right", 0.7, 0.9)]))
    assert [f.track_id for f in c] == [1]
    assert len(det.frames_from_result(0.09, _res([]))) == 0
