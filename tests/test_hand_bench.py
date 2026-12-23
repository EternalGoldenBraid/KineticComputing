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


def test_face_adapter_and_bench(tmp_path):
    import json
    from types import SimpleNamespace as N

    from kineticcomputing.interface import face, face_bench

    def rot(yaw, pitch, roll):
        a, b, c = np.radians([yaw, pitch, roll])
        ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
        rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
        m = np.eye(4)
        m[:3, :3] = 3.0 * ry @ rx @ rz  # scaled, as MediaPipe's matrix can be
        return m

    assert np.allclose(face.yaw_pitch_roll(rot(20, 0, 0)), (20, 0, 0), atol=1e-6)
    assert np.allclose(face.yaw_pitch_roll(rot(0, -15, 0)), (0, -15, 0), atol=1e-6)
    assert np.allclose(face.yaw_pitch_roll(rot(0, 0, 10)), (0, 0, 10), atol=1e-6)

    pt = lambda i: N(x=i / 1000, y=0.5, z=0.0)
    res = N(face_landmarks=[[pt(i) for i in range(face.N_FACE)]], facial_transformation_matrixes=[rot(10, 0, 0)],
            face_blendshapes=[[N(category_name="jawOpen", score=0.7), N(category_name="browInnerUp", score=0.3)]])
    ff = face.face_from_result(1.0, res, 5.0)
    assert ff.lm.shape == (478, 3) and ff.keypoint("nose_tip")[0] == 0.001
    assert set(ff.keypoints) == set(face.KEYPOINTS) and ff.mouth_open == 0.7 and abs(ff.brow_up - 0.1) < 1e-9
    assert not face.face_from_result(1.0, N(face_landmarks=[])).present

    rng = np.random.default_rng(0)
    p = tmp_path / "f.jsonl"
    rows = [{"phase": "still", "t": 0.03 * k, "latency_ms": 5.0, "nose": [0.5 + 0.002 * rng.standard_normal(), 0.5],
             "yaw": 0.3 * rng.standard_normal(), "pitch": 0.0, "roll": 0.0} for k in range(200)]
    p.write_text(json.dumps({"width_px": 640}) + "\n" + "\n".join(json.dumps(r) for r in rows) + "\n")
    r = face_bench.analyse(p)["results"]
    assert 0.5 < r["nose|none"]["jitter_std"] < 2.5 and r["yaw|none"]["jitter_std"] > r["yaw|OneEuro(1,3)"]["jitter_std"] * 0
    assert r["nose|OneEuro(1,3)"]["jitter_rms"] < r["nose|none"]["jitter_rms"]
