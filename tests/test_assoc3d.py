"""Tests for WP7.26c: pose-graph-agnostic multi-instance cross-camera association and 3D tracks."""

import numpy as np

from kineticcomputing.interface.assoc3d import MultiFuser3D, Obs2D, pair_cost
from kineticcomputing.interface.camgeom import CameraPose, intrinsics
from kineticcomputing.interface.fuse3d import Camera3D
from kineticcomputing.interface.graph import HAND21, MP_POSE33


def _stereo_cams():
    K = intrinsics(640, 480, hfov_deg=60.0)
    a = np.deg2rad(25.0)
    R1 = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    t1 = np.array([-0.35, 0.0, 0.08])
    return {
        "c0": Camera3D(CameraPose(np.eye(3), np.zeros(3), K), sd=1.5),
        "c1": Camera3D(CameraPose(R1, t1, K), sd=1.5),
    }


def _skeleton_cloud(n: int, centre, scale: float, rng) -> np.ndarray:
    return np.asarray(centre, float) + rng.normal(0.0, scale, (n, 3))


def _obs(cam: Camera3D, X: np.ndarray, noise_px: float, rng, label: str = "") -> Obs2D:
    uv = cam.pose.project(X) + rng.normal(0.0, noise_px, (len(X), 2))
    return Obs2D(uv, np.full(len(X), 0.95), np.ones(len(X), bool), label=label)


def test_two_hands_swapped_order_and_flipped_handedness_stay_locked():
    rng = np.random.default_rng(7)
    cams = _stereo_cams()
    mf = MultiFuser3D(HAND21.n, cams, edges=HAND21.edges, capacity=2)
    base_L = _skeleton_cloud(HAND21.n, [-0.18, -0.02, 0.75], 0.035, rng)
    base_R = _skeleton_cloud(HAND21.n, [0.18, 0.04, 0.85], 0.035, rng)

    errs_L, errs_R = [], []
    slot_L, slot_R = None, None
    for k in range(25):
        t = k / 30.0
        X_L = base_L + np.array([0.04 * np.sin(t * 3.0), 0.02 * np.cos(t * 2.0), 0.03 * np.sin(t)])
        X_R = base_R + np.array([-0.04 * np.sin(t * 2.5), -0.02 * np.sin(t * 2.0), -0.03 * np.cos(t)])
        # Camera 0 sees [L, R] with true labels; camera 1 sees [R, L] with FLIPPED labels!
        dets = {
            "c0": [_obs(cams["c0"], X_L, 0.8, rng, "Left"), _obs(cams["c0"], X_R, 0.8, rng, "Right")],
            "c1": [_obs(cams["c1"], X_R, 0.8, rng, "Left"), _obs(cams["c1"], X_L, 0.8, rng, "Right")],
        }
        posts = mf.update(t, dets)
        assert len(posts) == 2
        if slot_L is None:
            d0L = np.linalg.norm(posts[0].mean - X_L, axis=1).mean()
            d1L = np.linalg.norm(posts[1].mean - X_L, axis=1).mean()
            slot_L, slot_R = (0, 1) if d0L < d1L else (1, 0)
        errs_L.append(float(np.linalg.norm(posts[slot_L].mean - X_L, axis=1).mean()))
        errs_R.append(float(np.linalg.norm(posts[slot_R].mean - X_R, axis=1).mean()))

    # Both tracks stay locked to their physical hand with sub-centimetre error (never hybridised)
    assert np.median(errs_L[5:]) < 0.015
    assert np.median(errs_R[5:]) < 0.015


def test_generic_body_pose_graph_with_no_labels():
    rng = np.random.default_rng(11)
    cams = _stereo_cams()
    mf = MultiFuser3D(MP_POSE33.n, cams, edges=MP_POSE33.edges, capacity=2)
    base_A = _skeleton_cloud(MP_POSE33.n, [-0.25, 0.0, 1.4], 0.12, rng)
    base_B = _skeleton_cloud(MP_POSE33.n, [0.25, 0.05, 1.6], 0.12, rng)

    slot_A, slot_B = None, None
    for k in range(15):
        t = k / 30.0
        X_A = base_A + np.array([0.05 * np.sin(t * 2.0), 0.0, 0.0])
        X_B = base_B + np.array([-0.05 * np.cos(t * 2.0), 0.0, 0.0])
        dets = {
            "c0": [_obs(cams["c0"], X_A, 1.0, rng, ""), _obs(cams["c0"], X_B, 1.0, rng, "")],
            "c1": [_obs(cams["c1"], X_B, 1.0, rng, ""), _obs(cams["c1"], X_A, 1.0, rng, "")],
        }
        posts = mf.update(t, dets)
        assert len(posts) == 2
        if slot_A is None:
            slot_A, slot_B = (0, 1) if np.linalg.norm(posts[0].mean - X_A) < np.linalg.norm(posts[1].mean - X_A) else (1, 0)
        assert np.linalg.norm(posts[slot_A].mean - X_A, axis=1).mean() < 0.03
        assert np.linalg.norm(posts[slot_B].mean - X_B, axis=1).mean() < 0.03


def test_edge_sigma_ignores_deformable_edges_and_penalises_rigid_mismatch():
    rng = np.random.default_rng(3)
    cams = _stereo_cams()
    edges = ((0, 1), (1, 2), (2, 3))
    X = np.array([[0.0, 0.0, 0.8], [0.1, 0.0, 0.8], [0.1, 0.1, 0.8], [0.2, 0.1, 0.8]])
    o0 = _obs(cams["c0"], X, 0.0, rng)
    o1 = _obs(cams["c1"], X, 0.0, rng)

    # Edge 2 stretched 3x relative to reference: rigid sigma penalises heavily, inf sigma ignores it
    ref = np.array([0.1, 0.1, 0.03])
    c_rigid, _ = pair_cost(cams["c0"], cams["c1"], o0, o1, edges=edges, edge_sigma=np.array([0.2, 0.2, 0.2]), ref_edge_len=ref)
    c_deform, _ = pair_cost(cams["c0"], cams["c1"], o0, o1, edges=edges, edge_sigma=np.array([0.2, 0.2, np.inf]), ref_edge_len=ref)
    assert c_rigid > c_deform + 20.0
    assert c_deform < 1.0


def test_partial_occlusion_and_track_timeout():
    rng = np.random.default_rng(5)
    cams = _stereo_cams()
    mf = MultiFuser3D(HAND21.n, cams, edges=HAND21.edges, capacity=2, timeout=0.3)
    X0 = _skeleton_cloud(HAND21.n, [-0.15, 0.0, 0.8], 0.03, rng)
    X1 = _skeleton_cloud(HAND21.n, [0.15, 0.0, 0.8], 0.03, rng)

    posts = mf.update(0.0, {
        "c0": [_obs(cams["c0"], X0, 0.5, rng), _obs(cams["c0"], X1, 0.5, rng)],
        "c1": [_obs(cams["c1"], X1, 0.5, rng), _obs(cams["c1"], X0, 0.5, rng)],
    })
    assert len(posts) == 2

    # Camera 1 loses X1; track still updates monocularly from camera 0
    posts2 = mf.update(0.05, {
        "c0": [_obs(cams["c0"], X0, 0.5, rng), _obs(cams["c0"], X1, 0.5, rng)],
        "c1": [_obs(cams["c1"], X0, 0.5, rng)],
    })
    assert len(posts2) == 2

    # After timeout with no detections, both tracks expire cleanly
    posts3 = mf.update(1.0, {"c0": [], "c1": []})
    assert posts3 == {} and len(mf.tracks) == 0


def test_multicam_hand_input_tracks_two_hands_via_assoc3d(tmp_path):
    from types import SimpleNamespace as NS

    from kineticcomputing.interface.calibrate_online import OnlineCalibrator
    from kineticcomputing.interface.hand import HandFrame
    from kineticcomputing.interface.sources import MultiCamHandInput

    rng = np.random.default_rng(19)
    cams = _stereo_cams()
    oc = OnlineCalibrator([cams["c0"].pose.K, cams["c1"].pose.K])
    for _ in range(30):
        X = _skeleton_cloud(HAND21.n, [rng.uniform(-0.15, 0.15), rng.uniform(-0.1, 0.1), rng.uniform(0.6, 0.9)], 0.04, rng)
        oc.update(0.0, {
            0: (cams["c0"].pose.project(X), np.ones(HAND21.n, bool)),
            1: (cams["c1"].pose.project(X), np.ones(HAND21.n, bool)),
        })
    cal_path = tmp_path / "cal.json"
    oc.save(cal_path)

    class _FakeWorker:
        def __init__(self, idx, tag):
            self.cam = NS(index=idx, tag=tag, name=f"cam{idx}", grey=False)
            self.fps, self.mean, self.aspect = 30.0, 0.5, 4 / 3
            self._seq, self._t, self._hands = 0, 0.0, []
        def push(self, t, hands):
            self._seq += 1
            self._t, self._hands = t, hands
        def latest(self):
            return self._seq, self._t, self._hands
        def close(self):
            pass

    w0, w1 = _FakeWorker(0, "0:RGB"), _FakeWorker(1, "1:RGB")
    inp = MultiCamHandInput([w0, w1], start=False)
    inp.use_calibration(cal_path)
    assert inp.mf3 is not None and inp.fusion_mode == "3D (calibrated)"

    X_L = _skeleton_cloud(HAND21.n, [-0.15, 0.0, 0.75], 0.03, rng)
    X_R = _skeleton_cloud(HAND21.n, [0.15, 0.02, 0.80], 0.03, rng)
    p0 = inp.f3.cams["0:RGB"].pose
    p1 = inp.f3.cams["1:RGB"].pose
    sz0, sz1 = np.asarray(inp.f3_sizes["0:RGB"]), np.asarray(inp.f3_sizes["1:RGB"])

    def _hf(t, pose, sz, X, raw):
        return HandFrame(t, np.zeros((21, 3)), np.ones(21), 1.0, pose.project(X) / sz, raw, False, 0, 0.95, raw)

    for k in range(5):
        t = (k + 1) / 30.0
        w0.push(t, [_hf(t, p0, sz0, X_L, "Left"), _hf(t, p0, sz0, X_R, "Right")])
        # Swapped order + flipped raw handedness in camera 1
        w1.push(t, [_hf(t, p1, sz1, X_R, "Left"), _hf(t, p1, sz1, X_L, "Right")])
        inp.step()

    assert len(inp.posts3) == 2
    assert inp.post3 is not None and inp.post3.ok.any()


def _norm_cloud(center, n=21, radius=0.04, rng=None):
    rng = rng or np.random.default_rng(0)
    return np.asarray(center, float) + rng.normal(0.0, radius, (n, 2))


def test_track_pairer_one_moving_one_still_without_calibration():
    """Uncalibrated temporal evidence: one hand moves, one is still, detector order shuffled every frame."""
    from kineticcomputing.interface.assoc3d import TrackPairer

    rng = np.random.default_rng(11)
    base_a0, base_a1 = _norm_cloud([0.25, 0.50], rng=rng), _norm_cloud([0.75, 0.50], rng=rng)
    base_b0, base_b1 = _norm_cloud([0.72, 0.48], rng=rng), _norm_cloud([0.28, 0.52], rng=rng)
    ok = np.ones(21, bool)
    tp = TrackPairer(ref="cam0", edges=HAND21.edges)

    decided_frames = []
    for k in range(30):
        t = k / 30.0
        # Physical hand H0 moves in both cameras (with different scale in cam1); H1 is still
        dx = 0.08 * np.sin(2.0 * np.pi * 1.5 * t)
        dy = 0.05 * np.cos(2.0 * np.pi * 1.5 * t)
        pa_H0 = base_a0 + [dx, dy]
        pa_H1 = base_a1.copy()
        pb_H0 = base_b0 + [0.6 * dx, 0.6 * dy]
        pb_H1 = base_b1.copy()

        # Deliberately shuffle detector list order on every frame
        da = [(pa_H0, ok, "H0"), (pa_H1, ok, "H1")]
        db = [(pb_H0, ok, "H0"), (pb_H1, ok, "H1")]
        if k % 2 == 1:
            da.reverse()
        if k % 3 != 0:
            db.reverse()
        step = tp.update(t, {"cam0": da, "cam1": db})
        if step.status in ("decided", "revised"):
            decided_frames.extend(step.frames)

    assert decided_frames, "expected temporal evidence to resolve pairing"
    # Every emitted paired frame must match the same true physical hand across cam0 and cam1
    assert all(f["cam0"] == f["cam1"] for _, f in decided_frames)
    assert {"H0", "H1"} == {f["cam0"] for _, f in decided_frames}


def test_track_pairer_both_moving_differently_without_calibration():
    """Uncalibrated temporal evidence: both hands move with distinct waveforms and different camera scales."""
    from kineticcomputing.interface.assoc3d import TrackPairer

    rng = np.random.default_rng(12)
    base_a0, base_a1 = _norm_cloud([0.25, 0.50], rng=rng), _norm_cloud([0.75, 0.50], rng=rng)
    base_b0, base_b1 = _norm_cloud([0.70, 0.50], rng=rng), _norm_cloud([0.30, 0.50], rng=rng)
    ok = np.ones(21, bool)
    tp = TrackPairer(ref="cam0", edges=HAND21.edges)

    decided_frames = []
    for k in range(50):
        t = k / 30.0
        # H0 moves in bursts on the first half of each cycle; H1 moves in bursts on the opposite half
        amp0 = 0.06 if (k % 16) < 8 else 0.0
        amp1 = 0.0 if (k % 16) < 8 else 0.06
        m0 = np.array([amp0 * np.sin(0.9 * k), amp0 * np.cos(0.9 * k)])
        m1 = np.array([amp1 * np.sin(1.3 * k), amp1 * np.cos(1.3 * k)])
        pa_H0, pa_H1 = base_a0 + m0, base_a1 + m1
        # Different camera distance scale (1.4x vs 0.7x)
        pb_H0, pb_H1 = base_b0 + 1.4 * m0, base_b1 + 0.7 * m1
        da = [(pa_H0, ok, "H0"), (pa_H1, ok, "H1")]
        db = [(pb_H1, ok, "H1"), (pb_H0, ok, "H0")]
        step = tp.update(t, {"cam0": da, "cam1": db})
        if step.status in ("decided", "revised"):
            decided_frames.extend(step.frames)

    assert decided_frames, "expected distinct motion waveforms to resolve pairing"
    assert all(f["cam0"] == f["cam1"] for _, f in decided_frames)


def test_track_pairer_both_still_and_identical_motion_stay_undecided():
    """Both hands still OR both hands moving identically give zero disambiguating signal -> stays undecided."""
    from kineticcomputing.interface.assoc3d import TrackPairer

    rng = np.random.default_rng(13)
    base_a0, base_a1 = _norm_cloud([0.25, 0.50], rng=rng), _norm_cloud([0.75, 0.50], rng=rng)
    base_b0, base_b1 = _norm_cloud([0.75, 0.50], rng=rng), _norm_cloud([0.25, 0.50], rng=rng)
    ok = np.ones(21, bool)

    # Case 1: both completely still
    tp_still = TrackPairer(ref="cam0", edges=HAND21.edges)
    for k in range(30):
        step = tp_still.update(k / 30.0, {
            "cam0": [(base_a0, ok, "H0"), (base_a1, ok, "H1")],
            "cam1": [(base_b0, ok, "H0"), (base_b1, ok, "H1")],
        })
        assert step.status == "undecided"
        assert step.frames == []

    # Case 2: both moving identically
    tp_ident = TrackPairer(ref="cam0", edges=HAND21.edges)
    for k in range(30):
        t = k / 30.0
        shift = np.array([0.07 * np.sin(2.0 * np.pi * 1.5 * t), 0.04 * np.cos(2.0 * np.pi * 1.5 * t)])
        step = tp_ident.update(t, {
            "cam0": [(base_a0 + shift, ok, "H0"), (base_a1 + shift, ok, "H1")],
            "cam1": [(base_b0 + shift, ok, "H0"), (base_b1 + shift, ok, "H1")],
        })
        assert step.status == "undecided"
        assert step.frames == []


def test_track_pairer_revises_on_mid_sequence_swap():
    """Loop closure over time: if evidence flips mid-sequence, TrackPairer revises and re-assigns buffered frames."""
    from kineticcomputing.interface.assoc3d import TrackPairer

    rng = np.random.default_rng(14)
    base_a0, base_a1 = _norm_cloud([0.25, 0.50], rng=rng), _norm_cloud([0.75, 0.50], rng=rng)
    base_b0, base_b1 = _norm_cloud([0.25, 0.50], rng=rng), _norm_cloud([0.75, 0.50], rng=rng)
    ok = np.ones(21, bool)
    tp = TrackPairer(ref="cam0", edges=HAND21.edges, window=30)

    initial_map = None
    revised_step = None
    # Phase 1: track 0 in cam0 moves with track 0 in cam1; track 1 is still
    for k in range(25):
        t = k / 30.0
        m = np.array([0.07 * np.sin(2.0 * np.pi * 1.5 * t), 0.04 * np.cos(2.0 * np.pi * 1.5 * t)])
        step = tp.update(t, {
            "cam0": [(base_a0 + m, ok, "A0"), (base_a1, ok, "A1")],
            "cam1": [(base_b0 + m, ok, "B0"), (base_b1, ok, "B1")],
        })
        if step.status == "decided" and initial_map is None:
            initial_map = dict(tp.decided["cam1"])

    assert initial_map == {0: 0, 1: 1}

    # Phase 2: evidence flips — track 0 in cam0 now moves with track 1 in cam1!
    for k in range(25, 75):
        t = k / 30.0
        m = np.array([0.07 * np.sin(2.0 * np.pi * 1.5 * t), 0.04 * np.cos(2.0 * np.pi * 1.5 * t)])
        step = tp.update(t, {
            "cam0": [(base_a0 + m, ok, "A0"), (base_a1, ok, "A1")],
            "cam1": [(base_b0, ok, "B0"), (base_b1 + m, ok, "B1")],
        })
        if step.revised:
            revised_step = step
            break

    assert revised_step is not None, "expected TrackPairer to revise pairing after mid-sequence flip"
    assert revised_step.status == "revised"
    assert tp.decided["cam1"] == {0: 1, 1: 0}
    assert any(f["cam0"] == "A0" and f["cam1"] == "B1" for _, f in revised_step.frames)


def test_track_pairer_rough_calibration_resolves_still_hands():
    """Once rough Camera3D poses exist, geometric pair_cost resolves even completely still hands."""
    from kineticcomputing.interface.assoc3d import TrackPairer

    rng = np.random.default_rng(15)
    cams = _stereo_cams()
    X_L = _skeleton_cloud(HAND21.n, [-0.15, 0.0, 0.75], 0.03, rng)
    X_R = _skeleton_cloud(HAND21.n, [0.15, 0.02, 0.80], 0.03, rng)
    sz = np.array([640.0, 480.0])
    ok = np.ones(HAND21.n, bool)
    p0_L, p0_R = cams["c0"].pose.project(X_L) / sz, cams["c0"].pose.project(X_R) / sz
    p1_L, p1_R = cams["c1"].pose.project(X_L) / sz, cams["c1"].pose.project(X_R) / sz

    tp = TrackPairer(ref="c0", edges=HAND21.edges)
    step = None
    for k in range(4):
        step = tp.update(
            k / 30.0,
            {"c0": [(p0_L, ok, "L"), (p0_R, ok, "R")], "c1": [(p1_R, ok, "R"), (p1_L, ok, "L")]},
            cams=cams,
            sizes={"c0": (640.0, 480.0), "c1": (640.0, 480.0)},
        )
    assert step is not None and step.status == "decided"
    assert "geometry" in step.source
    assert all(f["c0"] == f["c1"] for _, f in step.frames)


def test_unified_stream_multi_skeleton_and_gated_pose_push():
    """UnifiedStream handles hand21 + mp_pose33 + face10 concurrently and only pushes poses when poses_for_push() accepts."""
    from kineticcomputing.interface.assoc3d import UnifiedStream
    from kineticcomputing.interface.graph import EDGE_SIGMA, FACE10, HAND21, MP_POSE33

    cams = _stereo_cams()
    poses = {k: c.pose for k, c in cams.items()}

    class _MockCal:
        def __init__(self):
            self.registered = {}
            self.tracks = []
            self.allow_push = False
            self.pose_push_reason = "waiting for agree"

        def register_skeleton(self, name, edges, sigma=None):
            self.registered[name] = (edges, sigma)

        def update_track(self, t, track_id, skeleton, obs):
            self.tracks.append((t, track_id, skeleton, set(obs)))

        def poses_for_push(self):
            return poses if self.allow_push else None

    cal = _MockCal()
    stream = UnifiedStream(ref="c0", cal=cal, sizes={"c0": (640.0, 480.0), "c1": (640.0, 480.0)})
    for sk in (HAND21, MP_POSE33, FACE10):
        stream.register(sk, edge_sigma=EDGE_SIGMA[sk.name])
    assert set(cal.registered) == {"hand21", "mp_pose33", "face10"}

    rng = np.random.default_rng(123)
    X_hand = _skeleton_cloud(HAND21.n, [-0.15, 0.0, 0.85], 0.035, rng)
    X_pose = np.array([0.0, 0.0, 1.4]) + rng.normal(0, 0.15, (MP_POSE33.n, 3))
    X_face = np.array([0.0, -0.2, 0.9]) + rng.normal(0, 0.04, (FACE10.n, 3))

    def _proj_norm(cam, X):
        return cam.pose.project(X) / np.array([640.0, 480.0])

    dets = {
        "hand21": {
            "c0": [(_proj_norm(cams["c0"], X_hand), np.ones(HAND21.n, bool), (_proj_norm(cams["c0"], X_hand), np.ones(HAND21.n, bool)))],
            "c1": [(_proj_norm(cams["c1"], X_hand), np.ones(HAND21.n, bool), (_proj_norm(cams["c1"], X_hand), np.ones(HAND21.n, bool)))],
        },
        "mp_pose33": {
            "c0": [(_proj_norm(cams["c0"], X_pose), np.ones(MP_POSE33.n, bool), (_proj_norm(cams["c0"], X_pose), np.ones(MP_POSE33.n, bool)))],
            "c1": [(_proj_norm(cams["c1"], X_pose), np.ones(MP_POSE33.n, bool), (_proj_norm(cams["c1"], X_pose), np.ones(MP_POSE33.n, bool)))],
        },
        "face10": {
            "c0": [(_proj_norm(cams["c0"], X_face), np.ones(FACE10.n, bool), (_proj_norm(cams["c0"], X_face), np.ones(FACE10.n, bool)))],
            "c1": [(_proj_norm(cams["c1"], X_face), np.ones(FACE10.n, bool), (_proj_norm(cams["c1"], X_face), np.ones(FACE10.n, bool)))],
        },
    }

    # Gate closed -> calibration ticks emitted for all 3 skeletons, but no 3D fusion poses pushed yet
    st1 = stream.update(0.0, dets)
    assert st1.poses_pushed is False
    assert st1.tracks == {}
    assert {s for _, _, s, _ in cal.tracks} == {"hand21", "mp_pose33", "face10"}

    # Gate opens -> poses pushed to all 3 MultiFuser3D instances and 3D tracks recover all 3 skeletons
    cal.allow_push = True
    cal.pose_push_reason = "agree, reproj improved"
    st2 = stream.update(1 / 30.0, dets)
    assert st2.poses_pushed is True
    assert set(st2.tracks) == {"hand21", "mp_pose33", "face10"}
    assert len(st2.tracks["hand21"]) == 1 and len(st2.tracks["mp_pose33"]) == 1 and len(st2.tracks["face10"]) == 1
    assert np.median(np.linalg.norm(st2.tracks["face10"][0].mean - X_face, axis=1)) < 0.02
    assert np.median(np.linalg.norm(st2.tracks["mp_pose33"][0].mean - X_pose, axis=1)) < 0.02


