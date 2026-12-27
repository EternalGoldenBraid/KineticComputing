import numpy as np

from kineticcomputing.interface.calibrate_online import OnlineCalibrator, default_path, identity_matches, layout
from kineticcomputing.interface.camgeom import CameraPose, intrinsics

K = intrinsics(640, 480, 60)


def rot_y(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def rot_x(a):
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


# camera i sees the scene from a pose; the reference (0) is the identity
TRUE = [CameraPose(np.eye(3), np.zeros(3), K), CameraPose(rot_y(0.3), np.array([-0.3, 0.0, 0.05]), K),
        CameraPose(rot_y(-0.25) @ rot_x(0.1), np.array([0.35, 0.05, 0.0]), K), CameraPose(rot_x(-0.2), np.array([0.0, 0.3, 0.05]), K)]


def stream(rng, n_frames, cams, noise=0.5, n=21):
    base = rng.normal(0, 0.05, (n, 3))
    for k in range(n_frames):
        X = base + rng.normal(0, 0.03, (n, 3)) + np.array([*rng.normal(0, 0.12, 2), 0.8 + rng.normal(0, 0.12)])
        yield float(k), {i: (TRUE[i].project(X) + rng.normal(0, noise, (n, 2)), None) for i in cams}


def err(pose, truth):
    ang = np.degrees(np.arccos(np.clip((np.trace(pose.R @ truth.R.T) - 1) / 2, -1, 1)))
    u, v = pose.t / np.linalg.norm(pose.t), truth.t / np.linalg.norm(truth.t)
    return ang, np.degrees(np.arccos(np.clip(u @ v, -1, 1)))


def test_layouts_face_the_origin_and_are_distinct():
    for kind in ("sphere", "square"):
        ps = layout(kind, 5)
        assert len(ps) == 5 and len({tuple(np.round(p.centre, 3)) for p in ps}) == 5
        for p in ps:
            assert np.allclose(p.R @ p.R.T, np.eye(3), atol=1e-9) and p.R[2] @ (-p.centre) > 0 or kind == "square"
    assert np.allclose([np.linalg.norm(p.centre) for p in layout("sphere", 6, radius=2.0)], 2.0)


def test_converges_from_placeholders_on_one_global_scale_and_adding_a_camera_keeps_the_others():
    rng = np.random.default_rng(0)
    oc = OnlineCalibrator([K] * 4, ref=0)
    for i in (2, 3):
        oc.remove_camera(i)
    s0 = oc.state()
    assert s0[1]["placeholder"] and s0[1]["verdict"] == "pending"
    for t, o in stream(rng, 70, (0, 1)):
        oc.update(t, o)
    s1 = oc.state()[1]
    assert s1["calibrated"] and max(err(s1["pose"], TRUE[1])) < 4, err(s1["pose"], TRUE[1])
    pose_before = oc.state()[1]["pose"]
    for i in (2, 3):
        oc.add_camera(i)
    assert oc.state()[1]["calibrated"] and oc.state()[2]["placeholder"]
    for t, o in stream(rng, 90, (0, 1, 2, 3)):
        oc.update(t, o)
    st = oc.state()
    ratios = []
    for i in (1, 2, 3):
        assert st[i]["calibrated"] and max(err(st[i]["pose"], TRUE[i])) < 4, (i, err(st[i]["pose"], TRUE[i]))
        ratios.append(np.linalg.norm(st[i]["pose"].t) / np.linalg.norm(TRUE[i].t))
    assert max(ratios) / min(ratios) < 1.25, ratios  # one global scale
    assert max(err(pose_before, st[1]["pose"])) < 4  # camera 1 was not reset
    assert all(st[i]["verdict"] == "agree" for i in (1, 2, 3)), {i: st[i]["reasons"] for i in (1, 2, 3)}


def test_near_duplicate_frames_dropped_and_window_bounded():
    rng = np.random.default_rng(1)
    oc = OnlineCalibrator([K, K], window=20)
    t, o = next(stream(rng, 1, (0, 1)))
    assert oc.update(t, o) and not oc.update(t + 1, o)
    for t, o in stream(rng, 60, (0, 1)):
        oc.update(t, o)
    assert len(oc.frames) <= 20


def _fitted(rng, cams=(0, 1), n=60, **kw):
    oc = OnlineCalibrator([K] * (max(cams) + 1), **kw)
    for i in cams:
        oc.set_identity(i, f"Cam {i}", 640, 480, i)
    for t, o in stream(rng, n, cams):
        oc.update(t, o)
    return oc


def test_save_load_roundtrip_and_identity_matching(tmp_path):
    oc = _fitted(np.random.default_rng(2))
    path = oc.save(tmp_path / "c.json", now="2026-12-26T12:00:00+00:00")
    assert "pts" not in path.read_text() and "obs" not in path.read_text()
    ld = OnlineCalibrator.load(path)
    a, b = oc.state()[1], ld.state()[1]
    assert np.allclose(a["pose"].R, b["pose"].R) and np.allclose(a["pose"].t, b["pose"].t)
    assert b["loaded"] and b["calibrated"] and b["identity"]["label"] == "Cam 1" and b["K_source"] == "fov-guess"
    same = [{"label": "Cam 0", "width": 640, "height": 480, "index": 0}, {"label": "Cam 1", "width": 640, "height": 480, "index": 1}]
    assert identity_matches(ld, same) == {0: 0, 1: 1} and identity_matches(path, same[::-1]) == {0: 1, 1: 0}
    other = [{"label": "USB cam", "width": 640, "height": 480, "index": 0}, same[1]]
    assert identity_matches(ld, other) == {0: None, 1: 1}
    assert identity_matches(ld, [{**same[0], "width": 1280}, same[1]])[0] is None
    assert default_path(list(ld.identities.values()), "20261226").name.startswith("calib-cam-0")


def test_loaded_calibration_refines_and_drift_is_detected(tmp_path):
    path = _fitted(np.random.default_rng(3)).save(tmp_path / "c.json")
    ok = OnlineCalibrator.load(path)
    for t, o in stream(np.random.default_rng(4), 30, (0, 1)):
        ok.update(t, o)
    assert ok.drift_check() == "ok" and ok.state()[1]["calibrated"]
    bumped = OnlineCalibrator.load(path)
    TRUE[1] = CameraPose(rot_y(0.3) @ rot_x(0.12), TRUE[1].t, K)  # camera 1 pitched by about 7 degrees
    try:
        for t, o in stream(np.random.default_rng(5), 30, (0, 1)):
            bumped.update(t, o)
    finally:
        TRUE[1] = CameraPose(rot_y(0.3), np.array([-0.3, 0.0, 0.05]), K)
    assert bumped.drift_check() == "moved?"


def test_same_device_pair_is_flagged():
    oc = OnlineCalibrator([K, K])
    oc.set_identity(0, "Integrated Camera", 640, 480, 0)
    oc.set_identity(1, "Integrated Camera", 640, 480, 1)
    for t, o in stream(np.random.default_rng(6), 40, (0, 1)):
        oc.update(t, o)
    st = oc.state()[1]
    assert st["verdict"] == "disagree" and any("same device" in r for r in st["reasons"])


def test_warm_up_reports_nan_and_calibrating_not_garbage():
    from kineticcomputing.interface.camgeom import calibrate

    rng = np.random.default_rng(7)
    t, o = next(stream(rng, 1, (0, 1), n=8))
    cal = calibrate(K, K, [(o[0][0], o[1][0], None)])
    assert not cal.defined and cal.verdict == "calibrating" and np.isnan(cal.reproj_px).all() and np.isnan(cal.epipolar_px)
    oc = OnlineCalibrator([K, K], min_frames=1, solve_every=1)
    assert oc.update(t, o)
    st = oc.state()[1]
    assert st["verdict"] == "calibrating" and not st["calibrated"] and np.isnan(st["reproj_px"]) and np.isnan(st["rotation_sd_deg"])
    assert "match" in st["reasons"][0]
    # with unrelated random points (no geometry) a solve must never report a runaway magnitude
    junk = OnlineCalibrator([K, K], min_frames=2, solve_every=1, min_div_px=0)
    for k in range(10):
        junk.update(float(k), {0: (rng.uniform(0, 640, (21, 2)), None), 1: (rng.uniform(0, 640, (21, 2)), None)})
    r = junk.state()[1]["reproj_px"]
    assert np.isnan(r) or r < 1e3


# --- known geometry, skeleton consistency, focal refinement (WP7.25, #17042) ---
EDGES = [(i, i + 1) for i in range(7)] + [(0, 4), (2, 6)]


def hand_stream(rng, n_frames, cams, noise=0.5, scale=1.0, poses=TRUE, cameras_K=None):
    """A rigid-ish articulated target: constant bone lengths (a chain with cross links), moving and rotating in front of the cameras."""
    base = np.array([[np.cos(a) * 0.08, np.sin(a) * 0.08, 0.02 * (k % 3)] for k, a in enumerate(np.linspace(0, 5, 8))])
    for k in range(n_frames):
        R = rot_y(rng.uniform(-0.8, 0.8)) @ rot_x(rng.uniform(-0.8, 0.8))
        X = base @ R.T + np.array([*rng.normal(0, 0.1, 2), 0.8 + rng.normal(0, 0.1)])
        yield float(k), {i: (poses[i].project(X) + rng.normal(0, noise, (8, 2)), None) for i in cams}


def fit_hand(rng, n=70, **kw):
    oc = OnlineCalibrator([K, K], **kw)
    for t, o in hand_stream(rng, n, (0, 1)):
        oc.update(t, o)
    return oc


def test_known_baseline_fixes_scale_and_direction_error_is_reported():
    d = float(np.linalg.norm(TRUE[1].t))
    oc = OnlineCalibrator([K, K])
    oc.set_known_baseline(1, d, direction=TRUE[1].centre)  # centre direction, not t (the camera is rotated)
    for t, o in stream(np.random.default_rng(0), 70, (0, 1)):
        oc.update(t, o)
    assert abs(np.linalg.norm(oc.state()[1]["pose"].t) - d) < 1e-6
    gt = oc.ground_truth_check()[1]
    assert gt["direction_err_deg"] < 4 and gt["baseline_err"] is None  # the entry fixes the scale, so no length check
    bad = OnlineCalibrator([K, K])
    bad.set_known_baseline(1, d, direction=rot_y(0.5) @ TRUE[1].centre)  # a wrongly entered direction shows up as error
    for t, o in stream(np.random.default_rng(0), 70, (0, 1)):
        bad.update(t, o)
    assert bad.ground_truth_check()[1]["direction_err_deg"] > 20


def test_known_bone_gives_independent_baseline_check_and_bone_lengths():
    oc = OnlineCalibrator([K, K])
    base0 = np.array([[np.cos(a) * 0.08, np.sin(a) * 0.08, 0.02 * (k % 3)] for k, a in enumerate(np.linspace(0, 5, 8))])
    L = float(np.linalg.norm(base0[0] - base0[1]))
    oc.set_bones(EDGES, known={(0, 1): L})
    oc.set_known_baseline(1, float(np.linalg.norm(TRUE[1].t)))
    for t, o in hand_stream(np.random.default_rng(1), 80, (0, 1)):
        oc.update(t, o)
    gt = oc.ground_truth_check()[1]
    assert gt["scale_from"] == "bones" and abs(gt["baseline_err"]) < 0.1, gt
    rep = oc.bone_report()
    assert abs(rep["bones"][(0, 1)]["length"] - L) / L < 0.02
    other = rep["bones"][(2, 3)]
    assert abs(other["length"] - np.linalg.norm(base0[2] - base0[3])) < 0.01 and len(rep["node_px"]) == 8


def test_bone_cv_exposes_a_wrong_calibration():
    oc = fit_hand(np.random.default_rng(2))
    good = np.nanmean([b["cv"] for b in oc.bone_stats(EDGES)])
    p = oc._pose[1]
    oc._pose[1] = CameraPose(rot_x(0.3) @ p.R, p.t, p.K)  # a calibration error
    bad = np.nanmean([b["cv"] for b in oc.bone_stats(EDGES)])
    assert good < 0.05 and bad > 1.5 * good, (good, bad)


def test_focal_refinement_recovers_a_wrong_fov_and_flags_weak_determination():
    Kw = intrinsics(640, 480, 75)  # a wrong guess: the truth is 60 deg
    oc = OnlineCalibrator([Kw, Kw], refine_focal=True, window=80)
    oc.set_bones(EDGES)
    for t, o in hand_stream(np.random.default_rng(3), 80, (0, 1)):
        oc.update(t, o)
    s = oc.state()
    assert "focal_sd_px" in s[1] and s[1]["focal_sd_px"] > 0
    assert abs(s[1]["focal_px"] - K[0, 0]) < 0.03 * K[0, 0] and not s[1]["focal_weak"], (s[1]["focal_px"], K[0, 0], Kw[0, 0])


def test_verdict_stays_calibrating_until_enough_frames_and_non_planar():
    oc = OnlineCalibrator([K, K])
    rng = np.random.default_rng(5)
    early = None
    for t, o in stream(rng, 70, (0, 1)):
        oc.update(t, o)
        if len(oc.frames) == 12 and oc.state()[1]["calibrated"]:
            early = oc.state()[1]
    if early is not None:
        assert early["verdict"] == "calibrating"
    final = oc.state()[1]
    assert final["verdict"] in ("agree", "disagree") and final["n_frames"] >= 30


def test_known_entries_persist_and_reasons_are_not_duplicated(tmp_path):
    oc = OnlineCalibrator([K, K])
    oc.set_known_baseline(1, 0.3, direction=TRUE[1].centre)
    oc.set_bones(EDGES, known={(0, 1): 0.05})
    for t, o in stream(np.random.default_rng(0), 40, (0, 1)):
        oc.update(t, o)
        for r in (oc.state()[1]["reasons"],):
            assert len([x for x in r if "planar" in x]) <= 1 and len([x for x in r if "otation" in x and "spread" in x or "unstable" in x]) <= 1
    path = oc.save(tmp_path / "c.json")
    back = OnlineCalibrator.load(path)
    assert back.known[1]["distance"] == 0.3 and np.allclose(back.known[1]["direction"], TRUE[1].centre / np.linalg.norm(TRUE[1].centre))
    assert back.bones == EDGES and back.bone_known == {(0, 1): 0.05}


def test_entering_a_baseline_rescales_existing_poses_immediately():
    oc = _fitted(np.random.default_rng(0), n=60)
    before = oc.state()[1]["pose"]
    oc.set_known_baseline(1, 0.5)
    after = oc.state()[1]["pose"]
    assert abs(np.linalg.norm(after.t) - 0.5) < 1e-9 and np.allclose(after.R, before.R)
    oc.set_known_pose(1, TRUE[1])
    gt = oc.ground_truth_check()[1]
    assert np.allclose(oc.state()[1]["pose"].t, TRUE[1].t) and gt["rotation_err_deg"] < 4


def test_tracks_of_two_skeletons_share_bones_per_skeleton_and_do_not_mix():
    rng = np.random.default_rng(4)
    oc = OnlineCalibrator([K, K], window=40)
    chain = [(i, i + 1) for i in range(7)]
    oc.register_skeleton("hand", chain + [(0, 4)])
    oc.register_skeleton("body", [(0, 1), (1, 2), (2, 3)], sigma=[0.05, np.inf, 0.05])  # one deformable edge excluded
    hand = np.array([[np.cos(a) * 0.08, np.sin(a) * 0.08, 0.02 * (k % 3)] for k, a in enumerate(np.linspace(0, 5, 8))])
    body = np.array([[0, 0, 0], [0.0, 0.3, 0], [0.25, 0.45, 0.05], [0.3, 0.7, 0.0]])
    for k in range(60):
        R = rot_y(rng.uniform(-0.7, 0.7)) @ rot_x(rng.uniform(-0.7, 0.7))
        for tid, sk, base, n in ((0, "hand", hand, 8), (1, "hand", hand + 0.0, 8), (2, "body", body, 4)):
            X = base @ R.T + np.array([*rng.normal(0, 0.15, 2), 0.9 + rng.normal(0, 0.12)]) + (0.15 if tid == 1 else 0)
            oc.update_track(float(k), tid, sk, {i: (TRUE[i].project(X) + rng.normal(0, 0.5, (n, 2)), None) for i in (0, 1)})
    st = oc.state()[1]
    assert st["calibrated"] and max(err(st["pose"], TRUE[1])) < 4
    rep = oc.bone_report()["bones"]
    assert ("body", 0, 1) in rep and ("body", 1, 2) not in rep and ("hand", 0, 1) in rep
    ratio = rep[("body", 0, 1)]["length"] / rep[("body", 2, 3)]["length"]  # the scale is free, the ratio is not
    assert abs(ratio / (0.3 / np.linalg.norm(body[2] - body[3])) - 1) < 0.15
    assert oc.points3d(skeleton="body").shape[1] == 4 and oc.points3d(skeleton="hand").shape[1] == 8
    assert oc.purge_track(2) > 0 and oc.points3d(skeleton="body").shape[0] == 0
