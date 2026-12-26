import numpy as np

from kineticcomputing.interface.camgeom import CameraPose, calibrate, intrinsics, sampson, normalise

K = intrinsics(640, 480, 60)
R0 = np.array([[np.cos(0.35), 0, np.sin(0.35)], [0, 1, 0], [-np.sin(0.35), 0, np.cos(0.35)]])
T0 = np.array([-0.25, 0.02, 0.05])


def scene(rng, frames=12, n=21, noise=0.5, planar=False, rot_only=False):
    p1, p2 = CameraPose(np.eye(3), np.zeros(3), K), CameraPose(R0, np.zeros(3) if rot_only else T0, K)
    base = rng.normal(0, 0.05, (n, 3))
    out, truth = [], []
    for _ in range(frames):
        X = base + rng.normal(0, 0.03, (n, 3)) + np.array([*rng.normal(0, 0.1, 2), 0.8 + rng.normal(0, 0.1)])
        if planar:
            X[:, 2] = 0.8
        if rot_only:
            X = X + np.array([0, 0, 2.0])
        out.append((p1.project(X) + rng.normal(0, noise, (n, 2)), p2.project(X) + rng.normal(0, noise, (n, 2)), None))
        truth.append(X)
    return out, truth


def test_recovers_known_pose_and_scale():
    rng = np.random.default_rng(1)
    frames, truth = scene(rng)
    bone = float(np.linalg.norm(truth[0][0] - truth[0][1]))
    # known length from every frame's pair (0, 1): use the mean over frames as the "bone length"
    length = float(np.mean([np.linalg.norm(X[0] - X[1]) for X in truth]))
    cal = calibrate(K, K, frames, scale=((0, 1, length),))
    assert np.degrees(np.arccos(np.clip((np.trace(cal.pose2.R @ R0.T) - 1) / 2, -1, 1))) < 1.5
    u, v = cal.pose2.t / np.linalg.norm(cal.pose2.t), T0 / np.linalg.norm(T0)
    assert np.degrees(np.arccos(u @ v)) < 4
    assert 0.5 < np.linalg.norm(cal.pose2.t) / np.linalg.norm(T0) < 1.5 and bone > 0
    assert max(cal.reproj_px) < 1.5 and cal.verdict == "agree", cal.reasons
    assert cal.rotation_sd_deg < 2 and set(cal.per_node_px) <= set(range(21))


def test_wrong_geometry_is_flagged():
    rng = np.random.default_rng(2)
    frames, _ = scene(rng)
    bad = [(a, b + rng.normal(0, 30, b.shape), None) for a, b, _ in frames]
    assert calibrate(K, K, bad).verdict == "disagree"


def test_degenerate_cases_are_flagged():
    rng = np.random.default_rng(3)
    frames, _ = scene(rng, rot_only=True)
    cal = calibrate(K, K, frames)
    assert cal.verdict == "disagree" and any("parallax" in r for r in cal.reasons)
    frames, _ = scene(rng, planar=True)
    cal = calibrate(K, K, frames)
    assert cal.verdict == "disagree" and any("planar" in r for r in cal.reasons)


def test_sampson_zero_on_exact_matches():
    rng = np.random.default_rng(4)
    frames, _ = scene(rng, noise=0.0, frames=1)
    cal = calibrate(K, K, frames, boot=0)
    assert cal.epipolar_px < 1e-3
