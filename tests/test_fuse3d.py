import numpy as np

from kineticcomputing.interface.camgeom import CameraPose, intrinsics
from kineticcomputing.interface.fuse3d import Camera3D, Fuser3D

K = intrinsics(640, 480, 60)
N = 21


def rot_y(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def rot_x(a):
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def rig(baseline, n=2):
    """Reference camera at the origin; other cameras toed in towards a point 0.8 ahead, spread along x (and y for the third)."""
    poses = [CameraPose(np.eye(3), np.zeros(3), K)]
    for k, (bx, by) in enumerate([(-baseline, 0.0), (0.0, baseline), (baseline, -baseline)][: n - 1]):
        R = rot_y(np.arctan2(-bx, 0.8)) @ rot_x(np.arctan2(by, 0.8) * 0)  # yaw towards the target; pitch ignored for the small y offsets
        poses.append(CameraPose(R, -R @ np.array([bx, by, 0.0]), K))
    return poses


def motion(rng, frames, dt=1 / 30):
    base = rng.normal(0, 0.06, (N, 3))
    ph = rng.uniform(0, 6, 3)
    return [base + np.array([0.1 * np.sin(1.3 * k * dt + ph[0]), 0.08 * np.sin(1.7 * k * dt + ph[1]), 0.8 + 0.08 * np.sin(1.1 * k * dt + ph[2])])
            for k in range(frames)]


def run(poses, truth, rng, sd=1.5, drop=None, fuse_poses=None, active=None, **kw):
    fp = fuse_poses or poses
    f = Fuser3D(N, {i: Camera3D(p, sd=sd) for i, p in enumerate(fp)}, **kw)
    if active is not None:
        f.set_active(active)
    errs, posts = [], []
    for k, X in enumerate(truth):
        obs = {}
        for i, p in enumerate(poses):
            ok = None if drop is None else drop(k, i)
            obs[i] = (p.project(X) + rng.normal(0, sd, (N, 2)), None, ok)
        post = f.update(k / 30, obs)
        posts.append(post)
        if k >= 10:
            e = np.linalg.norm(f.m[:, :3] - X, axis=1)
            errs.append(e)
    return float(np.sqrt(np.mean(np.square(errs)))), posts, f


def test_two_cameras_beat_one_and_three_beat_two():
    rng = np.random.default_rng(0)
    truth = motion(rng, 60)
    r1, _, _ = run(rig(0.3, 2), truth, np.random.default_rng(1), active={0}, sd_ok=10.0)
    r2, p2, _ = run(rig(0.3, 2), truth, np.random.default_rng(1))
    r3, _, _ = run(rig(0.3, 3), truth, np.random.default_rng(1))
    assert r2 < 0.5 * r1 and r3 < r2 and r2 < 0.03, (r1, r2, r3)
    assert p2[-1].ok.all() and np.allclose(p2[-1].share.sum(1), 1)


def test_depth_uncertainty_shrinks_with_baseline_and_small_baseline_is_honest():
    truth = motion(np.random.default_rng(0), 40)
    sds = {b: run(rig(b, 2), truth, np.random.default_rng(1), sd_ok=10.0)[1][-1].depth_sd.mean() for b in (0.02, 0.1, 0.4)}
    assert sds[0.02] > 3 * sds[0.1] > 3 * 3 * sds[0.4] / 3 and sds[0.02] > 5 * sds[0.4], sds
    # the small-baseline pair's real depth error is in line with what it reports (not overconfident)
    rms, posts, _ = run(rig(0.02, 2), truth, np.random.default_rng(1), sd_ok=10.0)
    assert rms < 3 * sds[0.02]


def test_dropouts_add_no_factor_and_posterior_stays_finite():
    truth = motion(np.random.default_rng(0), 70)
    drop = lambda k, i: (np.arange(N) % 2 == 0) if (i == 1 and 20 <= k < 40) else None  # cam 1 loses half the nodes
    _, posts, _ = run(rig(0.3, 2), truth, np.random.default_rng(1), drop=drop, sd_ok=10.0)
    mid = posts[30]
    assert np.all(mid.share[1::2, 1] == 0) and np.all(mid.share[0::2, 1] > 0) and mid.dominant()[1] == 0
    assert np.isfinite(mid.cov).all() and np.isnan(mid.reproj[1::2, 1]).all() and np.isfinite(mid.reproj[0::2, 1]).all()
    assert mid.depth_sd[1::2].mean() > 3 * mid.depth_sd[0::2].mean()  # the nodes with one camera are less certain, and say so
    assert np.nanmax(np.abs(mid.mean[0::2] - truth[30][0::2])) < 0.05  # two-camera nodes unaffected
    assert np.nanmax(np.linalg.norm(posts[-1].mean - truth[-1], axis=1)) < 0.05  # recovers once the camera returns


def test_miscalibration_degrades_gracefully_and_is_visible_in_reprojection():
    truth = motion(np.random.default_rng(0), 60)
    poses = rig(0.3, 2)
    good, pg, _ = run(poses, truth, np.random.default_rng(1))
    R = rot_x(np.radians(3)) @ poses[1].R  # 3 degree error on camera 1
    bad_pose = CameraPose(R, poses[1].t, K)
    bad, pb, _ = run(poses, truth, np.random.default_rng(1), fuse_poses=[poses[0], bad_pose])
    rg = np.nanmax(list(pg[-1].reproj_median().values()))
    rb = np.nanmax(list(pb[-1].reproj_median().values()))
    assert bad > good and bad < 0.15 and rb > 3 * rg and rb > 5, (good, bad, rg, rb)


def test_set_pose_after_recalibration_recovers():
    truth = motion(np.random.default_rng(0), 60)
    poses = rig(0.3, 2)
    bad = CameraPose(rot_x(np.radians(3)) @ poses[1].R, poses[1].t, K)
    rng = np.random.default_rng(1)
    f = Fuser3D(N, {0: Camera3D(poses[0], sd=1.5), 1: Camera3D(bad, sd=1.5)})
    for k, X in enumerate(truth):
        if k == 30:
            f.set_pose(1, poses[1])
        post = f.update(k / 30, {i: (p.project(X) + rng.normal(0, 1.5, (N, 2)), None, None) for i, p in enumerate(poses)})
        if k == 29:
            before = post.reproj_median()[1]
    assert post.reproj_median()[1] < 0.5 * before


def test_cov_trace_history_unproject_rays_and_bone_stats():
    from kineticcomputing.interface.fuse3d import bone_stats, unproject

    rng = np.random.default_rng(0)
    poses = rig(0.3, 2)
    truth = motion(rng, 40)
    _, _, f = run(poses, truth, rng)
    t, tr = f.cov_trace()
    assert tr.shape == (40, N) and np.all(np.diff(t) > 0) and tr[-1].mean() < tr[0].mean()
    o, d = f.unproject(1, poses[1].project(truth[0]))
    assert np.allclose(np.linalg.norm(d, axis=1), 1)
    s = np.einsum("ni,ni->n", truth[0] - o, d)
    assert np.all(s > 0) and np.allclose(o + s[:, None] * d, truth[0], atol=1e-6)
    stats = f.bone_stats([(0, 1), (1, 2)])
    assert stats[0]["n"] > 20 and stats[0]["cv"] < 0.5
    stretch = np.array([[[0, 0, 0], [1 + 0.1 * k, 0, 0]] for k in range(5)], float)
    assert bone_stats(stretch, [(0, 1)])[0]["cv"] > 0.05


def test_degenerate_input_never_raises_and_stays_finite():
    rng = np.random.default_rng(0)
    p = CameraPose(np.eye(3), np.zeros(3), K)
    f = Fuser3D(N, {0: Camera3D(p, sd=1.5), 1: Camera3D(p, sd=1.5), 2: Camera3D(p, sd=0.0, bias=0.0)})  # identical poses, zero noise
    X = rng.normal(0, 0.1, (N, 3)) + np.array([0, 0, 0.8])
    y = p.project(X)
    nanpix = y.copy()
    nanpix[::3] = np.nan
    infpix = y.copy()
    infpix[1::3] = np.inf
    cases = [{0: (y, None, None)},  # one camera
             {0: (y, np.zeros(N), None), 1: (y, np.zeros(N), None)},  # zero confidence
             {0: (nanpix, None, None), 1: (infpix, None, None), 2: (y, None, None)},
             {0: (y, None, np.zeros(N, bool)), 1: (y, None, np.zeros(N, bool))},  # all masked
             {0: (y, None, None), 1: (y, None, None), 2: (y, None, None)}, {}]
    for k, obs in enumerate(cases * 3):
        post = f.update(k / 30, obs)
        assert np.all(np.isfinite(post.cov)) and np.all(np.linalg.eigvalsh(post.cov) > 0)
    f.m[2] = np.nan  # a corrupted node recovers
    post = f.update(1.0, {0: (y, None, None), 1: (y, None, None)})
    assert np.all(np.isfinite(post.cov))


def test_miscalibrated_alternating_cameras_adapt_variance_instead_of_flipping():
    """Reproduces canvas multi-view jitter: two cameras with a calibration offset arriving on alternating ticks.
    Adaptive R should inflate eff_sd, widen posterior uncertainty honestly, and suppress belief-flipping jitter."""
    rng = np.random.default_rng(7)
    poses = rig(0.3, 2)
    bad_pose = CameraPose(rot_x(np.radians(4)) @ poses[1].R, poses[1].t, K)  # ~35 px disagreement
    X = rng.normal(0, 0.06, (N, 3)) + np.array([0.0, 0.0, 0.8])  # stationary pose

    def run_alt(adapt_r):
        f = Fuser3D(N, {0: Camera3D(poses[0], sd=2.0), 1: Camera3D(bad_pose, sd=2.0)}, adapt_r=adapt_r, sd_ok=2.0)
        means, sds = [], []
        r = np.random.default_rng(11)
        for k in range(120):
            cam = k % 2  # alternating single-camera ticks
            y = poses[cam].project(X) + r.normal(0, 1.5, (N, 2))
            post = f.update(k / 60.0, {cam: (y, None, None)})
            if k >= 40:
                means.append(post.mean.copy())
                sds.append(float(np.nanmean(post.sd())))
        diffs = np.diff(np.array(means), axis=0)
        jitter = float(np.sqrt(np.nanmean(np.sum(diffs**2, axis=-1))))
        return jitter, float(np.mean(sds)), f

    j_fixed, sd_fixed, f_fixed = run_alt(0.0)
    j_adapt, sd_adapt, f_adapt = run_alt(0.1)
    assert j_adapt < 0.5 * j_fixed, (j_fixed, j_adapt)
    assert sd_adapt > sd_fixed * 1.5, (sd_fixed, sd_adapt)
    assert f_adapt.eff_sd(0) > 5.0 and f_adapt.eff_sd(1) > 5.0
    assert f_fixed.eff_sd(0) == 2.0

