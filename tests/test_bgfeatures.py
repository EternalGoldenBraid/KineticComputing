import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from kineticcomputing.interface.bgfeatures import BackgroundMatcher, to_gray
from kineticcomputing.interface.calibrate_online import OnlineCalibrator
from kineticcomputing.interface.camgeom import CameraPose, intrinsics

W, H = 640, 480
K = intrinsics(W, H, 60)
PLANES = [  # (point on plane, normal, u axis, v axis): back wall, left, right, floor, ceiling of a 4 x 3 x 3.5 m room
    ((0, 0, 3.5), (0, 0, -1), (1, 0, 0), (0, 1, 0)), ((-2, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0)), ((2, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((0, 1.3, 0), (0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, -1.5, 0), (0, 1, 0), (1, 0, 0), (0, 0, 1))]
WALL, PANEL = (2.4, 100.0), (0.5, 250.0)  # (half extent m, texture px per m); the panels give the scene depth structure
PANELS = [((-0.6, -0.2, 1.3), (0, 0, -1), (1, 0, 0), (0, 1, 0)), ((0.5, 0.3, 1.9), (0, 0, -1), (1, 0, 0), (0, 1, 0)),
          ((-0.1, 0.5, 2.5), (0, 0, -1), (1, 0, 0), (0, 1, 0)), ((0.9, -0.4, 2.9), (0, 0, -1), (1, 0, 0), (0, 1, 0)),
          ((-1.1, 0.4, 2.2), (0, 0, -1), (1, 0, 0), (0, 1, 0))]
PLANES = [(pl, WALL) for pl in PLANES] + [(pl, PANEL) for pl in PANELS]


def texture(seed):
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.random((512, 512)).astype(np.float32), (0, 0), 2.0)
    for _ in range(120):
        x, y = rng.integers(0, 480, 2)
        w, h = rng.integers(8, 40, 2)
        t[y:y + h, x:x + w] += rng.uniform(-0.3, 0.3)
    t = (t - t.min()) / np.ptp(t)
    return (t * 255).astype(np.uint8)


TEX = [texture(k) for k in range(len(PLANES))]


def render(pose: CameraPose, colour=True):
    """Pinhole render of the textured room by ray-plane intersection (a camera pose maps reference-frame points: x_cam = R X + t)."""
    v, u = np.mgrid[0:H, 0:W]
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    d = d_cam @ pose.R  # world directions
    o = pose.centre
    best, img = np.full((H, W), np.inf), np.zeros((H, W), np.uint8)
    for ((p0, n, ua, va), (ext, sc)), tex in zip(PLANES, TEX):
        p0, n, ua, va = map(np.asarray, (p0, n, ua, va))
        den = d @ n
        with np.errstate(all="ignore"):
            s = ((p0 - o) @ n) / den
        X = o + s[..., None] * d
        ok = (s > 0.05) & (s < best) & (np.abs((X - p0) @ ua) < ext) & (np.abs((X - p0) @ va) < ext)
        mx = (((X - p0) @ ua) * sc + 256).astype(np.float32)
        my = (((X - p0) @ va) * sc + 256).astype(np.float32)
        samp = cv2.remap(tex, np.nan_to_num(mx), np.nan_to_num(my), cv2.INTER_LINEAR)
        img = np.where(ok, samp, img)
        best = np.where(ok, s, best)
    rgb = np.stack([img, np.clip(img.astype(int) * 0.9 + 10, 0, 255).astype(np.uint8), np.clip(img.astype(int) * 0.8 + 25, 0, 255).astype(np.uint8)], -1)
    return rgb if colour else np.repeat(img[..., None], 3, 2)


def pose(yaw, centre):
    R = Rotation.from_euler("y", yaw).as_matrix()
    return CameraPose(R, -R @ np.asarray(centre, float), K)


REF = CameraPose(np.eye(3), np.zeros(3), K)
P1 = pose(0.12, (0.4, 0.03, 0.0))  # camera 1 centre 0.4 m to the right, turned


def rot_err(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.R @ b.R.T) - 1) / 2, -1, 1))))


def dir_err(a, b):
    u, v = a.centre / np.linalg.norm(a.centre), b.centre / np.linalg.norm(b.centre)
    return float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))))


def test_background_alone_recovers_extrinsics_with_zero_hand_frames():
    m = BackgroundMatcher()
    fa, fb = m.extract(render(REF)), m.extract(render(P1))
    r = m.match(fa, fb, K, K)
    assert r.ok and r.n_inliers > 100 and r.inlier_ratio > 0.5, (r.n_inliers, r.inlier_ratio, r.reasons)
    oc = OnlineCalibrator([K, K])
    assert oc.add_background_matches(0, 1, r.uv_a, r.uv_b)
    st = oc.state()[1]
    assert st["calibrated"] and not st["placeholder"] and len(oc.frames) == 0
    assert rot_err(st["pose"], P1) < 1.5 and dir_err(st["pose"], P1) < 3.0, (rot_err(st["pose"], P1), dir_err(st["pose"], P1))
    assert st["reproj_px"] < 1.5


def test_hand_mask_excludes_features_and_blank_wall_gives_zero_inliers():
    m = BackgroundMatcher()
    img = render(REF)
    f_all, f_masked = m.extract(img), m.extract(img, [(200, 100, 440, 380)])
    inside = lambda f: np.sum((f.uv[:, 0] > 200) & (f.uv[:, 0] < 440) & (f.uv[:, 1] > 100) & (f.uv[:, 1] < 380))
    assert inside(f_all) > 20 and inside(f_masked) == 0
    blank = np.full((H, W, 3), (120, 110, 100), np.uint8)
    fb = m.extract(blank)
    r = m.match(fb, m.extract(blank), K, K)
    assert r.n_inliers == 0 and not r.ok and r.reasons
    oc = OnlineCalibrator([K, K])
    assert not oc.add_background_matches(0, 1, r.uv_a, r.uv_b) and not oc.state()[1]["calibrated"]
    assert m.extract(render(REF, colour=False)) is None and to_gray(np.zeros((H, W), np.uint8)) is None  # grey/IR cameras are skipped
    assert not m.match(None, f_all, K, K).ok


def test_orb_option_and_background_refines_alongside_hand_frames():
    m = BackgroundMatcher(kind="orb")
    r = m.match(m.extract(render(REF)), m.extract(render(P1)), K, K)
    assert r.ok and r.n_inliers > 40, (r.n_inliers, r.reasons)
    rng = np.random.default_rng(0)
    sift = BackgroundMatcher()
    bg = sift.match(sift.extract(render(REF)), sift.extract(render(P1)), K, K)
    oc = OnlineCalibrator([K, K])
    for k in range(40):  # a hand cloud 0.8 m ahead, seen by both cameras
        X = rng.normal(0, 0.05, (21, 3)) + np.array([*rng.normal(0, 0.1, 2), 0.8 + rng.normal(0, 0.1)])
        oc.update(float(k), {0: (REF.project(X) + rng.normal(0, 0.5, (21, 2)), None), 1: (P1.project(X) + rng.normal(0, 0.5, (21, 2)), None)})
        if k == 15:
            oc.add_background_matches(0, 1, bg.uv_a, bg.uv_b)
    st = oc.state()[1]
    assert st["calibrated"] and len(oc.frames) > 10 and len(oc.bg_frames) > 5
    assert rot_err(st["pose"], P1) < 1.5 and dir_err(st["pose"], P1) < 3.0 and st["reproj_px"] < 1.5
    assert not oc.bone_report()["bones"] and oc.points3d().shape[0] == len(oc.frames)  # background never forms hand frames or bones
