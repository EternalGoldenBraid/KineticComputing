import numpy as np
from scipy.spatial.transform import Rotation

from kineticcomputing.interface.intrinsics import (Intrinsics, _project, calibrate_intrinsics, guess_intrinsics, load_intrinsics,
                                                   save_intrinsics)

KT = np.array([[800.0, 0, 322], [0, 805, 238], [0, 0, 1]])
DT = np.array([-0.15, 0.03])
BOARD = (9, 6, 0.025)


def views(rng, n=10, noise=0.3):
    P = np.array([[c * 0.025, r * 0.025, 0.0] for r in range(6) for c in range(9)])
    out = []
    for _ in range(n):
        rv = Rotation.from_euler("xyz", rng.uniform(-0.5, 0.5, 3)).as_rotvec()
        t = np.array([-0.1, -0.06, 0.0]) + np.array([*rng.uniform(-0.05, 0.05, 2), rng.uniform(0.4, 0.7)])
        out.append(_project(KT, DT, rv, t, P) + rng.normal(0, noise, (54, 2)))
    return out


def test_checkerboard_recovers_focal_and_distortion():
    res = calibrate_intrinsics(views(np.random.default_rng(0)), BOARD, (640, 480))
    assert abs(res.K[0, 0] - 800) < 12 and abs(res.K[1, 1] - 805) < 12 and abs(res.K[0, 2] - 322) < 6
    assert abs(res.dist[0] - DT[0]) < 0.05 and res.rms_px < 0.6 and res.f_sd_px < 10
    und = res.undistort_points(views(np.random.default_rng(1), 1, 0.0)[0])
    assert np.all(np.isfinite(und))


def test_save_load_by_identity_and_spec_table(tmp_path):
    res = calibrate_intrinsics(views(np.random.default_rng(0)), BOARD, (640, 480))
    ident = {"label": "Logitech C930e", "width": 640, "height": 480}
    save_intrinsics(ident, res, tmp_path)
    got = load_intrinsics(ident, tmp_path)
    assert np.allclose(got.K, res.K) and got.n_views == 10
    assert load_intrinsics({**ident, "width": 1280}, tmp_path) is None
    K, src = guess_intrinsics("Logitech C930e", 1280, 720)
    assert 640 / K[0, 0] > np.tan(np.radians(40)) and "spec" in src  # about 82 deg horizontal
    K2, src2 = guess_intrinsics("Unknown cam", 640, 480)
    assert np.isclose(K2[0, 0], 320 / np.tan(np.radians(30))) and "blanket" in src2
    assert isinstance(res, Intrinsics)


def test_board_corners_give_the_same_calibration_object_as_the_hand():
    from kineticcomputing.interface.camgeom import CameraPose, calibrate

    rng = np.random.default_rng(0)
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    c2 = CameraPose(Rotation.from_euler("y", 0.3).as_matrix(), np.array([-0.3, 0, 0.05]), K)
    P = np.array([[c * 0.025, r * 0.025, 0.0] for r in range(6) for c in range(9)])
    frames = []
    for _ in range(12):
        R = Rotation.from_euler("xyz", rng.uniform(-0.5, 0.5, 3)).as_matrix()
        X = P @ R.T + np.array([-0.1, -0.06, rng.uniform(0.6, 0.9)])
        frames.append((CameraPose(np.eye(3), np.zeros(3), K).project(X) + rng.normal(0, 0.3, (54, 2)), c2.project(X) + rng.normal(0, 0.3, (54, 2)),
                       np.ones(54, bool)))
    c = calibrate(K, K, frames, scale=((0, 1, 0.025),), boot=5)  # the board square fixes the metric scale
    assert c.defined and abs(np.linalg.norm(c.pose2.t) - 0.3) < 0.03 and np.degrees(np.arccos((np.trace(c.pose2.R.T @ c2.R) - 1) / 2)) < 2
