import os

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame as pg

from kineticcomputing.interface import calibproof as cp
from kineticcomputing.interface.calibpane import CalibPane, Obs
from kineticcomputing.interface.camgeom import CameraPose, intrinsics
from kineticcomputing.interface.calibview import FakeCalibrator

K = intrinsics(640, 480)
POSES = [CameraPose(np.eye(3), np.zeros(3), K), CameraPose(np.eye(3), np.array([-0.3, 0, 0]), K)]
X = np.random.default_rng(0).uniform([-0.1, -0.1, 0.5], [0.1, 0.1, 0.7], (21, 3))


class Dev:
    def __init__(self, i):
        self.index, self.tag, self.name = i, f"c{i}", ""


class Cal(FakeCalibrator):
    def state(self):
        return {f"c{i}": {"pose": p, "verdict": "agree", "K_source": "spec", "rotation_sd_deg": 1.0, "n_matches": 50} for i, p in enumerate(POSES)}


def obs(p):
    return Obs(p.project(X) / [640, 480], np.ones(21, bool), 0.9, 12.0)


def test_unprojected_rays_pass_through_the_points_and_a_pixel_error_shows_as_a_miss():
    size = (640, 480)
    o, d = cp.unproject(POSES[1], POSES[1].project(X) / size, size)
    dist, _ = cp.ray_point_distance(o, d, X)
    assert dist.max() < 1e-9 and np.allclose(o, POSES[1].centre)
    c, sn = np.cos(0.3), np.sin(0.3)
    rot = CameraPose(np.array([[c, 0, sn], [0, 1, 0], [-sn, 0, c]]), np.array([0.2, 0.0, 0.1]), K)  # a turned camera: R^T, not R, takes rays to the world
    o, d = cp.unproject(rot, rot.project(X) / size, size)
    assert cp.ray_point_distance(o, d, X)[0].max() < 1e-9
    o, d = cp.unproject(POSES[1], (POSES[1].project(X) + [3, 0]) / size, size)
    dist, _ = cp.ray_point_distance(o, d, X)
    assert 0.5 * (3 * X[:, 2].mean() / K[0, 0]) < dist.mean() < 1.5 * (3 * X[:, 2].mean() / K[0, 0])  # ~ pixels * depth / f


def test_covariance_shrinks_with_baseline_and_depth_is_the_weak_axis():
    ok = np.ones((2, 21), bool)
    wide = cp.triangulation_cov(POSES, X, ok)
    narrow = cp.triangulation_cov([POSES[0], CameraPose(np.eye(3), np.array([-0.01, 0, 0]), K)], X, ok)
    assert np.nanmean(wide[:, 2, 2]) < np.nanmean(narrow[:, 2, 2])
    assert np.all(wide[:, 2, 2] > wide[:, 0, 0])
    one = cp.triangulation_cov(POSES[:1], X, ok[:1])
    assert np.isnan(one).all()  # a single camera leaves the depth unconstrained


def test_track_reports_first_and_now_and_bones_are_constant_for_a_rigid_hand():
    u = cp.UncertaintyTrack()
    for s in (1.0, 0.5, 0.2):
        u.add(np.tile(np.eye(3) * s**2, (21, 1, 1)))
    assert u.first_depth == 1.0 and abs(u.now() - 0.2) < 1e-12
    b = cp.BoneStats(known_hand_length=0.18)
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    for k in range(5):
        b.add(X @ np.linalg.matrix_power(R, k).T * (1 if k < 3 else 1) + k * 0.01)
    m, s, cv = b.stats()
    assert np.nanmax(cv) < 1e-9
    assert abs(np.linalg.norm(np.diff((X[list(b.chain)] * b.scale()), axis=0), axis=1).sum() - 0.18) < 1e-9


def test_baseline_report_length_direction_and_error():
    r = cp.baseline_report({"a": POSES[0], "b": POSES[1]}, "a", "b", 0.25, 0.0, unit_m=1.0)
    assert abs(r["length"] - 0.3) < 1e-9 and abs(r["angle"] - 180.0) < 1e-6 or abs(r["angle"]) < 1e-6
    assert abs(r["length_err"] - 0.05) < 1e-9
    r = cp.baseline_report({"a": POSES[0], "b": POSES[1]}, "a", "b", 0.3)
    assert abs(r["length_err"] - 1.0) < 1e-9  # unit scale: estimate per entered metre
    assert cp.err_colour(0.05) != cp.err_colour(0.5)


def test_pane_proof_adds_lines_numbers_and_draws():
    pane = CalibPane([Dev(0), Dev(1)], Cal())
    pane.sel.toggle(0); pane.sel.toggle(1)
    pane.sel.proof_on = True
    pane.sel.set_baseline("c1 0.3 180")
    for v in ("projection", "unprojection", "both"):
        pane.proof.view = v
        pane.feed(0.1, {"c0": obs(POSES[0]), "c1": obs(POSES[1])})
        assert (len(pane.rays) > 0)
    assert pane.proof.unproj_err and max(pane.proof.unproj_err.values()) < 1e-6
    assert np.isfinite(pane.proof.unc.now()) and len(pane.proof.bones.hist) == 3
    pg.init()
    surf = pg.Surface((800, 700))
    pane.draw(pg, surf, (0, 0, 800, 700), pg.font.Font(None, 20))
    assert pane.sel.set_baseline("zz").startswith("baseline:")


def test_small_pane_columns_do_not_paint_into_the_proof_panel():
    def render(columns):
        pane = CalibPane([Dev(0), Dev(1)], Cal())
        pane.sel.toggle(0); pane.sel.toggle(1)
        pane.sel.proof_on = True
        pane.sel.set_baseline("c1 0.3 180")
        pane.feed(0.1, {"c0": obs(POSES[0]), "c1": obs(POSES[1])})
        if not columns:
            pane._column = lambda *a, **k: None
        pg.init()
        surf = pg.Surface((420, 300))
        pane.draw(pg, surf, (0, 0, 420, 300), pg.font.Font(None, 20))
        avail = 300 - 300 * 7 // 20
        return pg.surfarray.array3d(surf), 300 - min(max(280, avail // 2), max(avail - 60, 0))  # y where the proof panel starts

    with_cols, y = render(True)
    without, _ = render(False)
    assert (with_cols[:, y:] == without[:, y:]).all()  # identical below the columns
    assert (without[:, y:] != without[0, 0]).any()  # and the proof is not blank


def test_setting_a_baseline_drops_history_taken_in_the_old_unit():
    pane = CalibPane([Dev(0), Dev(1)], Cal())
    pane.sel.toggle(0); pane.sel.toggle(1)
    for k in range(3):
        pane.feed(0.1 * k, {"c0": obs(POSES[0]), "c1": obs(POSES[1])})
    assert len(pane.proof.bones.hist) == 3 and len(pane.proof.unc.depth) == 3
    pane.sel.set_baseline("c1 0.3 180")
    assert len(pane.proof.bones.hist) == 0 and len(pane.proof.unc.depth) == 0 and np.isnan(pane.proof.unc.first_depth)


def test_reproj_plot_is_bounded_in_time_and_count_and_axis_is_one_two_five():
    from kineticcomputing.interface.calibproof import ReprojPlot, nice_ceiling

    p = ReprojPlot(window=10.0, maxlen=50)
    for k in range(400):
        p.add("a", k * 0.1, 3.0 + np.sin(k))
        p.add("b", k * 0.1, 0.2)
    assert all(len(d) <= 50 and d[-1][0] - d[0][0] <= 10.0 for d in p.data.values())
    assert [nice_ceiling(v) for v in (0.0, 1.2, 3.0, 7.0, 12.0)] == [1.0, 2.0, 5.0, 10.0, 20.0]
    assert p.ymax() == 5.0 and p.order == ["a", "b"]


def test_reproj_plot_draws_inside_its_rect_with_each_camera_in_its_colour():
    from kineticcomputing.interface.calibproof import ReprojPlot

    pg.init()
    p = ReprojPlot(window=10.0)
    for k in range(120):
        p.add("0:RGB", k * 0.1, 1.0 + 0.5 * np.sin(k / 5))
        p.add("2:IR", k * 0.1, 3.0 + 0.5 * np.cos(k / 5))
    surf = pg.Surface((400, 260))
    surf.fill((1, 2, 3))
    r = pg.Rect(50, 40, 300, 140)
    p.draw(pg, surf, r, pg.font.Font(None, 18), colours=((255, 0, 0), (0, 255, 0)))
    a = pg.surfarray.array3d(surf)
    outside = np.ones(a.shape[:2], bool)
    outside[r.x:r.right, r.y:r.bottom + 1] = False
    assert (a[outside] == (1, 2, 3)).all()  # nothing outside the rect
    red = ((a == (255, 0, 0)).all(2)).sum()
    green = ((a == (0, 255, 0)).all(2)).sum()
    assert red > 200 and green > 200  # both lines drawn
    ys_red = np.where((a == (255, 0, 0)).all(2))[1]
    ys_green = np.where((a == (0, 255, 0)).all(2))[1]
    assert ys_red.mean() > ys_green.mean()  # 0:RGB (smaller error) sits lower than 2:IR


def test_pane_feeds_reprojection_error_per_camera():
    pane = CalibPane([Dev(0), Dev(1)], Cal())
    pane.sel.toggle(0); pane.sel.toggle(1)
    for k in range(5):
        pane.feed(0.1 * k, {"c0": obs(POSES[0]), "c1": obs(POSES[1])})
    assert pane.proof.reproj.order == ["c0", "c1"] and len(pane.proof.reproj.data["c0"]) == 5


def test_pane_proof_panel_is_tall_enough_for_the_reprojection_plot_in_a_700px_window():
    pane = CalibPane([Dev(0), Dev(1)], Cal())
    pane.sel.toggle(0); pane.sel.toggle(1)
    pane.sel.proof_on = True
    for k in range(30):
        pane.feed(0.1 * k, {"c0": obs(POSES[0]), "c1": obs(POSES[1])})
    seen = []
    orig = pane.proof.reproj.draw
    pane.proof.reproj.draw = lambda pg_, s_, r, *a, **k: (seen.append(r), orig(pg_, s_, r, *a, **k))[1]
    pg.init()
    pane.draw(pg, pg.Surface((800, 700)), (0, 0, 800, 700), pg.font.Font(None, 20))
    assert seen and seen[0].h >= 70
