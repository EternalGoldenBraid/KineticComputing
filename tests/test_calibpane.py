import os

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame as pg

from kineticcomputing.interface import theme as T
from kineticcomputing.interface.calibpane import CalibPane, Obs, Pairer, triangulate_dlt
from kineticcomputing.interface.camgeom import CameraPose, intrinsics
from kineticcomputing.interface.calibview import FakeCalibrator
from kineticcomputing.interface.graph import HAND21

K = intrinsics(640, 480)
POSES = [CameraPose(np.eye(3), np.zeros(3), K), CameraPose(np.eye(3), np.array([-0.3, 0, 0]), K)]
X = np.random.default_rng(0).uniform([-0.1, -0.1, 0.5], [0.1, 0.1, 0.7], (21, 3))


class Dev:
    def __init__(self, i):
        self.index, self.tag, self.name = i, f"c{i}", ""


class Cal(FakeCalibrator):
    def state(self):
        return {f"c{i}": {"pose": p, "verdict": "agree", "rotation_sd_deg": 1.0, "n_matches": 50} for i, p in enumerate(POSES)}


def obs(p, noise=0.0):
    px = p.project(X) + noise
    return Obs(px / [640, 480], np.ones(21, bool), 0.9, 12.0)


def test_triangulation_recovers_points():
    px = np.stack([p.project(X) for p in POSES])
    got = triangulate_dlt(POSES, px, np.ones((2, 21), bool))
    assert np.abs(got - X).max() < 1e-6


def test_pane_fuses_draws_in_rect_and_leaves_outside_untouched():
    pane = CalibPane([Dev(0), Dev(1)], Cal(), cal_dir="/nonexistent")
    pane.sel.on[:] = ["c0", "c1"]
    for k in range(5):
        pane.feed(k * 0.033, {"c0": obs(POSES[0], 0.5), "c1": obs(POSES[1], 0.5)})
    assert np.abs(pane.fused - X).max() < 0.05
    assert pane.health.summary("c0")["reproj px"] < 2
    surf = pg.Surface((1000, 700))
    surf.fill((1, 2, 3))
    pg.font.init()
    pane.draw(pg, surf, (300, 100, 600, 500), pg.font.Font(None, 16))
    a = pg.surfarray.array3d(surf)
    assert (a[:300] == [1, 2, 3]).all() and (a[:, :100] == [1, 2, 3]).all() and (a[900:] == [1, 2, 3]).all()
    assert (a[300:900, 100:600] != [1, 2, 3]).any()
    assert len(HAND21.edges) == 20 and T.BG


def test_pairer_aligns_by_time_not_arrival():
    p = Pairer(["a", "b"], tol=0.04, max_wait=0.25)
    o = Obs(np.zeros((21, 2)), np.ones(21, bool))
    p.push("a", 1.00, o)
    assert p.pairs(1.01) == []  # b has not reached t=1.00: wait
    p.push("b", 0.99, o)
    p.push("b", 1.03, o)
    (t, got), = p.pairs(1.05)
    assert t == 1.0 and got["b"] is o and abs(p.skew[0] + 0.01) < 1e-9
    p.push("a", 2.0, o)  # b silent: dropped after max_wait
    assert p.pairs(2.1) == []
    (t, got), = p.pairs(2.4)
    assert got["b"] is None


def test_pairer_clock_map():
    p = Pairer(["a", "b"], to_ref=lambda tag, t: t - 5.0 if tag == "b" else t)
    o = Obs(np.zeros((21, 2)), np.ones(21, bool))
    p.push("a", 1.0, o)
    p.push("b", 6.01, o)
    (t, got), = p.pairs(1.1)
    assert got["b"] is o


def test_livefeed_pairs_by_stamp_and_feeds_pane():
    import time
    from types import SimpleNamespace as NS

    from kineticcomputing.interface.calibview import LiveFeed

    h = lambda: NS(lm=np.zeros((21, 3)), img=np.full((21, 2), 0.5), score=0.9, latency_ms=10.0)
    clock = [time.perf_counter()]

    class W:
        def __init__(self, t):
            self.v = (1, t, [h()])

        def latest(self):
            return self.v

    got = []
    pane = NS(feed=lambda t, o: got.append((t, o)))
    f = LiveFeed(Cal(), pane=pane)
    f.t0 = clock[0] - 10.0
    f.workers = {"c0": W(9.99), "c1": W(10.0)}
    f.pump(10.0)
    assert len(got) == 1 and got[0][0] == 9.99 and got[0][1]["c1"] is not None


def test_feed_is_off_by_default_and_draws_frame_with_skeleton_only_when_toggled():
    import os

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame as pg

    from kineticcomputing.interface import calibview

    pg.init()
    surf = pg.Surface((400, 300))
    pts, ok = np.random.default_rng(0).random((21, 2)), np.ones(21, bool)
    frame = np.full((48, 64, 3), 200, np.uint8)
    calibview.FEED_RECTS.clear()
    calibview.draw_feed(pg, surf, (10, 10, 128, 96), frame, pts, ok, mirror=True)
    assert len(calibview.FEED_RECTS) == 1 and surf.get_at((12, 12))[:3] != (0, 0, 0)
    calibview.FEED_RECTS.clear()
    calibview.draw_feed(pg, surf, (10, 10, 128, 96), None, pts, ok)
    assert calibview.FEED_RECTS == []
