import numpy as np
import pytest

from kineticcomputing.interface.controlmode import Flux
from kineticcomputing.interface.planeview import PlaneCamera
from kineticcomputing.interface.viewmap import CameraMap, ReachCal

CORNERS = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]], float)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("aspect", [4 / 3, 16 / 9])
def test_image_corners_land_on_canvas_corners(mirror, aspect):
    cm = CameraMap(aspect=aspect, mirror=mirror)
    cam = PlaneCamera((round(480 * aspect), 480), canvas=True)  # a canvas of the image's aspect
    img = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]], float)
    px = np.array([cam.project([*q, 0.0])[0] for q in cm.plane(img)])
    w, h = cam.w, cam.h
    right, left = (0, w) if mirror else (w, 0)  # the mirrored view shows the image flipped
    assert np.allclose(px, [[left, 0], [right, 0], [left, h], [right, h], [w / 2, h / 2]])
    assert np.allclose(cm.image(cm.plane(img)), img)


@pytest.mark.parametrize("aspect", [4 / 3, 16 / 9])
def test_skeleton_pointer_and_backdrop_coincide(aspect):
    cam = PlaneCamera((round(480 * aspect), 480), canvas=True)
    cm = CameraMap(aspect=aspect, mirror=True)
    assert cm.screen_rect(cam) == (0, 0, cam.w, cam.h)  # the backdrop fills the canvas exactly
    xy = np.array([0.2, 0.7])
    node_px = cam.project([*cm.plane(xy), 0.0])[0]
    x, y, w, h = cm.screen_rect(cam)
    assert np.allclose([x + (1 - xy[0]) * w, y + xy[1] * h], node_px, atol=1.0)  # mirrored backdrop pixel of the same image point


def test_reach_calibration_maps_extremes_to_the_box():
    cm, cal = CameraMap(mirror=False), ReachCal()
    cal.start()
    ends = [(0.3, 0.5), (0.7, 0.5), (0.5, 0.3), (0.5, 0.8)]
    assert [cal.record(e, cm) for e in ends] == [False, False, False, True]
    assert not cal.active
    lo, hi = cm.plane((0.3, 0.8)), cm.plane((0.7, 0.3))
    assert np.allclose((lo + hi) / 2, 0, atol=1e-9)
    assert max(abs(hi - lo)) / 2 == pytest.approx(1.0)  # the hand box fills the canvas along its binding axis


def test_absolute_positions_leave_the_drive_velocity_unchanged():
    from kineticcomputing.interface.pose_control import PoseToForce

    def run(pos):
        fx, m = Flux(), PoseToForce()
        X = np.zeros((1, 33, 3))
        for i in range(4):
            X[0, :, 0] = 0.1 * i
            fx.observe(X, np.ones((1, 33)), 0.03 * i, False, pos=pos)
        return fx

    base, moved = run(None), run(np.full((1, 33, 2), 0.5))
    assert np.allclose(moved.nodes[..., :2], 0.5)
    assert np.allclose(moved.nodes[..., 2], base.nodes[..., 2])


def test_clean_view_is_only_the_canvas(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame

    from kineticcomputing.interface.app import main
    from kineticcomputing.interface.theme import BG

    def shot(name, *extra):
        main(["--headless", "--preset", "avatar", "--mapping", "absolute", "--overlay", "--seconds", "1", "--shots", "0.5", "--out", str(tmp_path / name), *extra])
        return pygame.image.load(str(next((tmp_path / name).glob("kinetic_*.png"))))

    clean, normal = shot("c", "--clean"), shot("n")
    w, h = clean.get_size()
    edge = [clean.get_at(p)[:3] for p in ((w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2))]
    assert all(c != tuple(BG) for c in edge)  # the canvas reaches every window edge: 4:3 canvas in a 4:3 window
    assert normal.get_at((w // 2, 0))[:3] == tuple(BG)  # the normal layout has the HUD strip there, not the canvas
    assert clean.get_at((w - 1, h // 2))[:3] != normal.get_at((w - 1, h // 2))[:3]  # no dev panel in the clean view


def _fist_lm(closed: bool):
    lm = np.zeros((21, 3))
    for k, (mcp, tip) in enumerate(zip((5, 9, 13, 17), (8, 12, 16, 20))):
        lm[mcp] = (0.2 * (k - 1.5), 1.0, 0)
        lm[tip] = (0.2 * (k - 1.5), 0.6 if closed else 2.2, 0)
    return lm


def test_fists_from_synthetic_hands_clutch_and_brake():
    from kineticcomputing.interface.fist import ClutchBrake
    from kineticcomputing.interface.hand import HandFrame
    from kineticcomputing.interface.hand_input import HandInput

    inp, cb = HandInput(), ClutchBrake()
    # the detector sees the unflipped image, so raw "Right" is the person's left hand
    left_fist, right_open = HandFrame(0, _fist_lm(True), np.ones(21), raw_handedness="Right", score=0.9), HandFrame(0, _fist_lm(False), np.ones(21), raw_handedness="Left", score=0.8)
    for k in range(6):
        t = 0.04 * k
        inp.push_hands([left_fist, right_open], t)
    assert inp.fist_state.left and not inp.fist_state.right
    assert inp.map.update  # the pointer is the open hand: the fist does not steer
    assert inp.curls[0] > 0.9 and inp.curls[1] < 0.1
    for _ in range(10):
        pg_, bg_ = cb.step(0.02, inp.fist_state)
    assert pg_ == 0.0 and bg_ == 0.0


def test_no_fist_force_is_exactly_untouched_and_brake_slows():
    from kineticcomputing.interface.fist import ClutchBrake, FistState

    cb, f, v, g = ClutchBrake(), np.array([0.1, 0.2, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.3, -0.1, 0.0])
    assert cb.step(0.02, FistState()) == (1.0, 0.0)
    assert np.array_equal(cb.force(f, v, g, 1.0, 0.0), f + g)
    for _ in range(10):
        _, bg_ = cb.step(0.02, FistState(right=True))
    assert cb.force(np.zeros(3), v, np.zeros(3), 1.0, bg_)[0] == pytest.approx(-cb.gamma_brake)


def test_held_clutch_and_brake_are_logged_and_the_no_fist_run_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.chdir(tmp_path)
    from kineticcomputing.interface import trials as TR
    from kineticcomputing.interface.app import main

    def run(name, *extra):
        main(["--headless", "--preset", "avatar", "--trials", "1", "--seconds", "5", "--coarsen", "2", "--shots", "--out", str(tmp_path / name), "--trial-name", name, *extra])
        (f,) = (tmp_path / "data/trials").glob(f"*-{name}.jsonl")
        return list(TR.frames(f))

    base, held = run("a"), run("b", "--hold", "clutch:2.0-3.0,brake:3.5-4.5")
    assert all(r["meta"]["clutch"] == 0 and r["meta"]["brake"] == 0 for r in base)
    t = np.array([r["t"] for r in held])
    cl, br = np.array([r["meta"]["clutch"] for r in held]), np.array([r["meta"]["brake"] for r in held])
    assert cl[(t > 2.3) & (t < 2.9)].min() == 1.0 and cl[t < 1.9].max() == 0 and cl[t > 3.3].max() == 0
    assert br[(t > 3.7) & (t < 4.4)].min() == 1.0 and br[t < 3.4].max() == 0
    assert [r["X"] for r in base[:20]] == [r["X"] for r in held[:20]]  # before any fist the run is identical


def test_paper_quad_pan_scale_rotate():
    from kineticcomputing.interface import paperview as pv

    base = pv.quad((0, 0, 0, 0))
    assert np.allclose(pv.quad((0.2, -0.1, 0, 0)), base + (0.2, -0.1))
    assert np.allclose(pv.quad((0, 0, np.log(2), 0)), 2 * base)
    r = pv.quad((0, 0, 0, np.pi / 2))
    assert np.allclose(np.linalg.norm(r, axis=1), np.linalg.norm(base, axis=1))
    assert not np.allclose(r, base)
