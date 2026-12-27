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



def _hand_stream(cv, pts0, move, n=30, dt=1 / 30, t0=0.0, **kw):
    """Feed n frames of two points moved by `move(k)` (n, 2) offsets; returns q."""
    for k in range(n):
        q = cv.update(t0 + k * dt, np.asarray(pts0) + move(k), **kw)
    return q


def test_canvas_world_screen_roundtrip_and_levels():
    from kineticcomputing.interface import canvasview as cvw

    q = np.array([0.3, -0.2, 0.5, 0.7])
    p = np.array([[0.4, 0.1], [-1.0, 0.8]])
    assert np.allclose(cvw.to_world(q, cvw.to_screen(q, p)), p)
    assert cvw.level_name([0, 0, np.log(0.3), 0]) == "words" and cvw.level_name([0, 0, np.log(2), 0]) == "letters"


def test_canvas_hand_pans_rotates_zooms_and_glides(tmp_path):
    from kineticcomputing.interface import canvasview as cvw

    pts = np.array([[-0.2, 0.0], [0.2, 0.0]])
    cv = cvw.CanvasMode(store_path=tmp_path / "g.json", deadband=0.0)
    q = _hand_stream(cv, pts, lambda k: np.array([0.01 * k, 0.0]))
    assert q[0] > 0.1 and abs(q[1]) < 1e-9 and abs(q[3]) < 1e-9  # a pan to the right, no rotation or zoom
    v = cv.state.v.copy()
    q2 = _hand_stream(cv, pts, lambda k: np.array([0.3, 0.0]), n=5, t0=1.0)  # the hand stops: the canvas keeps gliding, slowing down
    assert q2[0] > q[0] and np.linalg.norm(cv.state.v) < np.linalg.norm(v)
    cv = cvw.CanvasMode(store_path=tmp_path / "g.json", deadband=0.0)
    ang = lambda k: 0.01 * k
    spin = lambda k: (pts @ np.array([[np.cos(ang(k)), np.sin(ang(k))], [-np.sin(ang(k)), np.cos(ang(k))]])) - pts
    assert _hand_stream(cv, pts, spin)[3] > 0.05  # points turning by +theta turn the canvas the same way
    cv = cvw.CanvasMode(store_path=tmp_path / "g.json", deadband=0.0)
    assert _hand_stream(cv, pts, lambda k: pts * 0.01 * k)[2] > 0.05  # points spreading apart zoom in


def test_canvas_deadband_clutch_and_lost_hand(tmp_path):
    from kineticcomputing.interface import canvasview as cvw

    pts = np.array([[0.0, 0.0]])
    jit = lambda k: np.array([0.0004 * (-1) ** k, 0.0])
    cv = cvw.CanvasMode(store_path=tmp_path / "g.json", deadband=0.05)
    assert np.abs(_hand_stream(cv, pts, jit, n=60)).max() < 1e-3  # jitter does not creep the canvas
    cv = cvw.CanvasMode(store_path=tmp_path / "g.json", deadband=0.0)
    assert np.abs(_hand_stream(cv, pts, lambda k: np.array([0.01 * k, 0]), pointer_gain=0.0)).max() == 0.0  # clutched: ignored
    cv = cvw.CanvasMode(store_path=tmp_path / "g.json", deadband=0.0)
    _hand_stream(cv, pts, lambda k: np.array([0.01 * k, 0]))
    x0 = cv.state.q[0]
    cv.update(2.0, None)  # the hand is lost: no input, still gliding
    cv.update(2.1, None)
    assert cv.state.q[0] > x0
    assert cv.ghost()[0] > cv.state.q[0]  # the ghost is ahead along the glide


def test_canvas_gestures_record_play_list_match(tmp_path):
    from kineticcomputing.interface import canvasview as cvw

    path = tmp_path / "g.json"
    cv = cvw.CanvasMode(store_path=path, deadband=0.0)
    pts = np.array([[0.0, 0.0]])
    assert "recording" in cv.command(["rec", "swipe"], 0.0)
    _hand_stream(cv, pts, lambda k: np.array([0.01 * k, 0]))
    assert "saved" in cv.command(["stop"], 1.0) and path.exists()
    assert "swipe" in cv.command(["list"], 1.0)
    assert "swipe" in cvw.CanvasMode(store_path=path).command(["list"], 0.0)  # persisted
    cv2 = cvw.CanvasMode(store_path=path, deadband=0.0)
    cv2.command(["play", "swipe"], 0.0)
    cv2.update(0.0, None)
    q = cv2.update(0.5, None)
    assert q[0] > 0.0 and cv2.play is not None  # replays the recorded q(t)
    cv3 = cvw.CanvasMode(store_path=path, deadband=0.0)
    cv3.command(["match", "on"], 0.0)
    _hand_stream(cv3, pts, lambda k: np.array([0.01 * k, 0]), n=40)
    _hand_stream(cv3, pts, lambda k: np.array([0.0, 0.0]), n=150, t0=2.0)  # settle: the gesture ends and is matched
    assert cv3.matched and cv3.matched[0][0] == "swipe"


def test_canvas_headless_run_draws_and_moves(tmp_path):
    from kineticcomputing.interface.app import main

    main(["--headless", "--preset", "avatar", "--canvas", "--avatar-script", "right:0.3-1.0", "--hold", "zoom+:0.2-0.6", "--seconds", "1.2", "--shots", "1.0", "--out", str(tmp_path)])
    assert (tmp_path / "kinetic_01.0s.png").exists()


class _FakeWorker:
    """A camera worker with a scripted stream: .push(img (21,2) or None) makes one new detection (or a miss)."""

    def __init__(self, cam):
        self.cam, self.fps, self._last, self.closed = cam, 30.0, (0, 0.0, []), False

    def push(self, t, img):
        from kineticcomputing.interface.hand import HandFrame

        hf = [] if img is None else [HandFrame(t, np.zeros((21, 3)), np.ones(21), 0.0, img, "Right", False, 0, 0.9, "Left")]
        self._last = (self._last[0] + 1, t, hf)

    def latest(self):
        return self._last

    def close(self):
        self.closed = True


def _hand_img(c):
    k = np.arange(1, 21)
    t = np.vstack([[0.0, 0.0], np.column_stack([((k - 1) // 4 - 2) * 0.012, -((k - 1) % 4 + 1) * 0.03])])
    return np.asarray(c) + t


def test_two_cameras_joint_estimate_trust_dropout_and_stale(tmp_path):
    from kineticcomputing.interface.sources import Cam, MultiCamHandInput

    rgb, ir = _FakeWorker(Cam(0, "rgb", False)), _FakeWorker(Cam(2, "ir", True))
    inp = MultiCamHandInput([ir, rgb], w=0.5, start=False)  # the order is fixed: RGB first, IR second
    assert [w.cam.grey for w in inp.workers] == [False, True]
    pos = lambda: inp.post.mean[0]
    for k in range(10):  # IR sees the hand 0.05 to the right of RGB
        t = k / 30
        rgb.push(t, _hand_img([0.5, 0.5]))
        ir.push(t, _hand_img([0.55, 0.5]))
        inp.step()
    assert inp.ok_now == [True, True] and 0.5 < pos()[0] < 0.55
    mid = pos()[0]
    inp.w = 0.95  # trust the IR camera
    for k in range(10, 40):
        t = k / 30
        rgb.push(t, _hand_img([0.5, 0.5]))
        ir.push(t, _hand_img([0.55, 0.5]))
        inp.step()
    assert pos()[0] > mid and "trust 0.95" in inp.cams_text and "share" in inp.cams_text
    n = inp.map.n_seen
    inp.step()  # nothing new from either camera (stale frames): no update, nothing is pushed
    assert inp.map.n_seen == n
    ir.push(41 / 30, None)  # the IR camera misses this frame, RGB still sees the hand: the fit uses RGB alone
    rgb.push(41 / 30, _hand_img([0.5, 0.5]))
    inp.step()
    assert inp.ok_now == [True, False] and inp.post.ok.all() and "(no hand)" in inp.cams_text
    assert inp.post.share[:, 1].sum() == 0.0


def test_switch_input_closes_first_and_survives_a_failed_build():
    from kineticcomputing.interface.sources import Cam, SwitchInput, subsets

    devs = [Cam(0, "a", False), Cam(1, "b", True), Cam(2, "c", False)]
    assert [tuple(c.index for c in s) for s in subsets(devs)] == [(0,), (1,), (2,), (0, 1), (0, 2), (2, 1)]
    log = []

    class Fake:
        def __init__(self, tag):
            self.tag, self.map = tag, object()

        def close(self):
            log.append(("close", self.tag))

    def build(source, cams, w):
        if source == "face":
            raise SystemExit("no model")
        log.append(("open", source, tuple(c.index for c in cams)))
        return Fake(source), source

    sw = SwitchInput(build, devs, "hand", [devs[0]])
    assert hasattr(sw, "map") and sw.switch("pose", [devs[1]]) == "" and sw.source == "pose"
    assert log[-2:] == [("close", "hand"), ("open", "pose", (1,))]  # the camera is released before the new input opens
    assert "cannot switch" in sw.switch("face") and sw.source == "pose" and sw.inner.tag == "pose"


def test_headless_source_switch_by_commands(tmp_path):
    from kineticcomputing.interface.app import main

    main(["--headless", "--hand-live", "--cmd-at", "0.3=source pose;0.6=source face;0.9=source hand;1.0=cameras 1", "--seconds", "1.3", "--shots", "1.2", "--out", str(tmp_path)])
    assert (tmp_path / "kinetic_01.2s.png").exists()


def test_gesture_panel_buttons_and_rows_share_the_command_path(tmp_path):
    import pygame as pg

    from kineticcomputing.interface import gesturepanel as gp
    from kineticcomputing.interface.canvasview import CanvasMode

    m = CanvasMode(0, store_path=tmp_path / "g.json")
    rect = pg.Rect(0, 100, 640, 480)
    assert "record one first" in gp.press(m, "play", 0.0)
    for k in range(10):
        m.update(k * 0.05, None, keys=("rot+",) if k == 0 else ())
    assert "recording gesture g1" in gp.press(m, "rec", 0.5)
    for k in range(10, 30):
        m.update(k * 0.05, None, keys=("zoom+",))
    assert "saved g1" in gp.press(m, "rec", 1.5) and m.store.names == ["g1"]
    assert m.next_name() == "g2" and m.selected_name == "g1"
    where = gp.layout(rect, 1)["buttons"]["play"].center
    assert gp.hit(rect, m, where) == ("button", "play")
    assert gp.hit(rect, m, gp.layout(rect, 1)["rows"][0].center) == ("row", 0)
    assert gp.hit(rect, m, (630, 570)) is None
    assert gp.press(m, "play", 2.0) == "playing g1" and m.play is not None
    assert gp.press(m, "match", 2.0) == "match on" and m.match_on


def test_handprints_stamp_in_world_coordinates_fade_and_cap():
    import numpy as np

    from kineticcomputing.interface.canvasview import Handprints, to_screen

    p = Handprints(interval=0.3, fade=2.0, cap=3)
    xy = np.random.default_rng(0).uniform(-0.3, 0.3, (21, 2))
    q = np.array([0.5, -0.2, 0.3, 0.4])
    p.add(0.0, q, [(0, xy), (1, None)])
    p.add(0.1, q, [(0, xy)])  # inside the interval
    assert len(p.items) == 1
    assert np.allclose(to_screen(q, p.items[0][1]), xy)  # stored in the world: the view transform maps it back to where it was stamped
    for k in range(1, 6):
        p.add(0.3 * k, q, [(0, xy)])
    assert len(p.items) == 3
    p.on = False
    p.add(9.0, q, [(0, xy)])
    assert len(p.items) == 3


def test_hand_diag_window_speed_and_force_split_by_slot():
    from kineticcomputing.interface.gust import gust_force
    from kineticcomputing.interface.handdiag import HandDiag

    class St:
        def __init__(self, t, x, ok):
            self.t, self.X, self.m = t, np.broadcast_to(np.array([[x, 0.0, 0.0]]), (2, 21, 3)).copy(), np.array([np.ones(21), ok * np.ones(21)])

    d = HandDiag(window=1.0)
    for k in range(40):
        d.observe(St(k / 20, 0.1 * k / 20, 1.0 if k % 2 else 0.0))  # slot 0 always seen, slot 1 every other frame
    assert d.ok_rate(0) == 1.0 and abs(d.ok_rate(1) - 0.5) < 0.1
    assert abs(d.speed[0] - 0.1) < 1e-6

    class Tr:
        ids = np.array([0, 1])
        clusters = [np.array([0, 1]), np.array([21, 22])]  # cluster 0 in slot 0, cluster 1 in slot 1

    p, u, r = np.array([[0.0, 0.0], [0.3, 0.0]]), np.array([[1.0, 0.0], [0.0, 2.0]]), np.array([0.1, 0.0])
    d.set_forces(r, Tr(), p, u, 0.4, 21)
    assert np.allclose(d.force[0], gust_force(r, p[0], u[0], 0.4)[:2]) and np.allclose(d.force[1], gust_force(r, p[1], u[1], 0.4)[:2])
    s = d.snapshot()
    assert np.allclose(s["force_sum"], np.round(d.force[0] + d.force[1], 3))


def _calibration_file(path, labels=("rgb", "ir"), baseline=0.1):
    import json

    from kineticcomputing.interface.camgeom import intrinsics

    K = intrinsics(640, 480, 60.0).tolist()
    cams = {str(i): {"identity": {"label": lab, "width": 640, "height": 480, "index": i}, "K": K, "K_source": "fov", "pose": {"R": np.eye(3).tolist(), "t": [-baseline * i, 0, 0]},
                     "verdict": "agree", "reasons": [], "uncertainty": {"rotation_sd_deg": 0.5, "direction_sd_deg": 0.5}, "n_frames": 100, "reproj_px": 1.0} for i, lab in enumerate(labels)}
    path.write_text(json.dumps({"version": 1, "saved": "2026-12-26", "ref": 0, "scale": {"known": False, "anchor_cam": 1, "anchor_norm": baseline}, "cameras": cams}))
    return K


def test_calibrated_cameras_switch_to_the_3d_fuser_and_report_reprojection(tmp_path):
    from kineticcomputing.interface.sources import Cam, MultiCamHandInput

    K = np.array(_calibration_file(tmp_path / "c.json"))
    rgb, ir = _FakeWorker(Cam(0, "rgb", False)), _FakeWorker(Cam(2, "ir", True))
    inp = MultiCamHandInput([rgb, ir], start=False)
    assert inp.fusion_mode == "2D (uncalibrated)" and "fusion: 2D (uncalibrated)" in inp.cams_text
    assert "cannot" in inp.use_calibration(tmp_path / "missing.json") and inp.fusion_mode.startswith("2D")
    assert inp.use_calibration(tmp_path / "c.json").startswith("calibration c.json") and "fusion: 3D (calibrated)" in inp.cams_text
    hand = np.array([0.05, 0.02, 1.0]) + np.vstack([[0.0, 0.0, 0.0], np.column_stack([np.linspace(-0.05, 0.05, 20), np.linspace(0, 0.12, 20), np.linspace(0, 0.03, 20)])])
    px = lambda off: np.stack([K[0, 0] * (hand[:, 0] + off) / hand[:, 2] + K[0, 2], K[1, 1] * hand[:, 1] / hand[:, 2] + K[1, 2]], 1) / [640, 480]
    for k in range(30):
        rgb.push(k / 30, px(0.0))
        ir.push(k / 30, px(-0.1))  # the second camera has t_x = -0.1
        inp.step()
    p3 = inp.post3
    assert p3.ok.all() and np.allclose(p3.mean[:, 2], hand[:, 2], atol=0.02)
    tele = inp.telemetry()
    assert tele["fusion_mode"] == "3D (calibrated)" and max(v for v in tele["reproj_px"].values() if v is not None) < 1.0 and tele["depth_sd"] < 0.1
    assert np.allclose(inp.graph[0], px(0.0), atol=0.01)  # the hand is the posterior projected into the first camera's plane
