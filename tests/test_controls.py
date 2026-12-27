import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
import pygame as pg
import pytest

from kineticcomputing.interface.controlmode import Flux
from kineticcomputing.interface.controls import ControlPanel, build_params
from kineticcomputing.interface.devpanel import Script
from kineticcomputing.interface.graphview import Geometry
from kineticcomputing.interface.hand_input import HandInput
from kineticcomputing.interface.pose_control import AvatarInput, PoseToForce
from kineticcomputing.interface.slotstate import slots_of
from test_devpanel import _hand


def key(k, ch=""):
    return pg.event.Event(pg.KEYDOWN, key=k, unicode=ch, mod=0)


def typed(panel, text):
    for ch in text:
        panel.handle(pg, key(ord(ch) if ch.isalnum() else 0, ch))


@pytest.fixture
def setup():
    m, state, calls = PoseToForce(), {"overlay": False, "graph": False}, []
    view = lambda k, v: state.__setitem__(k, v)
    params = build_params(m, state, lambda: calls.append("recal"), view, Flux())
    acts = {"recal": lambda a: calls.append("recal") or "recal", "mode": lambda a: "AVATAR"}
    return m, state, calls, ControlPanel(params, acts)


def test_hjkl_only_act_when_focused_and_arrows_are_never_consumed(setup):
    _, _, _, p = setup
    gain = lambda: p.params[0].get()  # push_gain, the first parameter
    assert not p.handle(pg, key(pg.K_l, "l")) and gain() == 8.0
    assert not p.handle(pg, key(pg.K_RIGHT))
    assert p.handle(pg, key(pg.K_TAB)) and p.focus
    p.handle(pg, key(pg.K_l, "l"))
    assert gain() == 8.5
    p.handle(pg, key(pg.K_l, "L"))
    assert gain() == 11.0
    p.handle(pg, key(pg.K_h, "h"))
    assert gain() == 10.5
    p.handle(pg, key(pg.K_j, "j"))
    p.handle(pg, key(pg.K_k, "k"))
    p.handle(pg, key(pg.K_k, "k"))
    assert p.shown[p.sel].name == p.shown[-1].name  # wraps upward


def test_command_line_set_and_errors_and_swallows_keys(setup):
    m, state, calls, p = setup
    assert p.handle(pg, key(pg.K_SEMICOLON, ":")) and p.cmd == ""
    typed(p, "set push_gain 3")
    assert p.handle(pg, key(pg.K_r, "r"))  # typed r is swallowed, not a new-cue key
    p.cmd = "set push_gain 3"
    p.handle(pg, key(pg.K_RETURN, "\r"))
    assert p.params[0].get() == 3.0 and p.cmd is None and p.msg == "push_gain = 3.00"
    for text, frag in (("set push_gain x", "bad value"), ("set nope 1", "usage"), ("bogus", "unknown"), ("mode", "AVATAR")):
        p.cmd = text
        p.handle(pg, key(pg.K_RETURN, "\r"))
        assert frag in p.msg
    p.cmd = "set overlay on"
    p.handle(pg, key(pg.K_RETURN, "\r"))
    assert state["overlay"] is True
    p.handle(pg, key(pg.K_SEMICOLON, ":"))
    p.handle(pg, key(pg.K_ESCAPE))
    assert p.cmd is None


def test_mirror_param_flips_and_recalibrates_and_help_closes_on_any_key(setup):
    m, _, calls, p = setup
    p.cmd = "set mirror off"
    p.handle(pg, key(pg.K_RETURN, "\r"))
    assert m.mirror is False and calls == ["recal"]
    assert p.handle(pg, key(pg.K_SLASH, "?")) and p.help
    assert p.handle(pg, key(pg.K_a, "a")) and not p.help


@pytest.mark.parametrize("mirror", [False, True])
def test_graph_geometry_puts_filtered_wrist_on_the_raw_wrist_at_rest(mirror):
    h = HandInput(mirror=mirror)
    for k in range(60):
        h.push(_hand(k / 30, (0.4, 0.6)))
    g = Geometry(h, 630, 546)
    raw = g._disp(h.graph[0][0])
    assert np.allclose(g.px(h.map.wrist_xyz), raw, atol=1.0)

    a = AvatarInput(None, PoseToForce(mirror=mirror), script=Script("right:3-4"))
    for k in range(int(2 * 60)):
        a.sample(None, None, k / 60)
    g = Geometry(a, 630, 546)
    assert np.allclose(g.px(a.map.wrist_xyz), g._disp(a.graph[0][a.map.wrist]), atol=630 * 0.03)


def test_presets_override_and_saved_values_round_trip(tmp_path, monkeypatch):
    from kineticcomputing.interface import launcher, app

    seen = {}
    monkeypatch.setattr(app, "run", lambda a: seen.update(vars(a)) or ([], 0.0))
    app.main(["--preset", "hand", "--no-mirror"])
    assert seen["hand_live"] and seen["overlay"] and seen["graph"]
    assert seen["no_mirror"] and seen["explicit"] == {"mirror"}  # the flag beats the preset
    app.main(["--preset", "avatar"])
    assert seen["pose_avatar"] and not seen["hand_live"] and not seen["explicit"]

    path = tmp_path / "s.json"
    m, f = PoseToForce(), Flux(push_gain=11.0)
    m.mirror = True
    launcher.save(launcher.collect(m, f), path)
    m2, f2 = PoseToForce(), Flux()
    launcher.apply_saved(launcher.load(path), m2, f2, explicit={"mirror"})
    assert (f2.push_gain, m2.mirror) == (11.0, False)  # explicit mirror is kept
    path.write_text('{"mode": "attract", "k": 4, "gain": 6, "push_gain": 5, "inertia": "bogus"}')  # old keys and bad values are ignored
    f3 = Flux()
    launcher.apply_saved(launcher.load(path), PoseToForce(), f3)
    assert (f3.push_gain, f3.inertia) == (5.0, 0.5)
    assert launcher.load(tmp_path / "missing.json") == {}


class FakeCap:
    def __init__(self, shape):
        self.shape, self.released = shape, False

    def isOpened(self):
        return True

    def read(self):
        f = np.zeros(self.shape, np.uint8)
        f[..., 0] = 200  # blue in BGR
        return True, f

    def release(self):
        self.released = True


def test_devices_skip_metadata_and_resolve_by_name():
    from kineticcomputing.interface.cameras import Device, list_devices, resolve

    table = {"/dev/video0": Device(0, "Integrated Camera", False), "/dev/video1": None,
             "/dev/video2": Device(2, "Integrated Camera", True), "/dev/video3": None}
    devs = list_devices(sorted(table), probe_fn=table.get)
    assert [d.label for d in devs] == ["0 Integrated Camera (RGB)", "2 Integrated Camera (IR, grey)"]
    assert resolve("2", []) == 2 and resolve("ir", devs) == 2 and resolve("RGB", devs) == 0
    with pytest.raises(SystemExit):
        resolve("integrated", devs)  # ambiguous
    with pytest.raises(SystemExit):
        resolve("nope", devs)


def test_preview_opens_only_while_highlighted_and_greys_ir():
    from kineticcomputing.interface.cameras import Device, Preview

    opened = []
    pv = Preview(open_fn=lambda i: opened.append(FakeCap((4, 6, 3))) or opened[-1])
    rgb_dev, ir_dev = Device(0, "C", False), Device(2, "C", True)
    pv.show(rgb_dev)
    pv.show(rgb_dev)
    assert len(opened) == 1
    f = pv.frame()
    assert f.shape == (4, 6, 3) and f[0, 0, 2] == 200 and f[0, 0, 0] == 0  # BGR -> RGB
    pv.show(ir_dev)
    assert opened[0].released and len(opened) == 2
    g = pv.frame()
    assert (g[..., 0] == g[..., 1]).all() and (g[..., 1] == g[..., 2]).all()  # grey
    pv.show(None)
    assert opened[1].released and pv.frame() is None


class FakePreview:
    index = None
    error = ""

    def show(self, d):
        self.index = None if d is None else d.index

    def frame(self):
        return None

    def close(self):
        pass


def test_start_menu_keys_select_camera_and_start():
    from kineticcomputing.interface.cameras import Device
    from kineticcomputing.interface.launcher import PRESETS, Menu

    m = Menu(cams=[Device(0, "A", False), Device(2, "A", True)], preview=FakePreview())
    for k, ch in ((pg.K_j, "j"), (pg.K_j, "j"), (pg.K_k, "k"), (pg.K_l, "l")):
        m.key(pg, key(k, ch))
    assert m.choice == list(PRESETS)[1] and m.camera == 2 and not m.done
    m.key(pg, key(pg.K_RETURN, "\r"))
    assert m.done
    pg.init()
    surf = pg.Surface((960, 720))
    m.draw(pg, surf, (pg.font.SysFont("dejavusans", 30), pg.font.SysFont("dejavusans", 18)))
    assert m.preview.index == 2  # highlighted camera preset: previewing
    m.sel = list(PRESETS).index("avatar")
    m.draw(pg, surf, (pg.font.SysFont("dejavusans", 30), pg.font.SysFont("dejavusans", 18)))
    assert m.preview.index is None  # avatar needs no camera


@pytest.mark.parametrize("win,canvas", [((960, 600), (1152, 720)), ((1920, 1080), (1280, 720)), ((2560, 1440), (1280, 720)),
                                        ((3440, 1440), (1512, 720)), ((800, 900), (900, 720))])
def test_canvas_follows_window_aspect_within_limits(win, canvas):
    from kineticcomputing.interface.display import canvas_size

    assert canvas_size(win) == canvas
    assert canvas_size(win, fixed=(960, 720)) == (960, 720)


def test_display_resize_clamps_and_scales_to_the_window():
    from kineticcomputing.interface.display import MIN_WINDOW, Display

    pg.init()
    d = Display(pg, (960, 720))
    assert d.handle(pg.event.Event(pg.VIDEORESIZE, w=1920, h=1080, size=(1920, 1080)))
    assert d.canvas.get_size() == (1280, 720) and pg.display.get_surface().get_size() == (1920, 1080)
    d.canvas.fill((255, 0, 0))
    d.present()
    assert pg.display.get_surface().get_at((960, 540))[:3] == (255, 0, 0)  # canvas fills the 16:9 window
    d.handle(pg.event.Event(pg.VIDEORESIZE, w=200, h=100, size=(200, 100)))
    assert pg.display.get_surface().get_size() == MIN_WINDOW


@pytest.mark.parametrize("size", ["960x600", "1920x1080"])
def test_app_renders_at_window_sizes(tmp_path, size):
    from kineticcomputing.interface import app

    app.main(["--preset", "avatar", "--headless", "--size", size, "--seconds", "0.5", "--shots", "0.4", "--out", str(tmp_path)])
    img = pg.image.load(str(next(tmp_path.glob("*.png"))))
    assert img.get_size() == tuple(int(v) for v in size.split("x"))


def _peak_cell(c):
    """The field vector of the strongest cell: a global readout of the spatial field."""
    flat = c.grid.reshape(-1, 3)
    return flat[np.linalg.norm(flat, axis=-1).argmax()]


def _flux_run(script, seconds):
    from kineticcomputing.interface.devpanel import Script

    pg.init()
    inp = AvatarInput(pg, mirror_default(), script=Script(script))
    c = Flux()
    dt, t, out = 1 / 120, 0.0, []
    while t < seconds:
        u = inp.sample(None, None, t)
        c.tick(slots_of(inp), dt)
        out.append((t, _peak_cell(c)))
        t += dt
    return out, c


def mirror_default():
    return PoseToForce(mirror=True)


def test_flux_lift_gives_upward_momentum_that_decays_after_the_motion():
    out, c = _flux_run("lift:1.0-2.0", 7.0)
    peak = max(p[1] for t, p in out if t < 3.0)
    assert peak > 1.0 and all(abs(p[0]) < 1e-6 and abs(p[2]) < 1e-6 for _, p in out)
    assert min(p[1] for t, p in out if t < 2.0) > -0.1  # never pushes down while raising
    assert abs(out[-1][1][1]) < 0.2 * peak  # decayed once the hands stop


def test_flux_opposite_motions_cancel_and_stillness_gives_nothing():
    out, _ = _flux_run("lift:1.0-2.0,lower:3.0-4.0", 4.0)
    assert min(p[1] for t, p in out if t > 3.1) < -1.0  # lowering pushes down
    still, _ = _flux_run("", 3.0)
    assert max(abs(p).max() for _, p in still) == 0.0


def test_flux_cancels_opposite_node_velocities_and_ignores_hidden_nodes():
    from kineticcomputing.interface.controlmode import Flux

    f = Flux()
    pose = np.zeros((4, 3))
    f.observe(pose[None], 0.0, np.ones((1, 4)))
    moved = pose.copy()
    moved[0, 1], moved[1, 1] = 0.2, -0.2  # one node up, one down
    f.observe(moved[None], 0.1, np.ones((1, 4)))
    assert np.allclose(f.v_mean, 0)
    g = Flux()
    g.observe(pose[None], 0.0, np.array([[1, 1, 1, 0.0]]))
    moved = pose.copy()
    moved[3, 1] = 5.0  # only the hidden node moves
    g.observe(moved[None], 0.1, np.array([[1, 1, 1, 0.0]]))
    assert np.allclose(g.v_mean, 0)


def test_flux_params_are_the_descriptive_names(setup):
    m, state, _, _ = setup
    c = Flux()
    p = ControlPanel(build_params(m, state, lambda: None, lambda k, v: None, flux=c), {})
    names = lambda: [x.name for x in p.shown]
    assert {"push_gain", "inertia", "damping", "restoring_pull", "wave_speed", "rest_deadband", "rest_filter_hz", "filter_opening", "smoothing"} <= set(names())
    assert not {"kappa", "rho", "gamma_s", "k_s", "c", "tau_s", "dynamics", "substrate", "sigma", "diffuse", "v_dead", "min_cutoff", "beta"} & set(names())
    assert not {"gain", "dead", "full", "tau", "mode", "k"} & set(names())


def test_spatial_flux_injects_near_the_moving_node_and_decays():
    out, c = _flux_run("lift:1.0-2.0", 1.8)
    fx = c
    mag = np.linalg.norm(fx.grid, axis=-1)
    g = np.linspace(-1, 1, fx.n)
    hand = fx.nodes[0][16]  # moving wrist
    ix = [int(np.abs(g - h).argmin()) for h in hand]
    far = np.array([0.0, -1.0, -1.0])  # far from every node
    assert mag[tuple(ix)] > 3 * np.linalg.norm(fx.sample(far))
    peak = mag.max()
    for _ in range(int(8.0 / (1 / 120))):  # motion stopped: no frames, the field fades
        fx.drive[:] = 0.0
        fx.step(1 / 120)
    assert np.linalg.norm(fx.grid, axis=-1).max() < 0.05 * peak


def test_sphere_force_is_the_trilinearly_sampled_field_():
    out, c = _flux_run("lift:1.0-2.0", 1.6)
    fx = c
    r = np.array([0.3, -0.2, 0.1])
    f = fx.force(r)
    assert np.allclose(f, fx.sample(r))
    g = np.linspace(-1, 1, fx.n)
    assert np.allclose(fx.sample([g[3], g[5], g[7]]), fx.grid[3, 5, 7])  # grid nodes are exact


def test_fluxview_draws_the_plane_slice():
    from kineticcomputing.interface.fluxview import draw_slice
    from kineticcomputing.interface.planeview import PlaneCamera

    pg.init()
    surf = pg.Surface((400, 300))
    draw_slice(pg, surf, PlaneCamera((400, 300)), lambda p: np.broadcast_to([0.0, 1.0, 0.0], np.shape(p)), 2, 0.0, 1.0, 12, pg.font.Font(None, 16))


def _face(t, dy=0.0, dx=0.0, mouth=0.0, present=True):
    from kineticcomputing.interface.face import FaceFrame

    if not present:
        return FaceFrame(t, None)
    rng = np.random.default_rng(1)
    lm = np.column_stack([0.5 + 0.12 * rng.uniform(-1, 1, 478), 0.5 + 0.15 * rng.uniform(-1, 1, 478), np.zeros(478)])
    lm[[33, 263], 0], lm[[33, 263], 1] = (0.44, 0.56), 0.45  # outer eye corners: inter-ocular distance 0.12
    lm[1, :2] = (0.5, 0.52)
    lm[:, 0] += dx
    lm[:, 1] += dy
    return FaceFrame(t, lm, None, {"jawOpen": mouth})


def _face_run(motion, seconds=3.0, mirror=False, mouth=False):
    from kineticcomputing.interface.face_input import FaceInput

    inp, fx, dt, t = FaceInput(mirror=mirror), Flux(restoring_pull=3.0), 1 / 120, 0.0
    peak, next_frame = np.zeros(3), 0.0
    while t < seconds:
        if t >= next_frame:
            inp.push(_face(t, *motion(t), mouth=0.5 if mouth else 0.0))
            next_frame += 1 / 30
        fx.gain_mod = 1.0 + 2.0 * inp.mouth_open if mouth else 1.0
        fx.tick(slots_of(inp), dt)
        cell = _peak_cell(fx)
        if abs(cell[1]) > abs(peak[1]):
            peak = cell.copy()
        t += dt
    return inp, fx, peak


def test_face_nod_makes_a_vertical_field_and_a_still_face_gives_none():
    nod = lambda t: (0.04 * min(max(t - 1.0, 0.0), 0.3) / 0.3, 0.0)  # head drops in the image (y down) over 0.3 s from t = 1
    inp, fx, peak = _face_run(nod, 1.8)
    assert peak[1] < -1.0 and abs(peak[0]) < 0.1 * abs(peak[1])  # image-down is -y; vertical dominates
    assert len(inp.graph[0]) == 23
    _, fx2, peak2 = _face_run(lambda t: (0.0, 0.0))
    assert np.allclose(peak2, 0) and np.allclose(fx2.grid, 0)
    _, fx3, _ = _face_run(nod, 5.0)
    assert np.linalg.norm(_peak_cell(fx3)) < 0.1  # the head stopped: the field fades


def test_face_mouth_modulator_and_lost_face_and_reanchor():
    nod = lambda t: (0.04 * min(max(t - 1.0, 0.0), 0.3) / 0.3, 0.0)
    _, _, plain = _face_run(nod, 1.8)
    _, _, wide = _face_run(nod, 1.8, mouth=True)
    assert wide[1] < 1.5 * plain[1]  # an open mouth (0.5) triples push_gain; saturation keeps it from a full 3x
    from kineticcomputing.interface.face_input import FaceInput

    inp = FaceInput()
    inp.push(_face(0.0, mouth=0.5))
    assert inp.mouth_open == 0.5
    inp.push(_face(0.1, present=False))
    assert inp.map.pose is None and inp.graph == (None, None)
    inp.recalibrate()
    inp.push(_face(0.2, dy=0.1))
    assert np.allclose(inp.map.pose[0], [0, 0, 0], atol=1e-9)  # the first frame after C is the new rest


def test_face_nodes_draw_in_dev_panel_and_graph_view():
    from kineticcomputing.interface.devpanel import draw_dev
    from kineticcomputing.interface.face_input import FaceInput
    from kineticcomputing.interface.graphview import draw_flux, draw_graph

    pg.init()
    inp = FaceInput()
    for k in range(3):
        inp.push(_face(k / 30, dy=0.01 * k))
    surf, font = pg.Surface((960, 720)), pg.font.Font(None, 18)
    draw_dev(pg, surf, font, inp, np.zeros(3), 60.0)
    draw_graph(pg, surf, inp, font)
    draw_flux(pg, surf, inp, Flux(), font)


def test_every_panel_param_is_documented_and_help_command_prints_it(setup):
    from kineticcomputing.interface.controls import PARAM_DOC

    panel = setup[3]
    face = build_params(PoseToForce(), {"overlay": False, "graph": False, "has_mouth": True}, lambda: None, lambda k, v: None, Flux())
    for p in face:
        assert p.name in PARAM_DOC and p.doc.startswith(p.name)
    msg = panel.run("help damping")
    assert "damping" in msg and "(1/s;" in msg and "0.05 to 10" in msg
    assert "no parameter" in panel.run("help nope")
    panel.run("help")
    assert panel.help
    panel.handle(pg, key(pg.K_TAB))  # second page, then any other key closes
    assert panel.help and panel.page == 1
    panel.handle(pg, key(pg.K_x, "x"))
    assert not panel.help


def test_param_clip_numbers_follow_the_parameter_and_clip_encodes(tmp_path):
    import shutil

    from kineticcomputing.interface.param_clips import make_clip

    pg.init()
    res = make_clip(pg, "pose", "push_gain", tmp_path if shutil.which("ffmpeg") else None)
    peaks = [r["peak_force"] for r in res["rows"]]
    assert peaks == sorted(peaks) and peaks[0] < peaks[-1]  # same motion, stronger push_gain, stronger force
    if shutil.which("ffmpeg"):
        assert 0 < (tmp_path / res["clip"]).stat().st_size < 500_000


def test_start_menu_mode_and_camera_multiselect_build_the_command_line():
    from kineticcomputing.interface.cameras import Device
    from kineticcomputing.interface.launcher import Menu

    m = Menu(cams=[Device(0, "A", False), Device(2, "A", True)], preview=FakePreview())
    assert m.argv() == ["--preset", "hand", "--camera", "0"]
    m.key(pg, key(pg.K_m, "m"))
    m.key(pg, key(pg.K_m, "m"))
    m.key(pg, key(pg.K_SPACE, " "))
    m.key(pg, key(pg.K_l, "l"))
    m.key(pg, key(pg.K_SPACE, " "))
    assert m.argv() == ["--preset", "hand", "--camera", "0,2", "--canvas"]
    m.key(pg, key(pg.K_SPACE, " "))  # unticks the highlighted one
    assert m.camera_spec == "0"


def test_mode_command_switches_view_live_and_flags_parse(tmp_path):
    from kineticcomputing.interface.app import main

    main(["--headless", "--preset", "avatar", "--cmd-at", "0.2=mode canvas;0.6=mode plane;1.0=mode sphere", "--seconds", "1.4", "--out", str(tmp_path)])
    main(["--headless", "--preset", "avatar", "--mode", "canvas", "--seconds", "0.5", "--out", str(tmp_path)])


def test_tui_flag_from_menu_and_spawn_command(monkeypatch):
    import subprocess

    from kineticcomputing.interface import telemetry
    from kineticcomputing.interface.launcher import Menu

    m = Menu(cams=[], preview=object())
    assert "--tui" not in m.argv()
    m.tui = True
    assert m.argv()[-1] == "--tui"

    seen = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: seen.append(cmd))
    monkeypatch.setenv("TMUX", "x")
    monkeypatch.setattr("shutil.which", lambda n: "/usr/bin/" + n)
    pytest.importorskip("textual")
    assert "tmux" in telemetry.spawn_panel(7123)
    assert seen[0][:3] == ["tmux", "split-window", "-h"] and "--port 7123" in seen[0][-1]


def test_menu_c_opens_camera_screen_and_passes_choice_and_calibration(monkeypatch, tmp_path):
    from kineticcomputing.interface import calibview
    from kineticcomputing.interface.cameras import Device
    from kineticcomputing.interface.launcher import Menu

    monkeypatch.setattr(calibview, "CAL_DIR", str(tmp_path))
    m = Menu(cams=[Device(0, "A", False), Device(2, "A", True)], preview=FakePreview())
    m.key(pg, key(pg.K_c, "c"))
    assert m.want_calib

    def select(devs):
        (tmp_path / "x.json").write_text("{}")  # the screen saved a calibration
        return [2, 0]

    m.calibrate(select)
    assert not m.want_calib and m.argv() == ["--preset", "hand", "--camera", "2,0", "--calibration", str(tmp_path / "x.json")]


def test_start_menu_c_runs_the_real_camera_screen_with_real_devices(monkeypatch, tmp_path):
    import os

    os.environ["SDL_VIDEODRIVER"] = "dummy"
    from kineticcomputing.interface import calibview, cameras, launcher

    monkeypatch.setattr(calibview, "CAL_DIR", str(tmp_path))
    real = calibview.run_camera_select
    monkeypatch.setattr(calibview, "run_camera_select", lambda *a, **k: real(*a, **{**k, "frames": 3, "cal_dir": str(tmp_path)}))
    devs = [cameras.Device(0, "Integrated Camera", False), cameras.Device(2, "Integrated Camera", True)]  # as cameras.list_devices() makes them
    monkeypatch.setattr(cameras, "list_devices", lambda: devs)
    monkeypatch.setattr(cameras, "Preview", FakePreview)
    posted = iter([pg.event.Event(pg.KEYDOWN, key=pg.K_c, unicode="c", mod=0), pg.event.Event(pg.KEYDOWN, key=pg.K_RETURN, unicode="\r", mod=0)] + [pg.event.Event(pg.KEYDOWN, key=pg.K_RETURN, unicode="\r", mod=0)])
    real_get = pg.event.get

    def get():  # C opens the screen, the first Enter closes it, the second starts the menu's launch
        e = next(posted, None)
        return real_get() + ([e] if e else [])

    monkeypatch.setattr(pg.event, "get", get)
    assert launcher.start_menu() == ["--preset", "hand", "--camera", "0"]
