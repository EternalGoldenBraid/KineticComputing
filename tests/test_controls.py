import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
import pygame as pg
import pytest

from kineticcomputing.interface.controlmode import Control
from kineticcomputing.interface.controls import ControlPanel, build_params
from kineticcomputing.interface.devpanel import Script
from kineticcomputing.interface.graphview import Geometry
from kineticcomputing.interface.hand_input import HandInput
from kineticcomputing.interface.pose_control import AvatarInput, PoseToForce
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
    params = build_params(m, state, lambda: calls.append("recal"), view)
    acts = {"recal": lambda a: calls.append("recal") or "recal", "mode": lambda a: "AVATAR"}
    return m, state, calls, ControlPanel(params, acts)


def test_hjkl_only_act_when_focused_and_arrows_are_never_consumed(setup):
    m, _, _, p = setup
    assert not p.handle(pg, key(pg.K_l, "l")) and m.gain == 6.0
    assert not p.handle(pg, key(pg.K_RIGHT))
    assert p.handle(pg, key(pg.K_TAB)) and p.focus
    p.handle(pg, key(pg.K_l, "l"))
    assert m.gain == 6.5
    p.handle(pg, key(pg.K_l, "L"))
    assert m.gain == 9.0
    p.handle(pg, key(pg.K_h, "h"))
    assert m.gain == 8.5
    p.handle(pg, key(pg.K_j, "j"))
    p.handle(pg, key(pg.K_k, "k"))
    p.handle(pg, key(pg.K_k, "k"))
    assert p.params[p.sel].name == p.params[-1].name  # wraps upward


def test_dead_and_full_keep_a_gap_and_clamp(setup):
    m, _, _, p = setup
    by = {q.name: q for q in p.params}
    by["dead"].parse("5")
    assert m.dead <= m.full - 0.05 + 1e-9
    by["full"].parse("0.0")
    assert m.full >= m.dead + 0.05 - 1e-9


def test_command_line_set_and_errors_and_swallows_keys(setup):
    m, state, calls, p = setup
    assert p.handle(pg, key(pg.K_SEMICOLON, ":")) and p.cmd == ""
    typed(p, "set gain 8")
    assert p.handle(pg, key(pg.K_r, "r"))  # typed r is swallowed, not a new-cue key
    p.cmd = "set gain 8"
    p.handle(pg, key(pg.K_RETURN, "\r"))
    assert m.gain == 8.0 and p.cmd is None and p.msg == "gain = 8.00"
    for text, frag in (("set gain x", "bad value"), ("set nope 1", "usage"), ("bogus", "unknown"), ("mode", "AVATAR")):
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


def _mapper(offset):
    m = PoseToForce()
    m.neutral = np.zeros(3)
    m.wrist_xyz = np.asarray(offset, float)
    return m


def test_control_target_is_shaped_and_signs_follow_the_mode():
    c = Control(mode="attract", k=4.0)
    assert np.allclose(c.target(_mapper([0.1, 0, 0])), 0)  # inside the dead zone
    assert np.allclose(c.target(_mapper([-5, 0.625, 0])), [-0.9, 0.45, 0])  # clipped at full, halfway in between
    m, u, r = _mapper([5, 0, 0]), np.array([1.0, 0, 0]), np.zeros(3)
    assert np.allclose(c.apply(u, r, m)[0], [3.6, 0, 0])  # pulled toward the target
    c.mode = "repel"
    assert np.allclose(c.apply(u, r, m)[0], [-3.6, 0, 0])
    c.mode = "push"
    assert c.apply(u, r, m) == (u, None)
    c.mode = "attract"
    assert not c.apply(u, r, m, ok=False)[0].any()  # no valid pose, no force


def test_attract_settles_on_the_target():
    from kineticcomputing.interface.physics import Sphere

    c, m = Control(mode="attract"), _mapper([5, 0, 0])
    s = Sphere()
    for _ in range(3000):
        s.step(c.apply(None, s.r, m)[0])
    assert np.allclose(s.r, c.target(m), atol=0.05)


def test_mode_and_k_are_panel_parameters(setup):
    m, state, _, _ = setup
    c = Control()
    p = ControlPanel(build_params(m, state, lambda: None, lambda k, v: None, control=c), {})
    p.cmd = "set mode attract"
    p.handle(pg, key(pg.K_RETURN, "\r"))
    assert c.mode == "attract"
    p.cmd = "set mode bogus"
    p.handle(pg, key(pg.K_RETURN, "\r"))
    assert c.mode == "attract" and "push" in p.msg
    p.focus, p.sel = True, 0
    p.handle(pg, key(pg.K_l, "l"))
    assert c.mode == "repel"


def test_presets_override_and_saved_values_round_trip(tmp_path, monkeypatch):
    from kineticcomputing.interface import launcher, sandbox

    seen = {}
    monkeypatch.setattr(sandbox, "run", lambda a: seen.update(vars(a)) or ([], 0.0))
    sandbox.main(["--preset", "hand", "--control", "repel"])
    assert seen["hand_live"] and seen["overlay"] and seen["graph"]
    assert seen["control"] == "repel" and seen["explicit"] == {"mode"}  # the flag beats the preset
    sandbox.main(["--preset", "avatar"])
    assert seen["pose_avatar"] and not seen["hand_live"] and seen["control"] == "attract" and not seen["explicit"]

    path = tmp_path / "s.json"
    m, c = PoseToForce(), Control(mode="attract", k=9.0)
    m.gain, m.mirror = 11.0, True
    launcher.save(launcher.collect(m, c), path)
    m2, c2 = PoseToForce(), Control()
    launcher.apply_saved(launcher.load(path), m2, c2, explicit={"k"})
    assert (m2.gain, m2.mirror, c2.mode, c2.k) == (11.0, True, "attract", 4.0)  # explicit k is kept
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
    m.sel = 2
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
def test_sandbox_renders_at_window_sizes(tmp_path, size):
    from kineticcomputing.interface import sandbox

    sandbox.main(["--preset", "avatar", "--headless", "--size", size, "--seconds", "0.5", "--shots", "0.4", "--out", str(tmp_path)])
    img = pg.image.load(str(next(tmp_path.glob("*.png"))))
    assert img.get_size() == tuple(int(v) for v in size.split("x"))


def _flux_run(script, seconds, mode="flux", substrate="uniform"):
    from kineticcomputing.interface.devpanel import Script

    pg.init()
    inp = AvatarInput(pg, mirror_default(), script=Script(script))
    c = Control(mode=mode)
    c.flux.substrate = substrate
    dt, t, out = 1 / 120, 0.0, []
    while t < seconds:
        u = inp.sample(None, None, t)
        c.flux.tick(inp.map, dt, inp.graph[1])
        out.append((t, c.apply(u, np.zeros(3), inp.map, True)[0].copy()))
        t += dt
    return out, c


def mirror_default():
    return PoseToForce(mirror=True)


def test_flux_lift_gives_upward_momentum_that_decays_after_the_motion():
    out, c = _flux_run("lift:1.0-2.0", 7.0)
    peak = max(p[1] for t, p in out if t < 3.0)
    assert peak > 1.0 and all(abs(p[0]) < 1e-6 and abs(p[2]) < 1e-6 for _, p in out)
    assert min(p[1] for t, p in out) > -0.1  # never pushes down while raising
    assert out[-1][1][1] < 0.02 * peak  # decayed with tau_s once the hands stop


def test_flux_opposite_motions_cancel_and_stillness_gives_nothing():
    out, _ = _flux_run("lift:1.0-2.0,lower:3.0-4.0", 4.0)
    assert min(p[1] for t, p in out if t > 3.1) < -1.0  # lowering pushes down
    still, _ = _flux_run("", 3.0)
    assert max(abs(p).max() for _, p in still) == 0.0


def test_flux_cancels_opposite_node_velocities_and_ignores_hidden_nodes():
    from kineticcomputing.interface.controlmode import Flux

    f = Flux()
    pose = np.zeros((4, 3))
    f.observe(pose, 0.0)
    moved = pose.copy()
    moved[0, 1], moved[1, 1] = 0.2, -0.2  # one node up, one down
    f.observe(moved, 0.1)
    assert np.allclose(f.v_mean, 0)
    g = Flux()
    g.observe(pose, 0.0, vis=[1, 1, 1, 0])
    moved = pose.copy()
    moved[3, 1] = 5.0  # only the hidden node moves
    g.observe(moved, 0.1, vis=[1, 1, 1, 0])
    assert np.allclose(g.v_mean, 0)


def test_flux_params_appear_only_in_flux_mode(setup):
    m, state, _, _ = setup
    c = Control()
    p = ControlPanel(build_params(m, state, lambda: None, lambda k, v: None, control=c), {})
    names = lambda: [x.name for x in p.shown]
    assert "kappa" not in names() and "k" not in names()
    p.cmd = "set mode flux"
    p.handle(pg, key(pg.K_RETURN, "\r"))
    assert c.mode == "flux" and "kappa" in names() and "tau_s" in names() and "k" not in names()
    assert "substrate" in names() and "gain" not in names() and "sigma" in names()
    p.cmd = "set substrate uniform"
    p.handle(pg, key(pg.K_RETURN, "\r"))
    assert c.flux.substrate == "uniform" and "sigma" not in names()


def test_spatial_flux_injects_near_the_moving_node_and_decays():
    out, c = _flux_run("lift:1.0-2.0", 1.8, substrate="spatial")
    fx = c.flux
    mag = np.linalg.norm(fx.grid, axis=-1)
    g = np.linspace(-1, 1, fx.n)
    hand = fx.nodes[16]  # moving wrist
    ix = [int(np.abs(g - h).argmin()) for h in hand]
    far = np.array([0.0, -1.0, -1.0])  # far from every node
    assert mag[tuple(ix)] > 3 * np.linalg.norm(fx.sample(far))
    peak = mag.max()
    for _ in range(int(3.0 / (1 / 120))):  # motion stopped: no frames, the field fades
        fx.drive[:] = 0.0
        fx.step(1 / 120)
    assert np.linalg.norm(fx.grid, axis=-1).max() < 0.05 * peak


def test_sphere_force_is_the_trilinearly_sampled_field_and_uniform_is_unchanged():
    out, c = _flux_run("lift:1.0-2.0", 1.6, substrate="spatial")
    fx = c.flux
    r = np.array([0.3, -0.2, 0.1])
    f = c.apply(None, r, None, True)[0]
    assert np.allclose(f, fx.sample(r)) and np.allclose(fx.felt, f)
    g = np.linspace(-1, 1, fx.n)
    assert np.allclose(fx.sample([g[3], g[5], g[7]]), fx.grid[3, 5, 7])  # grid nodes are exact
    fx.substrate = "uniform"
    assert np.allclose(c.apply(None, r, None, True)[0], fx.p)


def test_fluxview_draws_every_slice_axis():
    from kineticcomputing.interface.fluxview import draw_slice
    from kineticcomputing.interface.sandbox import Camera

    pg.init()
    surf = pg.Surface((400, 300))
    font = pg.font.Font(None, 16)
    for ax in range(3):
        draw_slice(pg, surf, Camera((400, 300), dist=4.0), lambda p: np.array([0.0, 1.0, 0.0]), ax, 0.0, 1.0, 12, font)
