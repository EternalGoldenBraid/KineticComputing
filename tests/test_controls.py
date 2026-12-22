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
