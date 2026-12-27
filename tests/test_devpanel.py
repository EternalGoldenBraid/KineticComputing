import numpy as np
import pytest

from kineticcomputing.interface.devpanel import Feedback, Script, input_state
from kineticcomputing.interface.pose_control import AvatarInput


def test_script_holds_and_taps_fire_once_in_time():
    s = Script("right:1-2, lost:3-4, reset@5, cue@2.5")
    assert s.held(0.5) == set() and s.held(1.5) == {"right"} and s.held(2.0) == set() and s.held(3.5) == {"lost"}
    assert s.due(2.4) == [] and s.due(5.1) == ["cue", "reset"] and s.due(9.0) == []


def test_script_rejects_unknown_names():
    with pytest.raises(ValueError):
        Script("jump:1-2")
    with pytest.raises(ValueError):
        Script("jump@1")


def test_feedback_expires_in_sim_time():
    fb = Feedback()
    fb.say("toast", "hi", t=1.0, dur=2.0)
    assert fb.get("toast", 2.9)[0] == "hi" and fb.get("toast", 3.0) is None and fb.get("other", 1.0) is None


def test_avatar_script_drives_state_ok_lost_without_pygame():
    a = AvatarInput(None, script=Script("lost:2-3"))
    f = np.zeros(3)
    for k in range(int(4 * 60)):
        f = a.sample(None, None, k / 60)
        if k / 60 == 1.5:
            assert input_state(a) == "ok"
        if abs(k / 60 - 2.5) < 1e-9:
            assert input_state(a) == "lost"
    assert input_state(a) == "ok" and np.allclose(f, 0)
    assert input_state(object()) == "none"


@pytest.mark.parametrize("mirror", [False, True])
def test_avatar_arrow_right_pushes_sphere_right_in_either_mirror_mode(mirror):
    from kineticcomputing.interface.pose_control import PoseToForce

    a = AvatarInput(None, PoseToForce(mirror=mirror), script=Script("right:1-2"))
    f = np.zeros(3)
    for k in range(int(1.8 * 60)):
        f = a.sample(None, None, k / 60)
    assert f[0] > 1.0 and abs(f[1]) < 0.1


def _hand(t, wrist_xy, vis=0.9):
    from kineticcomputing.interface.hand import HandFrame

    img = np.tile(np.asarray(wrist_xy, float), (21, 1))
    img[9] = img[0] + [0.0, -0.1]  # middle MCP above the wrist: hand size 0.1
    return HandFrame(t, np.zeros((21, 3)), np.full(21, vis), 0.0, img)


def test_hand_input_calibrates_pushes_loses_and_reanchors_without_camera():
    from kineticcomputing.interface.hand_input import HandInput

    h = HandInput(mirror=False)
    t = 0.0
    for _ in range(30):
        h.push(_hand(t, (0.5, 0.6)))
        t += 1 / 30
    assert input_state(h) == "ok"
    for _ in range(30):
        h.push(_hand(t, (0.8, 0.6)))
        t += 1 / 30
    f = h.sample(None, None, t)
    assert f[0] > 1.0 and abs(f[1]) < 0.1  # image-right -> +x when unmirrored
    h.push(_hand(t, (0.5, 0.6), vis=0.0))
    assert input_state(h) == "lost" and h.wrist_px is not None
    h.recalibrate()
    assert input_state(h) == "lost"
    h.push(_hand(t + 1, (0.3, 0.3)))
    assert input_state(h) == "ok"


def test_dev_panel_draws_hand21_without_pose_indexing():
    import os

    os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame as pg

    from kineticcomputing.interface.devpanel import draw_dev
    from kineticcomputing.interface.hand_input import HandInput

    pg.init()
    surf = pg.display.set_mode((960, 720))
    h = HandInput()
    for k in range(5):
        h.push(_hand(k / 30, (0.5, 0.6)))
    draw_dev(pg, surf, pg.font.SysFont("dejavusans", 16), h, np.zeros(3), 60.0)


def test_dev_panel_and_mapper_tolerate_partial_and_all_nan_poses():
    import os

    os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame as pg

    from kineticcomputing.interface.devpanel import draw_dev
    from kineticcomputing.interface.hand_input import HandInput

    pg.init()
    surf = pg.display.set_mode((960, 720))
    font = pg.font.SysFont("dejavusans", 16)
    h = HandInput()

    # Partial NaN (as Fuser3D + project_to_plane emits for unseen or behind-camera nodes)
    frame = _hand(0.1, (0.5, 0.6))
    frame.img[4] = np.nan
    frame.img[12] = np.nan
    h.push(frame)
    assert np.isfinite(h.sample(None, None, 0.1)).all()
    draw_dev(pg, surf, font, h, np.zeros(3), 60.0)

    # All-NaN pose and NaN force must also draw without raising ValueError
    h.map.pose = np.full((21, 3), np.nan)
    draw_dev(pg, surf, font, h, np.array([np.nan, 0.0, np.inf]), 60.0)

    # Wrist-NaN frame must not poison the mapper's force state
    bad = _hand(0.2, (0.5, 0.6))
    bad.img[0] = np.nan
    h.push(bad)
    assert np.isfinite(h.sample(None, None, 0.2)).all()
