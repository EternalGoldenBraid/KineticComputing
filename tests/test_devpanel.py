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


def test_avatar_script_drives_state_calibrating_ok_lost_without_pygame():
    a = AvatarInput(None, script=Script("lost:2-3"))
    assert input_state(a) == "calibrating"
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
