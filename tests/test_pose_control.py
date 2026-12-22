import numpy as np

from kineticcomputing.interface.physics import Sphere
from kineticcomputing.interface.pose import PoseFrame
from kineticcomputing.interface.pose_control import PoseToForce, ReplayPoseInput, scripted_motion


def drive(frames, seg_times):
    s, inp = Sphere(gamma=3.0), ReplayPoseInput(frames)
    at, k = {}, 0
    while s.t < frames[-1].t:
        for name, t0, t1 in seg_times:
            at.setdefault((name, "start"), s.r.copy()) if s.t >= t0 else None
            at.setdefault((name, "end"), s.r.copy()) if s.t >= t1 else None
        s.step(inp.sample(s, None, s.t))
    return {n: at[(n, "end")] - at[(n, "start")] for n, _, _ in seg_times}


def test_scripted_motions_move_the_sphere_along_the_matching_axis_only():
    frames, segs = scripted_motion()
    d = drive(frames, segs)
    for name, axis in (("right", 0), ("up", 1), ("toward", 2)):
        v = d[name]
        assert v[axis] > 0.15, (name, v)
        others = np.delete(np.abs(v), axis)
        assert others.max() < 0.2 * v[axis], (name, v)


def test_rest_inside_dead_zone_gives_no_force():
    m = PoseToForce()
    f = np.zeros(3)
    for fr in scripted_motion()[0][:45]:  # the 1.5 s of rest
        f = m.update(fr)
    assert not m.calibrating and np.allclose(f, 0, atol=1e-6)


def test_missing_pose_decays_force_to_zero():
    frames, segs = scripted_motion()
    m = PoseToForce()
    up_end = segs[0][2]
    peak = max(np.abs(m.update(fr)).max() for fr in frames if fr.t < up_end)
    f = np.zeros(3)
    for k in range(60):
        f = m.update(PoseFrame(up_end + k / 30, None, None))
    assert peak > 3 and np.abs(f).max() < 0.1
