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


def test_one_euro_cuts_jitter_on_a_still_wrist_and_follows_a_fast_move():
    from kineticcomputing.interface.filters import OneEuro

    rng = np.random.default_rng(0)
    f, dt = OneEuro(), 1 / 30
    still = np.array([f(0.03 * rng.standard_normal(3), k * dt) for k in range(150)])
    assert still[30:].std() < 0.5 * 0.03  # jitter at least halved once settled
    f = OneEuro()
    out = [f(np.array([min(k * dt * 2.0, 1.0), 0, 0]), k * dt)[0] for k in range(60)]  # ramp 2 widths/s, then hold
    assert out[-1] > 0.95 and out[20] > 0.8 * min(20 * dt * 2.0, 1.0)  # little lag while moving


def test_normalise_fn_hook_and_reanchor():
    m = PoseToForce(normalise_fn=lambda f: None, calib_frames=2)
    m.update(PoseFrame(0.0, None, None))
    assert m.pose is None and m.n_missing == 1
    m.neutral = np.ones(3)
    m.reanchor()
    assert m.neutral is None
