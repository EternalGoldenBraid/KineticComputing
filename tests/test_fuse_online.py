import numpy as np

from kineticcomputing.interface.fuse_online import Delay, OnlineMapping

TAU = 0.05
A, B = np.array([[0.9, 0.05], [-0.05, 0.9]]), np.array([0.05, 0.02])
OFF = np.array([[0, 0], [0.03, -0.04], [-0.02, -0.05]])  # wrist + two tips


def hand(u, still=(14, 22)):
    if still[0] <= u < still[1]:
        u = still[0]
    c = np.array([.5 + .2 * np.sin(2 * np.pi * .5 * u) + .1 * np.sin(2 * np.pi * 1.3 * u), .5 + .15 * np.sin(2 * np.pi * .7 * u + 1) + .05 * np.sin(2 * np.pi * 1.9 * u)])
    return c + OFF


def run(shift_at=None, dur=45.0, seed=0, sd=0.003, outlier=0.03, drop=0.1):
    rng = np.random.default_rng(seed)
    om = OnlineMapping()
    flags = []
    for k, t in enumerate(np.arange(0, dur, 1 / 60)):
        rgb = hand(t) + sd * rng.standard_normal((3, 2))
        a, b = (A, B) if shift_at is None or t < shift_at else (A * 0.8, B + 0.08)
        ir = (hand(t - TAU) - .5) @ a.T + .5 + b + sd * rng.standard_normal((3, 2))
        if rng.random() < outlier:
            ir[0] += rng.uniform(-.2, .2, 2)
        ok_rgb = np.full(3, k % 2 == 0)  # 30 Hz: no NEW sample on odd frames
        ok_ir = np.full(3, k % 3 == 0 and rng.random() > drop)  # 20 Hz with dropouts
        ok_ir[2] &= rng.random() > .3  # a fingertip lost now and then
        om.update(t + TAU * 0, ir, rgb, ok_ir, ok_rgb)  # same stamp: the offset is in the content
        flags.append(om.status)
    return om, flags


def gap(om, a=A, b=B, w=1000):
    g = np.linspace(.25, .75, 5)
    p = np.array([[x, y] for x in g for y in g])
    want = (p - .5 - b) @ np.linalg.inv(a).T + .5
    return float(np.sqrt(np.mean(np.sum((om.mapping(p) - want) ** 2, 1)))) * w


def test_identity_until_converged_then_accurate():
    om, st = run()
    assert not st[5].converged and np.allclose(OnlineMapping().mapping(np.array([[.3, .4]])), [[.3, .4]])
    assert st[-1].converged and gap(om) < 6
    assert abs(st[-1].offset_s - TAU) < 0.012 and st[-1].offset_ready
    assert st[-1].n_rejected > 0 and not st[-1].jump
    assert any(s.frozen for s in st[len(st) // 3:])  # still hold
    assert st[-1].bias_floor * 1000 < 8


def test_camera_shift_flags_jump_and_recovers():
    om, st = run(shift_at=30.0, dur=60.0)
    first = next(i for i, s in enumerate(st) if s.jump)
    assert 30 < first / 60 < 34
    assert gap(om, A * 0.8, B + 0.08) < 8
    om.clear_jump()
    assert not om.status.jump


def test_delay_helper_aligns_streams():
    d = Delay(0.05)
    for t in np.arange(0, 1, 1 / 30):
        d.push(t, [t, 2 * t])
    assert np.allclose(d.at(0.5), [0.45, 0.9], atol=1e-9)
    assert d.at(0.02) is None  # not buffered that far back yet
