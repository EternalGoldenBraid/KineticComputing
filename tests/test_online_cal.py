import numpy as np

from kineticcomputing.interface import online_cal as oc

TAU = 0.06
A = np.array([[0.9, 0.05], [-0.05, 0.9]])
B = np.array([0.05, 0.02])


def stream(seed=0, shift_at=None, still=(15, 23), outlier=0.03, dur=45.0, sd=0.003):
    """Rows: RGB 30 Hz, IR 20 Hz (every 2nd of 40 Hz strobe dropped); IR sees the hand through map A,B, stamped TAU late."""
    rng = np.random.default_rng(seed)

    def pos(u):
        if still[0] <= u < still[1]:
            u = still[0]
        return np.array([.5 + .2 * np.sin(2 * np.pi * .5 * u) + .1 * np.sin(2 * np.pi * 1.3 * u), .5 + .15 * np.sin(2 * np.pi * .7 * u + 1) + .05 * np.sin(2 * np.pi * 1.9 * u)])

    rows = []
    for t in np.arange(0, dur, 1 / 30):
        rows.append({"cam": "rgb", "t": float(t), "wrist": (pos(t) + sd * rng.standard_normal(2)).tolist(), "score": 0.9})
    for k, t in enumerate(np.arange(0, dur, 1 / 40)):
        if k % 2:
            rows.append({"cam": "ir", "t": float(t + TAU), "wrist": None, "score": None})
            continue
        a, b = (A, B) if shift_at is None or t < shift_at else (A * 0.8, B + 0.08)
        x = a @ (pos(t) - .5) + .5 + b + sd * rng.standard_normal(2)
        if rng.random() < outlier:
            x = x + rng.uniform(-.2, .2, 2)
        rows.append({"cam": "ir", "t": float(t + TAU), "wrist": x.tolist(), "score": 0.9})
    return rows


def true_gap(cal, a=A, b=B, w=1000):
    g = np.linspace(.25, .75, 5)
    ir = np.array([[x, y] for x in g for y in g])
    want = (ir - .5 - b) @ np.linalg.inv(a).T + .5  # inverse of IR = a(p-.5)+.5+b
    return float(np.sqrt(np.mean(np.sum((cal.map(ir) - want) ** 2, 1)))) * w


def test_converges_with_outliers_and_still():
    cal = oc.replay(stream())
    assert abs(cal.tau - TAU) < 0.012
    assert true_gap(cal) < 6  # px at 1000 px
    assert cal.n_rej > 0 and not cal.jumps
    assert any(f for *_, f, _ in cal.log)  # froze during the still hold
    assert cal.bias_floor * 1000 < 8


def test_flags_camera_shift_and_recovers():
    cal = oc.replay(stream(shift_at=30.0, dur=60.0))
    assert len(cal.jumps) == 1 and 30 < cal.jumps[0] < 33
    assert true_gap(cal, A * 0.8, B + 0.08) < 8
