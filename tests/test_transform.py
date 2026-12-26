import numpy as np

from kineticcomputing.interface.fist import ClutchBrake, FistState
from kineticcomputing.interface.transform import (GestureStore, PaperState, PaperTracker, coast, dtw, increment, match)

RNG = np.random.default_rng(0)


def apply(x, tx, ty, log_s, th, c=None):
    c = x.mean(0) if c is None else c
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return np.exp(log_s) * (x - c) @ R.T + c + [tx, ty]


def test_increment_recovers_a_known_similarity_under_noise_and_dropouts():
    x = RNG.normal(size=(8, 2)) * 0.3
    want = np.array([0.05, -0.02, np.log(1.1), 0.2])
    inc = increment(x, apply(x, *want))
    assert inc.full and np.allclose(inc.vector(), want, atol=1e-12)
    y = apply(x, *want) + RNG.normal(size=x.shape) * 0.002
    ok = np.ones(8, bool)
    ok[[1, 5]] = False
    got = increment(x, y, RNG.random(8) + 0.5, ok).vector()
    # pan is the displacement of the centroid of the valid points; rotation and scale are about it
    assert np.abs(got[2:] - want[2:]).max() < 0.01 and increment(x, y, None, ok).n == 6
    assert np.allclose(increment(x, y, None, ok).t, y[ok].mean(0) - x[ok].mean(0))
    # a point missing in either frame is dropped; weights act
    assert increment(x, y, None, (np.r_[False, np.ones(7, bool)], ok)).n == 5
    y2 = y.copy()
    y2[0] += 1.0
    w = np.ones(8)
    w[0] = 1e-9
    assert np.abs(increment(x, y2, w).vector() - want).max() < 0.02


def test_increment_falls_back_to_pan():
    x = RNG.normal(size=(5, 2)) * 0.3
    one = increment(x[:1], x[:1] + [0.1, 0.2])
    assert not one.full and np.allclose(one.t, [0.1, 0.2]) and one.theta == 0 and one.log_s == 0
    tight = increment(x[:1] + [[0, 0], [1e-4, 0]], x[:1] + [[0.1, 0], [0.1001, 0]])
    assert not tight.full and np.isclose(tight.t[0], 0.1)
    assert increment(x, x, None, np.zeros(5, bool)).n == 0


def glide_distance(gamma, v0=1.0, dt=1 / 60, T=10.0):
    s = PaperState(gamma=gamma, kappa=4.0)
    s.step(dt, [v0, 0, 0, 0])  # a flick: one frame of hand rate v0
    q0 = s.q[0]
    for _ in range(int(T / dt)):
        s.step(dt)
    return s.q[0] - q0


def test_flick_glide_distance_falls_with_damping_like_m_v_over_gamma():
    d2, d4, d8 = (glide_distance(g) for g in (2.0, 4.0, 8.0))
    assert d2 > d4 > d8 > 0
    assert all(np.isclose(d, 4.0 * (1 / 60) / (g * (1 + g / 60)), rtol=1e-3) for d, g in ((d2, 2.0), (d4, 4.0), (d8, 8.0)))
    s = PaperState(k=3.0)  # with a spring the paper returns to rest
    s.step(1 / 30, [1, 0, 0, 0])
    for _ in range(600):
        s.step(1 / 30)
    assert abs(s.q[0]) < 1e-3


def test_tracker_follows_the_hand_and_the_clutch_ignores_it():
    x = RNG.normal(size=(6, 2)) * 0.2
    tr, free = PaperTracker(), PaperTracker()
    for k in range(120):
        xk = x + [0.01 * k, 0.0]  # 0.3 per second at 30 fps
        tr.update(k / 30, xk)
        free.update(k / 30, xk, pointer_gain=0.0)
    assert np.allclose(free.state.q, 0.0) and np.allclose(free.state.v, 0.0)
    assert 0.8 * 0.3 < tr.state.v[0] <= 0.3 + 1e-9  # kappa = gamma: the steady paper speed is the hand speed
    assert abs(tr.state.v[1]) < 1e-9
    before = tr.state.q[0]
    for k in range(120, 140):  # the hand disappears: the paper keeps gliding
        tr.update(k / 30, x, ok=np.zeros(6, bool))
    assert tr.state.q[0] > before


def test_clutch_brake_gains_and_coast():
    cb = ClutchBrake()
    g, b = cb.step(1.0, FistState(True, False))
    assert g == 0.0 and b == 0.0
    s = PaperState()
    s.step(1 / 30, [1, 0, 0, 0])
    Q, V = coast(s, 30, 1 / 30)
    Qb, _ = coast(s, 30, 1 / 30, brake_gain=1.0)
    assert Qb[-1, 0] < Q[-1, 0]
    c = s.copy()
    for k in range(30):
        c.step(1 / 30)
    assert np.allclose(c.q, Q[-1]) and np.allclose(c.v, V[-1]) and np.allclose(s.q, s.q.copy())


def swipe(n=40, amp=0.4, phase=1.0, noise=0.0):
    u = np.linspace(0, 1, n) ** phase
    Q = np.zeros((n, 4))
    Q[:, 0] = amp * u
    return Q + RNG.normal(size=Q.shape) * noise


def test_matcher_identifies_a_repeated_swipe_and_stores_json(tmp_path):
    store = GestureStore()
    store.add("swipe-right", np.arange(40) / 30, swipe())
    store.add("swipe-up", np.arange(40) / 30, swipe()[:, [1, 0, 2, 3]])
    rot = np.zeros((40, 4))
    rot[:, 3] = np.linspace(0, 1.0, 40)
    store.add("twist", np.arange(40) / 30, rot)
    store.save(tmp_path / "g.json")
    store = GestureStore.load(tmp_path / "g.json")
    assert store.names == ["swipe-right", "swipe-up", "twist"]
    q = swipe(n=55, phase=1.6, noise=0.01) + [0.3, 0.2, 0.0, 0.0]  # slower, eased, elsewhere
    ranked = match(q, store)
    assert ranked[0][0] == "swipe-right" and ranked[0][1] < 0.3 * ranked[1][1]
    assert match(rot[::2] * 0.9, store)[0][0] == "twist"
    assert dtw(swipe(), swipe()) == 0.0
