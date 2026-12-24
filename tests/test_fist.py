import numpy as np
import pytest

from kineticcomputing.interface.fist import ClutchBrake, Fist, FistState, FistTracker, curl, person_hand
from kineticcomputing.interface.gust import gust_force
from kineticcomputing.interface.hexcell import HexLattice
from kineticcomputing.interface.physics import Sphere


def hand(closed: float, scale: float = 1.0, noise: float = 0.0, seed: int = 0, dim: int = 3):
    """Synthetic landmarks: wrist at 0, MCPs at 1 along fanned directions, tips at 2 (open) to 0.7 (closed), folded back."""
    lm = np.zeros((21, 3))
    for f, ang in enumerate((-0.3, -0.1, 0.1, 0.3)):
        d = np.array([np.sin(ang), np.cos(ang), 0.0])
        lm[5 + 4 * f] = d
        lm[8 + 4 * f] = d * (2.0 - 1.3 * closed) + np.array([0, 0, 0.3 * closed])
    lm += np.random.default_rng(seed).normal(0, noise, lm.shape)
    return (lm * scale)[:, :dim]


def test_curl_open_closed_and_scale_free():
    assert curl(hand(0.0)) == pytest.approx(0.0, abs=1e-6)
    assert curl(hand(1.0)) > 0.9
    assert curl(hand(1.0, scale=0.05)) == pytest.approx(curl(hand(1.0)))
    assert curl(hand(1.0, dim=2)) > 0.9
    assert curl(hand(1.0, noise=0.03)) > 0.7 > curl(hand(0.0, noise=0.03))


def test_handedness_convention():
    assert person_hand("Left", mirrored=True) == "Left" and person_hand("Left", mirrored=False) == "Right"
    assert person_hand("", True) == ""
    tr = FistTracker(debounce=0.0)
    s = tr.update(0.0, [("Left", hand(1.0))], mirrored=True)
    assert s == FistState(left=True, right=False)
    tr = FistTracker(debounce=0.0)
    assert tr.update(0.0, [("Left", hand(1.0))], mirrored=False) == FistState(left=False, right=True)


def test_hysteresis_and_debounce():
    f = Fist(on=0.7, off=0.4, debounce=0.1)
    assert not f.update(0.0, 0.8) and not f.update(0.05, 0.8)
    assert f.update(0.11, 0.8)
    assert f.update(0.2, 0.55) and f.update(0.3, 0.45)  # between thresholds: stays
    assert f.update(0.4, 0.3) and not f.update(0.51, 0.3)
    assert not f.update(0.6, None) and not f.state


def test_chattering_around_threshold_does_not_toggle():
    f = Fist(on=0.7, off=0.4, debounce=0.08)
    rng = np.random.default_rng(0)
    states = [f.update(k / 30, 0.7 + rng.normal(0, 0.06)) for k in range(300)]
    flips = int(np.sum(np.diff(states)))
    plain = np.diff(rng.normal(0.7, 0.06, 300) > 0.7).astype(bool).sum()
    assert flips <= 2 < plain
    f = Fist(on=0.7, off=0.4, debounce=0.08)
    assert not any(f.update(k / 30, 0.5 + 0.04 * (-1) ** k) for k in range(100))


def test_wrong_hand_and_unseen():
    tr = FistTracker(debounce=0.0, mirrored=True)
    s = tr.update(0.0, [("Right", hand(1.0)), ("Left", hand(0.0))])
    assert s == FistState(left=False, right=True)
    assert tr.update(0.1, []) == FistState()


def test_clutch_fades_and_brake_adds_damping():
    cb = ClutchBrake(fade=0.1, brake_fade=0.0, gamma_brake=6.0)
    gains = [cb.step(1 / 60, FistState(left=True))[0] for _ in range(8)]
    assert gains[0] == pytest.approx(1 - 1 / 6) and gains[-1] == 0.0 and np.all(np.diff(gains) <= 0)
    assert cb.step(1 / 60, FistState(left=False))[0] == pytest.approx(1 / 6)
    assert cb.step(1 / 60, FistState(right=True))[1] == 1.0
    a, b = Sphere(), Sphere()
    a.v[:], b.v[:] = [0.8, 0, 0], [0.8, 0, 0]
    for _ in range(240):
        a.step(np.zeros(3))
        b.step(cb.force(np.zeros(3), b.v, np.zeros(3), 1.0, 1.0))
    assert np.linalg.norm(b.v) < np.linalg.norm(a.v) / 20


def test_no_fist_path_is_bit_identical():
    L = HexLattice(depth=0.0)
    cb = ClutchBrake()
    a, b = Sphere(), Sphere()
    p, u = np.array([0.1, 0.0]), np.array([0.5, 0.2])
    for _ in range(200):
        pg, bg = cb.step(1 / 120, FistState())
        assert (pg, bg) == (1.0, 0.0)
        g = gust_force(a.r, p, u, 0.4, gain=3.0)
        a.step(g)
        b.step(cb.force(L.force(b.r), b.v, gust_force(b.r, p, u, 0.4, gain=3.0), pg, bg))
    assert np.array_equal(a.r, b.r) and np.array_equal(a.v, b.v)
