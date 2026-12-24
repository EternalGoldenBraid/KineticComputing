import numpy as np

from kineticcomputing.interface.controlmode import Flux
from kineticcomputing.interface.devpanel import TrackingGate

FPS = 30.0


def run(hits, fps=FPS):
    """Feed a node moving at constant speed to a Flux through `hits` (one bool per frame); returns the drive size and the gate state per frame."""
    fx, gate, out = Flux(), TrackingGate(), []
    for k, hit in enumerate(hits):
        t = k / fps
        X = np.zeros((1, 3, 3))
        X[0, :, 0] = 0.3 * t + np.array([0.0, 0.1, 0.2])
        fx.observe(X, np.full((1, 3), 1.0 if hit else 0.0), t)
        fx.step(1 / fps)
        out.append((float(np.abs(fx.drive).max()), gate.update(t, hit, fx.lost_after)))
    return out


def test_alternating_hits_never_show_the_banner_and_keep_the_drive_steady():
    for fps in (20.0, 30.0):
        out = run([k % 2 == 0 for k in range(int(3 * fps))], fps)[int(fps):]
        assert not any(lost for _, lost in out)
        d = np.array([d for d, _ in out])
        assert d.min() > 0.5 * d.max()  # no zero flicker on the missed frames


def test_a_real_dropout_shows_the_banner_after_lost_after_and_clears_after_found_after():
    hits = [True] * 30 + [False] * 30 + [True] * 30
    out = run(hits)
    first = next(k for k, (_, lost) in enumerate(out) if lost)
    assert abs((first - 30) / FPS - 0.4) < 1.5 / FPS
    assert out[59][1] and not out[30][1]
    back = next(k for k in range(60, 90) if not out[k][1])
    assert 0.1 < (back - 60) / FPS < 0.25
    assert out[59][0] < 1e-9  # past lost_after the drive is dropped as before
