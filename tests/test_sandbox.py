import numpy as np

from kineticcomputing.interface.physics import Sphere, Trial, UniformField, WellField, numeric_gradient_force
from kineticcomputing.interface.sandbox import SyntheticInput


def test_terminal_velocity_matches_force_over_drag():
    s = Sphere(gamma=2.0, max_speed=10)
    for _ in range(1200):
        s.step(np.array([0.5, 0, 0]))
        s.r[:] = 0  # stay clear of the walls; velocity dynamics do not depend on position
    assert abs(s.v[0] - 0.5 / 2.0) < 1e-3


def test_walls_contain_and_damp():
    s = Sphere(restitution=0.5)
    s.reset([0.9, 0, 0])
    s.v = np.array([2.0, 0, 0])
    for _ in range(600):
        s.step(np.zeros(3))
        assert np.all(np.abs(s.r) <= 1 - s.radius + 1e-12)


def test_well_force_is_minus_gradient_of_potential():
    f = WellField(centre=np.array([0.1, -0.2, 0.3]), k=3.0)
    r = np.array([0.4, 0.5, -0.6])
    U = lambda p: 0.5 * f.k * np.sum((p - f.centre) ** 2)
    assert np.allclose(f.force(r, 0), numeric_gradient_force(U, r), atol=1e-6)


def test_synthetic_input_acquires_target_and_is_deterministic():
    def run():
        s, f = Sphere(), UniformField()
        tr = Trial(target=np.array([0.5, -0.4, 0.3]))
        tr.begin(s)
        inp = SyntheticInput()
        while not tr.done:
            s.step(inp.sample(s, tr, s.t) + f.force(s.r, s.t))
            tr.update(s)
        return tr.result

    a, b = run(), run()
    assert a["success"] and a == b
