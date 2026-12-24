import numpy as np

from kineticcomputing.interface.cell_eval import cell_probabilities
from kineticcomputing.interface.cell_sim import Lattice, run_session, save
from kineticcomputing.interface.trace_gen import load_obs
from kineticcomputing.interface.wind_eval import DriveAR, run_causal


def test_lattice_force_pulls_to_centre_and_vanishes_when_off():
    lat = Lattice(depth=0.1)
    c = lat.centres[5]
    f = lat.force(c + np.array([0.02, 0.0]))
    assert f[0] < 0 and abs(f[1]) < abs(f[0])
    assert not Lattice(depth=0.0).force(c).any()


def test_cell_probabilities_normalised_and_peak_at_mean():
    lat = Lattice()
    c = lat.centres[10]
    p = cell_probabilities(lat, c[None] + 0.01, np.array([0.05]))
    assert abs(p.sum() - 1) < 1e-9 and p.argmax() == 10


def test_session_deterministic_label_free_and_causal(tmp_path):
    lat = Lattice(depth=0.05)
    a, la = run_session("spell", lat, 1, 2)
    b, lb = run_session("spell", lat, 1, 2)
    assert la["obs_sha256"] == lb["obs_sha256"] and la["events"]
    save(a, la, tmp_path / "x")
    assert set(load_obs(tmp_path / "x")) == {"t", "F", "P", "r", "v"}  # no cue cell or labels
    fl, i = la["flux"], 20
    cut = {k: v[: i + 1 + 30].copy() for k, v in a.items()}
    other = {k: v.copy() for k, v in cut.items()}
    rng = np.random.default_rng(0)
    for k in ("F", "P", "r", "v"):
        other[k][i + 1 :] = rng.normal(size=other[k][i + 1 :].shape)
    logs = [run_causal(o, DriveAR(**fl), fl, t_from=i, extra=lat.force) for o in (cut, other)]
    assert np.array_equal(logs[0].path[0], logs[1].path[0])


def test_cell_probabilities_agree_with_hexcell():
    from kineticcomputing.interface import hexcell as hc

    m, s = np.array([0.1, -0.05]), 0.06
    a = hc.cell_probabilities(hc.HexLattice(a=0.25), m, np.eye(2) * s**2)
    b = cell_probabilities(Lattice(a=0.25), m[None], np.array([s]))[0]
    assert np.abs(a - b).max() < 0.05


def test_pointer_user_deterministic_and_reach_matters():
    from kineticcomputing.interface.cell_user import run_gust_session
    from kineticcomputing.interface.gust import gust_force

    lat = Lattice()
    a, _ = run_gust_session("reach", lat, 2, 2, 0.3, drive="direct")
    b, _ = run_gust_session("reach", lat, 2, 2, 0.3, drive="direct")
    assert all(np.array_equal(a[k], b[k]) for k in a) and set(a) == {"t", "r", "v", "p", "u"}
    u = np.array([1.0, 0.0])
    near = gust_force(np.zeros(2), np.array([0.1, 0.0]), u, 0.3)
    far = gust_force(np.zeros(2), np.array([0.9, 0.0]), u, 0.3)
    assert near[0] > 10 * far[0]
