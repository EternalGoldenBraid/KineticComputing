"""Planar cell mode (WP7.19): wells at depth 0 change nothing, p(cell) is a distribution, the cue is a cell."""

import json

import pytest

import numpy as np

from kineticcomputing.interface import trials as TR
from kineticcomputing.interface.hexgrid import Cells, parse_labels
from kineticcomputing.interface.physics import Sphere


def test_depth_zero_leaves_the_passive_trajectory_identical_and_depth_pulls_to_a_centre():
    def run(cells):
        sp, out = Sphere(), []
        sp.r, sp.v = np.array([0.1, 0.02, 0.0]), np.array([0.3, 0.1, 0.0])
        for _ in range(300):
            f = np.zeros(3) + cells.force(sp.r)
            f[2] = 0.0
            sp.step(f)
            out.append(sp.r.copy())
        return np.array(out)

    base = np.array([[0.1, 0.02, 0.0]])
    assert np.array_equal(run(Cells(depth=0.0)), run(Cells(depth=0.0, w=0.2)))
    c = Cells(depth=1.0)
    f = c.force(np.array([0.05, 0.0, 0.0]))
    assert f[0] < 0 and f[2] == 0  # pulled back toward the centre of cell 0 at the origin
    assert not Cells().force(base[0]).any()


def test_cell_probabilities_sum_to_one_and_peak_at_the_mean_cell():
    c = Cells()
    for mean, cov in (([0.0, 0.0, 0.0], None), ([0.5, -0.2, 0.0], np.diag([0.01, 0.03])), ([3.0, 3.0, 0.0], None)):  # last one is far outside
        p = c.probs(np.array([mean]), cov)
        assert p.shape == (37,) and abs(p.sum() - 1.0) < 1e-9
    p = c.probs(np.array([c.lat.centres[10].tolist() + [0.0]]))
    assert int(np.argmax(p)) == 10 and c.top(p)[0][0] == 10


def test_labels_default_and_custom():
    assert parse_labels(None)[:3] == ("A", "B", "C") and parse_labels(None)[26] == "SPC" and len(parse_labels(None)) == 37
    assert parse_labels("a,b,SPC", 4) == ("a", "b", "SPC", "") and parse_labels("xyz", 2) == ("x", "y")


def test_trial_cue_is_a_cell_acquired_by_staying_inside_it():
    c = Cells()
    loop = TR.TrialLoop(n=1, rest=0.1, hold=0.2, timeout=5)
    loop.cells = c
    loop.start(0.0)
    r, t, ev = np.zeros(3), 0.0, None
    while loop.state != "cue_on":
        loop.step(t, r)
        t += 1 / 30
    assert loop.cue_cell is not None and loop.cue[2] == 0 and np.allclose(loop.cue[:2], c.lat.centres[loop.cue_cell])
    near = c.lat.centres[loop.cue_cell] + 0.5 * c.lat.a / 2 * np.array([1.0, 0.0])  # inside the cell, outside cue_radius of the centre
    assert c.cell_of(near) == loop.cue_cell
    outcome = None
    while outcome is None and t < 4:
        ev = loop.step(t, np.append(near, 0.0))
        outcome = ev if ev in ("acquired", "timeout") else None
        t += 1 / 30
    assert loop.results and loop.results[-1]["outcome"] == "acquired"


def test_headless_plane_run_keeps_z_zero_and_logs_cells(tmp_path, monkeypatch):
    from kineticcomputing.interface.app import main

    monkeypatch.chdir(tmp_path)
    main(["--headless", "--preset", "avatar", "--trials", "1", "--seconds", "4", "--cells", "both", "--shots", "3", "--wind-log", "w", "--trial-name", "c", "--out", str(tmp_path / "o")])
    lines = [json.loads(x) for x in next((tmp_path / "data/trials").glob("*c.jsonl")).read_text().splitlines()]
    assert lines and all(rec["r"][2] == 0 and rec["v"][2] == 0 for rec in lines)
    assert all({"cue_cell", "sphere_cell"} <= set(rec) for rec in lines) and any("p_top3" in rec for rec in lines)
    wl = [json.loads(x) for x in (tmp_path / "data/wind/w.jsonl").read_text().splitlines()]
    assert wl and "sphere_cell" in wl[-1] and wl[-1]["r"][2] == 0


def test_cue_colour_is_a_named_berry_distinct_from_error_amber_and_sage():
    from kineticcomputing.interface import theme as T

    assert T.contrast(T.BERRY, T.BG) >= 4.5 and T.contrast(T.BERRY, T.PANEL) >= 4.5
    assert len({T.BERRY, T.CLAY, T.ACCENT, T.SAGE}) == 4
    assert T.BERRY not in T.SLOTS  # a person slot never takes the cue's colour


def test_pointer_view_lives_in_the_sphere_plane_and_is_nearest_first():
    pg = pytest.importorskip("pygame")
    from kineticcomputing.interface.controlmode import Flux
    from kineticcomputing.interface.planeview import PlaneCamera, draw_pointers, pointers

    fx = Flux()
    X = np.zeros((1, 2, 3))
    X[0, 0, 0], X[0, 1] = 0.5, (0.1, 0.2, 0.0)
    for t in (0.0, 0.1):
        fx.observe(X + t * 0.1, np.ones((1, 2)), t, mirror=True)
    p = pointers(fx.nodes, fx.nodes_ok, np.array([0.0, 0.0, 0.0]))
    assert p.shape == (2, 2) and np.linalg.norm(p[0]) <= np.linalg.norm(p[1])  # nearest the sphere first
    assert fx.nodes[0, 0, 0] < 0  # mirrored, exactly as the substrate is driven
    assert len(pointers(None, None, np.zeros(3))) == 0
    surf = pg.Surface((400, 300))
    pg.font.init()
    before = pg.image.tobytes(surf, "RGB")
    draw_pointers(pg, surf, PlaneCamera((400, 300)), fx.nodes, fx.nodes_ok, 0.4, np.array([0.3, 0.0, 0.0]), pg.font.Font(None, 16))
    assert pg.image.tobytes(surf, "RGB") != before
