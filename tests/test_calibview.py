"""WP7.25 camera-selection view: geometry helpers, the toggle/easing state and one headless render (no frames, no hardware)."""

import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from kineticcomputing.interface import calibview as cv


def devs(n=3):
    return [NS(index=2 * i, tag=f"{2 * i}:{'IR' if i == 1 else 'RGB'}", name=f"cam{i}") for i in range(n)]


def test_layouts_are_distinct_and_frustum_points_at_target():
    for kind in cv.LAYOUTS:
        p = cv.placeholder_layout(kind, 5)
        assert p.shape == (5, 3) and np.min(np.linalg.norm(p[:, None] - p[None], axis=2) + np.eye(5) * 9) > 0.3
    sphere = cv.placeholder_layout("sphere", 6)
    assert np.allclose(np.linalg.norm(sphere, axis=1), 1.5)
    pos = np.array([1.0, 0.5, -1.5])
    R = cv.look_at(pos)
    assert np.allclose(R @ R.T, np.eye(3)) and np.allclose(R[2], -pos / np.linalg.norm(pos))
    seg = cv.frustum_segments(pos, R)
    far = seg[:4, 1].mean(0)
    assert np.linalg.norm(far - pos) > 0.4 and np.dot(far - pos, -pos) > 0  # the far plane lies toward the origin


def test_toggle_starts_calibration_and_frustum_moves_to_estimate(tmp_path):
    sel = cv.CameraSelect(devs(), cal_dir=str(tmp_path))
    before = sel.targets()["0:RGB"][0].copy()
    sel.toggle(0)
    assert sel.on == ["0:RGB"] and sel.chosen() == [0]
    for _ in range(80):  # updates arrive: the fake settles on its true pose
        sel.cal.update(0.0, {"0:RGB": (np.zeros((21, 2)), np.ones(21, bool))})
    for _ in range(200):
        tg = sel.step(0.05)
    est = tg["0:RGB"][0]
    assert not np.allclose(est, before) and np.allclose(sel.shown["0:RGB"][0], est, atol=1e-2)
    assert sel.rows(tg)[0][1] == "agree" and sel.rows(tg)[1][1] == "off"
    sel.toggle(0)
    assert sel.chosen() == []


def test_failed_open_keeps_camera_off_and_says_why(tmp_path):
    sel = cv.CameraSelect(devs(), cal_dir=str(tmp_path), on_toggle=lambda d, on: "cannot open (busy)" if on else "")
    sel.toggle(1)
    assert sel.on == [] and "busy" in sel.message


def test_renders_headless_and_enter_returns_choice(tmp_path):
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame as pg

    pg.init()
    surf = pg.Surface((900, 600))
    sel = cv.CameraSelect(devs(), cal_dir=str(tmp_path))
    sel.toggle(0)
    sel.step(0.1)
    cv.draw(pg, surf, sel, pg.font.Font(None, 20))
    arr = pg.surfarray.array3d(surf)
    assert (arr != np.array(cv.T.BG)).any(axis=2).sum() > 500  # frustums, grid and text are on screen
    assert cv.run_camera_select(devs(), frames=3, cal_dir=str(tmp_path)) == []  # nothing toggled: empty choice after the capped loop


def test_saved_calibrations_list_match_load_fresh_and_autosave(tmp_path):
    sel = cv.CameraSelect(devs(), cal_dir=str(tmp_path))
    assert sel.saved == []
    sel.toggle(0)
    sel.toggle(1)
    for _ in range(30):
        sel.cal.update(0.0, {t: (np.zeros((21, 2)), np.ones(21, bool)) for t in sel.on})
    assert "saved" in sel.save_now() and len(sel.saved) == 1
    (tmp_path / "other.json").write_text('{"cameras": ["9:RGB"], "verdict": "agree", "saved_at": 1}')
    (tmp_path / "bad.json").write_text("{")
    sel.refresh_saved()
    byname = {Path(s["path"]).name: s for s in sel.saved}
    assert byname["other.json"]["match"] is False and byname["bad.json"]["verdict"] == "unreadable"
    mine = next(s for n, s in byname.items() if n not in ("other.json", "bad.json"))
    assert mine["match"] and mine["cameras"] == ["0:RGB", "2:IR"]
    sel.start_fresh()
    assert sel.on == [] and sel.chosen() == []
    sel.pick = sel.saved.index(mine)
    assert "loaded" in sel.load_picked() and sel.on == ["0:RGB", "2:IR"]
    sel.pick = sel.saved.index(byname["other.json"])
    assert "does not fit" in sel.load_picked()
    sel.cal.drift_check = lambda: "camera 2:IR moved 8 deg"
    assert "moved" in sel.drift()


def test_exit_autosaves_toggled_calibration(tmp_path):
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame as pg

    pg.init()
    pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_1))
    pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_RETURN))
    assert cv.run_camera_select(devs(), frames=5, cal_dir=str(tmp_path)) == [0]
    assert len(list(tmp_path.glob("*.json"))) == 1
