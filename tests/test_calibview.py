"""WP7.25 camera-selection view: geometry helpers, the toggle/easing state and one headless render (no frames, no hardware)."""

import json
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


def test_cairn_adapter_converges_to_true_pose_in_the_view():
    from kineticcomputing.interface import camgeom as cg

    d = devs(2)
    cal = cv.CairnCalibrator(d)
    sel = cv.CameraSelect(d, cal, cal_dir="/nonexistent")
    sel.toggle(0)
    sel.toggle(1)
    # a hand-sized rigid point cloud seen by camera 0 (the reference) and camera 1, 0.3 m to the side and turned 10 degrees
    rng = np.random.default_rng(1)
    K = cg.intrinsics(640, 480)
    R = np.array([[np.cos(.17), 0, np.sin(.17)], [0, 1, 0], [-np.sin(.17), 0, np.cos(.17)]])
    p0, p1 = cg.CameraPose(np.eye(3), np.zeros(3), K), cg.CameraPose(R, np.array([-0.3, 0, 0.02]), K)
    for _ in range(40):
        X = rng.normal(0, 0.06, (21, 3)) * [1, 1, 2] + [rng.uniform(-.2, .2), rng.uniform(-.1, .1), rng.uniform(.4, .8)]
        sel.cal.update(0.0, {"0:RGB": (p0.project(X) / [640, 480], np.ones(21, bool)), "2:IR": (p1.project(X) / [640, 480], np.ones(21, bool))})
    tg = sel.step(0.1)
    st = sel.cal.state()
    assert st["0:RGB"]["verdict"] == "reference" and st["2:IR"]["verdict"] in ("agree", "disagree", "calibrating")
    est = cv.pose_of(st["2:IR"])[0]
    assert np.allclose(est / np.linalg.norm(est), p1.centre / np.linalg.norm(p1.centre), atol=0.15)  # baseline direction, scale is free
    assert tg["2:IR"][2]["n_matches"] > 5


def _calibrated_pair(tmp_path):
    from kineticcomputing.interface import camgeom as cg

    d = devs(2)
    cal = cv.CairnCalibrator(d)
    sel = cv.CameraSelect(d, cal, cal_dir=str(tmp_path))
    sel.toggle(0)
    sel.toggle(1)
    rng = np.random.default_rng(1)
    K = cg.intrinsics(640, 480)
    R = np.array([[np.cos(.17), 0, np.sin(.17)], [0, 1, 0], [-np.sin(.17), 0, np.cos(.17)]])
    p0, p1 = cg.CameraPose(np.eye(3), np.zeros(3), K), cg.CameraPose(R, np.array([-0.3, 0, 0.02]), K)
    for _ in range(40):
        X = rng.normal(0, 0.06, (21, 3)) * [1, 1, 2] + [rng.uniform(-.2, .2), rng.uniform(-.1, .1), rng.uniform(.4, .8)]
        sel.cal.update(0.0, {d[0].tag: (p0.project(X) / [640, 480], np.ones(21, bool)), d[1].tag: (p1.project(X) / [640, 480], np.ones(21, bool))})
    return d, sel


def test_save_load_roundtrip_between_screen_adapter_and_app_loader(tmp_path):
    from kineticcomputing.interface.calib3d import load_fuser3d

    d, sel = _calibrated_pair(tmp_path)
    msg = sel.save_now()
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1 and msg.startswith("saved") and "x480" in files[0].name  # <identities>-<date>.json
    doc = json.loads(files[0].read_text())
    assert {v["identity"]["label"] for v in doc["cameras"].values()} == {x.name for x in d} and all(v["identity"]["index"] is not None for v in doc["cameras"].values())
    # the app's loader accepts what the screen writes
    fuser, sizes, text = load_fuser3d(files[0], d)
    assert fuser is not None, text
    assert sizes[d[1].tag] == (640.0, 480.0)
    # a fresh screen lists it as matching, loads it (cameras on, poses kept) and carries on from there
    cal2 = cv.CairnCalibrator(d)
    sel2 = cv.CameraSelect(d, cal2, cal_dir=str(tmp_path))
    assert sel2.saved[0]["match"] and sel2.saved[0]["cameras"] and sel2.saved[0]["verdict"] != "-"
    sel2.load_picked()
    assert sel2.on == [x.tag for x in d] and cal2.on == sel2.on
    a, b = sel.cal.state(), cal2.state()
    assert np.allclose(cv.pose_of(a[d[1].tag])[0], cv.pose_of(b[d[1].tag])[0], atol=1e-6)
    assert cal2.drift_check() in ("ok", "moved?")


def test_load_refuses_other_devices(tmp_path):
    d, sel = _calibrated_pair(tmp_path)
    sel.save_now()
    other = [NS(index=x.index, tag=x.tag, name="Other camera") for x in d]
    sel2 = cv.CameraSelect(other, cv.CairnCalibrator(other), cal_dir=str(tmp_path))
    assert not sel2.saved[0]["match"]


def test_live_feed_skips_two_hand_frames_for_calibration_but_keeps_sync():
    class _Cal:
        def __init__(self):
            self.calls = []
        def update(self, t, obs):
            self.calls.append((t, obs))

    class _Sync:
        def __init__(self):
            self.counts = []
        def feed_hands(self, tag, t, imgs):
            self.counts.append((tag, len(imgs)))

    class _Worker:
        def __init__(self):
            self.seq, self.t, self.hands = 0, 0.0, []
        def latest(self):
            return self.seq, self.t, self.hands
        def close(self):
            pass

    h = lambda: NS(lm=np.zeros((21, 3)), img=np.full((21, 2), 0.5), score=0.9, latency_ms=1.0)
    cal, sync = _Cal(), _Sync()
    feed = cv.LiveFeed(cal)
    feed.syncrun = sync
    w0, w1 = _Worker(), _Worker()
    feed.workers = {"0:RGB": w0, "4:RGB": w1}

    # Frame with 2 hands in camera 0: skipped for calibration, still passed to syncrun
    w0.seq, w0.t, w0.hands = 1, 0.01, [h(), h()]
    w1.seq, w1.t, w1.hands = 1, 0.01, [h()]
    feed.pump(0.01)
    assert "0:RGB" in feed.two_hands
    assert ("0:RGB", 2) in sync.counts
    assert all("0:RGB" not in obs for _, obs in cal.calls)

    # Frame with 1 hand in both cameras: flag clears and both observations reach calibrator
    w0.seq, w0.t, w0.hands = 2, 0.10, [h()]
    w1.seq, w1.t, w1.hands = 2, 0.10, [h()]
    feed.pump(0.10)
    assert not feed.two_hands
    assert any(set(obs) == {"0:RGB", "4:RGB"} for _, obs in cal.calls)


def test_live_feed_resolves_two_hands_temporally_for_calibration():
    """LiveFeed keeps undecided two-hand frames out of BA, then feeds paired instances once motion resolves them."""
    class _Cal:
        def __init__(self):
            self.calls = []
        def update(self, t, obs):
            self.calls.append((t, obs))

    class _Worker:
        def __init__(self):
            self.seq, self.t, self.hands = 0, 0.0, []
        def latest(self):
            return self.seq, self.t, self.hands
        def close(self):
            pass

    rng = np.random.default_rng(21)
    b0_a = np.array([0.25, 0.50]) + rng.normal(0.0, 0.03, (21, 2))
    b1_a = np.array([0.75, 0.50]) + rng.normal(0.0, 0.03, (21, 2))
    b0_b = np.array([0.72, 0.48]) + rng.normal(0.0, 0.03, (21, 2))
    b1_b = np.array([0.28, 0.52]) + rng.normal(0.0, 0.03, (21, 2))
    mk = lambda pts: NS(lm=np.zeros((21, 3)), img=pts, score=0.95, latency_ms=1.0)

    cal = _Cal()
    feed = cv.LiveFeed(cal)
    w0, w1 = _Worker(), _Worker()
    feed.workers = {"0:RGB": w0, "4:RGB": w1}

    for k in range(25):
        t = (k + 1) / 30.0
        m = np.array([0.08 * np.sin(2.0 * np.pi * 1.5 * t), 0.05 * np.cos(2.0 * np.pi * 1.5 * t)])
        w0.seq, w0.t, w0.hands = k + 1, t, [mk(b0_a + m), mk(b1_a)]
        # Reversed order in camera 4
        w1.seq, w1.t, w1.hands = k + 1, t, [mk(b1_b), mk(b0_b + 0.7 * m)]
        feed.pump(t)

    assert "paired" in feed.pair_status
    assert len(cal.calls) > 0
    assert all(set(obs) == {"0:RGB", "4:RGB"} for _, obs in cal.calls)


def test_live_feed_background_matches_and_blank_wall_fallback():
    """LiveFeed extracts background matches at ~1 Hz, feeds CairnCalibrator, and reports fallback cleanly on blank frames."""
    from kineticcomputing.interface import camgeom as cg

    d = devs(2)
    cal = cv.CairnCalibrator(d)
    cal.add(d[0].tag)
    cal.add(d[1].tag)

    class _Worker:
        def __init__(self, frame):
            self.seq, self.t, self.hands, self._frame = 0, 0.0, [], frame
        def latest(self):
            return self.seq, self.t, self.hands
        def latest_frame(self):
            return self._frame
        def close(self):
            pass

    # Blank uniform colour frame -> fallback=True, ok=False, zero exceptions
    blank = np.full((120, 160, 3), [120, 140, 160], dtype=np.uint8)
    feed = cv.LiveFeed(cal)
    feed.workers = {d[0].tag: _Worker(blank), d[1].tag: _Worker(blank)}
    feed.pump(1.0)
    st = feed.bg_state[d[1].tag]
    assert st["ok"] is False and st["fallback"] is True and st["n_inliers"] == 0 and st["reasons"]
    assert d[1].tag not in feed.bg_pts

    # Textured colour frames with slight perspective shift -> ok=True, fallback=False, matches added to calibrator
    rng = np.random.default_rng(99)
    tex = np.zeros((240, 320, 3), dtype=np.uint8)
    for _ in range(180):
        x, y = int(rng.integers(20, 300)), int(rng.integers(20, 220))
        r = int(rng.integers(3, 12))
        col = tuple(int(c) for c in rng.integers(30, 240, 3))
        tex[max(y - r, 0):min(y + r, 240), max(x - r, 0):min(x + r, 320)] = col
    tex_shifted = np.roll(tex, 10, axis=1)
    feed2 = cv.LiveFeed(cal)
    feed2.workers = {d[0].tag: _Worker(tex), d[1].tag: _Worker(tex_shifted)}
    feed2.pump(1.0)
    st2 = feed2.bg_state[d[1].tag]
    assert st2["ok"] is True and st2["fallback"] is False and st2["n_inliers"] >= 25
    assert len(cal.cal.bg_frames) > 0
    assert d[0].tag in feed2.bg_pts and d[1].tag in feed2.bg_pts
    assert len(feed2.bg_pts[d[0].tag]) >= 25 and len(feed2.bg_pts[d[1].tag]) >= 25


def test_live_feed_routes_non_hand_pose_graphs_into_online_calibrator():
    """LiveFeed ingests mp_pose33 and face10 from worker.latest_graphs() through UnifiedStream into OnlineCalibrator.update_track."""
    from kineticcomputing.interface.graph import FACE10, MP_POSE33

    d = devs(2)
    cal = cv.CairnCalibrator(d)
    cal.add(d[0].tag)
    cal.add(d[1].tag)

    rng = np.random.default_rng(7)
    pose_pts = rng.uniform(0.2, 0.8, (MP_POSE33.n, 2))
    face_pts = rng.uniform(0.3, 0.7, (FACE10.n, 2))

    class _GraphWorker:
        def __init__(self, shift):
            self.seq, self.shift = 0, shift
        def latest(self):
            self.seq += 1
            return self.seq, self.seq / 30.0, []
        def latest_graphs(self):
            return self.seq, self.seq / 30.0, {
                "mp_pose33": [(pose_pts + self.shift, np.ones(MP_POSE33.n, bool), 0.9)],
                "face10": [(face_pts + self.shift, np.ones(FACE10.n, bool), 0.95)],
            }
        def close(self):
            pass

    feed = cv.LiveFeed(cal)
    feed.workers = {d[0].tag: _GraphWorker(0.0), d[1].tag: _GraphWorker(0.02)}
    feed.pump(1.0)
    assert "mp_pose33" in cal.cal.skeletons and "face10" in cal.cal.skeletons
    assert any(fr.get("skel") == "mp_pose33" for fr in cal.cal.frames)
    assert any(fr.get("skel") == "face10" for fr in cal.cal.frames)
    assert len(feed._last_extra[d[0].tag]) == 2  # pose + face overlays on thumbnail



