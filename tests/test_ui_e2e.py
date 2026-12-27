"""WP7 UI end to end: the real start menu, camera screen and app driven by key events under SDL's dummy drivers (see interface/uidriver.py).

Synthetic capture backend by default (no frame is read or saved); KINETIC_REAL_CAMERAS=1 uses the real devices, state only.
Screenshots go to tmp_path (data/ui-shots when run by hand through `python -m kineticcomputing.interface.uidriver`)."""

import os
from pathlib import Path

import numpy as np

import pytest

from kineticcomputing.interface import app, uidriver
from kineticcomputing.interface.uidriver import UIDriver


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # data/calibration and data/kinetic_settings.json land here
    return UIDriver(os.environ.get("KINETIC_UI_SHOTS") or tmp_path / "shots")


def test_menu_lists_devices_from_the_real_probe_and_cycles_modes(ui):
    seen = {}

    def scenario(ui):
        yield 3
        seen["cams"] = [c.label for c in ui.menu.cams]
        ui.press("m"); yield 2
        seen["mode"] = ui.menu.mode
        ui.shot("menu")
        ui.press("space"); yield 2
        seen["picked"] = list(ui.menu.picked)

    ui.run(lambda: app.main([]), scenario)
    assert seen["cams"] == ["0 Integrated RGB (RGB)", "2 Integrated IR (IR, grey)", "4 Logitech C930e (RGB)"]  # the metadata node is skipped
    assert seen["mode"] == "plane" and seen["picked"] == [0]
    assert ui.shots[0].stat().st_size > 1000


def test_c_opens_the_camera_screen_without_crashing(ui):
    """Nicklas's crash: menu -> C -> AttributeError (cameras.Device has no .tag in CairnCalibrator)."""
    seen = {}

    def scenario(ui):
        yield 3
        ui.press("c")
        yield from ui.until(lambda: ui.screen == "camera_select", 60, "the camera screen")
        yield 2
        seen["state"] = ui.state()
        ui.shot("camera_select")
        ui.press("escape")
        yield from ui.until(lambda: ui.screen == "start_menu", 60, "back at the menu")

    ui.run(lambda: app.main([]), scenario)
    assert seen["state"]["screen"] == "camera_select"


def _launch_and_wait(ui, what):
    yield from ui.until(lambda: ui.screen == "app", 120, "the app")
    yield from ui.until(lambda: ui.hud, 300, "the HUD line")


def test_a_menu_cycles_modes_ticks_cameras_and_launches(ui):
    seen = {}

    def scenario(ui):
        yield 3
        ui.press("m"); ui.press("m"); yield 2
        seen["mode"] = ui.menu.mode  # sphere -> plane -> canvas
        ui.press("space"); ui.press("l"); ui.press("space"); yield 2
        seen["picked"] = list(ui.menu.picked)
        ui.press("return")
        yield from _launch_and_wait(ui, "app")
        yield 20
        seen["hud"] = ui.hud
        seen["shot"] = ui.shot("app_canvas")
        ui.quit()

    ui.run(lambda: app.main([]), scenario)
    assert seen["mode"] == "canvas" and seen["picked"] == [0, 2]
    assert "fusion: 2D (uncalibrated)" in seen["hud"] and "0:RGB" in seen["hud"] and "2:IR" in seen["hud"], seen["hud"]


def test_b_calibrate_save_and_launch_with_the_saved_calibration(ui, tmp_path):
    seen = {}

    def scenario(ui):
        yield 3
        ui.press("c")
        yield from ui.until(lambda: ui.screen == "camera_select", 60, "the camera screen")
        yield 3
        ui.press("1"); ui.press("2")
        yield from ui.until(lambda: ui.state()["camera_select"]["verdicts"].get("2:IR") == "agree", 900, "the IR camera to agree with the reference")
        seen["cal"] = ui.state()["camera_select"]
        ui.shot("calibrated")
        ui.press("s"); yield 3
        seen["saved"] = ui.select.message
        ui.press("return")  # use these cameras
        yield from ui.until(lambda: ui.screen == "start_menu", 60, "the menu again")
        seen["menu"] = ui.state()["menu"]
        ui.press("return")
        yield from ui.until(lambda: ui.screen == "app", 120, "the app")
        yield from ui.until(lambda: "3D (calibrated)" in ui.hud, 300, "the calibrated 3D fuser in the HUD")
        yield 30
        seen["hud"] = ui.hud
        ui.shot("app_fusion3d")
        ui.quit()

    ui.run(lambda: app.main([]), scenario)
    assert seen["saved"].startswith("saved ") and "calib-" in seen["saved"]
    assert seen["menu"]["picked"] == [0, 2] and seen["menu"]["calibration"].startswith("data/calibration/")
    assert "fusion: 3D (calibrated)" in seen["hud"], seen["hud"]


def test_c_canvas_gesture_rec_stop_play(ui):
    """x records, x stops (saved to data/gestures), z plays, and ':gesture list' goes through the command line."""
    seen = {}

    def scenario(ui):
        yield 3
        ui.press("m"); ui.press("m")
        ui.press("space"); ui.press("l"); ui.press("space"); ui.press("return")  # two cameras: the single-camera path opens the real detector
        yield from _launch_and_wait(ui, "canvas")
        yield 10
        ui.press("x")  # rec
        yield from ui.until(lambda: ui.canvas.rec is not None, 60, "recording")
        yield 45
        ui.press("x")  # stop: saved
        yield from ui.until(lambda: ui.canvas.rec is None and ui.canvas.store.names, 60, "the gesture saved")
        seen["names"] = list(ui.canvas.store.names)
        ui.press("z")  # play
        yield from ui.until(lambda: ui.canvas.play is not None, 60, "playback")
        ui.shot("canvas_play")
        ui.command("gesture list"); yield 3
        seen["list"] = ui.replies[-1][1]
        ui.quit()

    ui.run(lambda: app.main([]), scenario)
    assert seen["names"] == ["g1"] and "g1" in seen["list"], seen


def test_d_tui_flag_opens_the_panel_on_the_telemetry_port_and_serves_it(ui):
    import socket

    from kineticcomputing.interface.telemetry import PORT, TelemetryClient

    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", PORT)) == 0:
            pytest.skip(f"port {PORT} is in use (a Kinetic app is running); --tui uses the default telemetry port")
    seen = {}

    def scenario(ui):
        yield 3
        ui.press("t"); ui.press("return")
        yield from _launch_and_wait(ui, "tui")
        seen["port"] = ui.telemetry.port
        c = TelemetryClient(seen["port"])
        try:
            yield from ui.until(lambda: c.poll() is not None, 120, "telemetry")
            yield 10
            seen["telemetry"] = c.poll()["telemetry"]
            c.send("fusion")
            yield from ui.until(lambda: "fusion" in str(c.poll().get("reply", "")), 120, "the reply to the ':' command")
            seen["reply"] = c.poll()["reply"]
        finally:
            c.close()
        ui.quit()

    ui.run(lambda: app.main([]), scenario)
    assert ui.spawned == [seen["port"]] and seen["reply"].startswith("fusion view")
    assert seen["telemetry"]["source"] == "hand" and seen["telemetry"]["cams"][0]["fps"] > 0, seen["telemetry"]


def test_e_feed_thumbnails_show_per_camera_with_hide_and_mirror_keys(ui):
    from kineticcomputing.interface import calibview

    seen = {}

    def scenario(ui):
        yield 3
        ui.press("c")
        yield from ui.until(lambda: ui.screen == "camera_select", 60, "the camera screen")
        yield 3
        ui.press("1"); ui.press("2")
        yield 40
        seen["on"] = len(calibview.FEED_RECTS)
        ui.shot("feed_on")
        ui.press("m"); yield 5
        seen["mirror"] = ui.select.mirror
        ui.shot("feed_mirrored")
        ui.press("v"); yield 5
        seen["off"] = len(calibview.FEED_RECTS)
        seen["flag"] = ui.select.feed_on
        ui.press("escape")
        yield 5
        ui.quit()

    ui.run(lambda: app.main([]), scenario)
    assert seen["on"] == 2 and seen["mirror"] and seen["off"] == 0 and not seen["flag"]


def test_f_proof_panel_unprojection_uncertainty_baseline_and_bones(ui):
    seen = {}

    def scenario(ui):
        yield 3
        ui.press("c")
        yield from ui.until(lambda: ui.screen == "camera_select", 60, "the camera screen")
        yield 3
        ui.press("1"); ui.press("2")
        yield from ui.until(lambda: ui.state()["camera_select"]["verdicts"].get("2:IR") == "agree", 900, "the IR camera to agree")
        yield 30
        ui.press("t"); yield 3
        ui.press("b"); yield 2
        for ch in "2 0.06 0":
            ui.char(ch)
        yield 2
        seen["typing"] = ui.select.entering
        ui.press("return"); yield 40
        seen["baseline"] = ui.select.proof.baseline_in
        seen["unproj"] = dict(ui.select.proof.unproj_err)
        seen["depth"] = (ui.select.proof.unc.first_depth, ui.select.proof.unc.now())
        seen["bones"] = len(ui.select.proof.bones.hist)
        seen["reproj"] = {t: len(d) for t, d in ui.select.proof.reproj.data.items()}
        ui.shot("proof_both")
        ui.press("u"); yield 3
        ui.press("u"); yield 5
        seen["view"] = ui.select.proof.view
        ui.shot("proof_unprojection")
        ui.press("k"); yield 3
        seen["k"] = ui.select.message
        ui.press("escape")
        yield 5
        ui.quit()

    ui.run(lambda: app.main([]), scenario)
    assert seen["typing"] == "2 0.06 0" and seen["baseline"][1:] == (0.06, 0.0)
    assert seen["unproj"] and seen["bones"] > 5 and seen["view"] == "unprojection"
    assert set(seen["reproj"]) == {"0:RGB", "2:IR"} and min(seen["reproj"].values()) > 20  # the live reprojection plot has data per camera
    assert all(np.isfinite(seen["depth"])) and "not implemented" in seen["k"]


def test_g_clap_sync_z_applies_delays_shows_them_and_saves_them_with_the_calibration(ui, tmp_path):
    from kineticcomputing.interface import calibview

    class StubSync:  # the audio side is covered in test_syncrun; here the screen's flow and what it does with the result
        def __init__(self, cams, t0):
            self.n, self.cams, self.report = 0, cams, None

        def status(self): return "sync: clap 3 times"
        def feed_hands(self, *a): self.n += 1
        def ready(self): return self.n > 20
        def close(self): pass

        def finish(self):
            self.report = {"offset_s": {c.tag: 0.0 for c in self.cams}, "av_latency_s": {c.tag: (0.12 if c.index == 2 else 0.0) for c in self.cams}}
            return "sync done"

    seen = {}
    old = calibview.SYNC_FACTORY
    calibview.SYNC_FACTORY = StubSync
    uidriver.GeoWorker.LAG = {2: 0.12}

    def scenario(ui):
        yield 3
        ui.press("c")
        yield from ui.until(lambda: ui.screen == "camera_select", 60, "the camera screen")
        yield 3
        ui.press("z"); yield 2
        seen["one"] = ui.select.syncrun is None  # needs two cameras
        ui.press("1"); ui.press("2"); yield 30
        seen["before"] = ui.select.delays.text()
        ui.shot("sync_before")
        ui.press("z")
        yield from ui.until(lambda: ui.select.delays.active(), 200, "the sync to finish")
        yield 40
        seen["after"] = ui.select.delays.text()
        ui.shot("sync_after")
        ui.press("s"); yield 3
        seen["saved"] = ui.select.message
        ui.press("escape"); yield 5
        ui.quit()

    try:
        ui.run(lambda: app.main([]), scenario)
    finally:
        calibview.SYNC_FACTORY = old
        uidriver.GeoWorker.LAG = {}
    assert seen["one"] and seen["before"] == "unsynced"
    assert "+120 ms" in seen["after"] or "-120 ms" in seen["after"]
    assert list((tmp_path / "data" / "calibration").glob("**/*.sync")), seen["saved"]


def test_h_c_screen_flow_with_the_pose_graph_only(ui, tmp_path):
    """Pick cameras, Z sync, move the hand, verdict, S save, N fresh, Y load: no checkerboard, no baseline."""
    from kineticcomputing.interface import calibview

    class StubSync:
        def __init__(self, cams, t0):
            self.n, self.cams, self.report = 0, cams, None

        def status(self): return "sync: clap 3 times"
        def feed_hands(self, *a): self.n += 1
        def ready(self): return self.n > 20
        def close(self): pass

        def finish(self):
            self.report = {"offset_s": {c.tag: 0.0 for c in self.cams}, "av_latency_s": {c.tag: (0.12 if c.index == 2 else 0.0) for c in self.cams}}
            return "sync done"

    seen = {}
    old, calibview.SYNC_FACTORY = calibview.SYNC_FACTORY, StubSync
    uidriver.GeoWorker.LAG = {2: 0.12}

    def scenario(ui):
        yield 3
        ui.press("c")
        yield from ui.until(lambda: ui.screen == "camera_select", 60, "the camera screen")
        yield 3
        ui.press("1"); ui.press("2"); ui.press("3"); yield 5  # all three synthetic cameras (RGB, IR, external)
        yield 20
        sel = ui.select
        seen["why"] = [sel.why(r[0], sel.targets()) for r in sel.rows(sel.targets()) if r[1] == "calibrating"]
        ui.shot("flow_calibrating")
        ui.press("z")
        yield from ui.until(lambda: ui.select.delays.active(), 200, "the sync to finish")
        seen["delays"] = ui.select.delays.text()
        yield from ui.until(lambda: set(ui.state()["camera_select"]["verdicts"].values()) <= {"agree", "reference"} and len(ui.state()["camera_select"]["verdicts"]) == 3, 900, "all three cameras to agree")
        seen["verdicts"] = dict(ui.state()["camera_select"]["verdicts"])
        ui.shot("flow_agree")
        ui.press("s"); yield 3
        seen["saved"] = sorted(p.name for p in (tmp_path / "data" / "calibration").glob("*"))
        ui.press("n"); yield 5
        seen["fresh_on"] = len(ui.select.on)
        ui.press("y"); yield 10
        seen["loaded"] = ui.select.message
        seen["loaded_delays"] = ui.select.delays.text()
        ui.press("escape"); yield 5
        ui.quit()

    try:
        ui.run(lambda: app.main([]), scenario)
    finally:
        calibview.SYNC_FACTORY = old
        uidriver.GeoWorker.LAG = {}
    assert any(n.endswith(".sync") for n in seen["saved"]) and any(n.endswith(".json") for n in seen["saved"]), seen
    assert "ms" in seen["delays"] and set(seen["verdicts"].values()) <= {"agree", "reference"}
    assert seen["why"] and all(seen["why"]), seen["why"]  # while calibrating the screen has the calibrator's reasons
    assert seen["loaded"].startswith("loaded") and seen["loaded_delays"] == seen["delays"], seen


def test_i_two_hands_calibrated_tracks_both_without_cross_fusion(ui):
    """Calibrate two synthetic RGB cameras on one hand, then launch the real app with two hands
    (swapped order + flipped handedness in camera 2) and assert both 3D tracks stay separate and accurate."""
    seen = {}

    def scenario(ui):
        yield 3
        ui.press("c")
        yield from ui.until(lambda: ui.screen == "camera_select", 60, "the camera screen")
        yield 3
        ui.press("1"); ui.press("3")  # 0:RGB + 4:RGB
        yield from ui.until(lambda: ui.state()["camera_select"]["verdicts"].get("4:RGB") == "agree", 900, "4:RGB to agree")
        ui.press("s"); yield 3
        ui.press("return")
        yield from ui.until(lambda: ui.screen == "start_menu", 60, "back at start menu")
        uidriver.GeoWorker.TWO_HANDS = True
        ui.press("return")
        yield from ui.until(lambda: ui.screen == "app", 120, "the app")
        yield from ui.until(lambda: "3D (calibrated)" in ui.hud, 300, "3D calibrated HUD")
        yield 40
        src = ui.inp.inner
        seen["hud"] = ui.hud
        seen["n_tracks"] = len(src.posts3)
        seen["reproj"] = {s: p.reproj_median() for s, p in src.posts3.items()}
        seen["wrists"] = {s: p.mean[0].copy() for s, p in src.posts3.items()}
        seen["shot"] = ui.shot("app_two_hands_3d")
        ui.quit()

    try:
        ui.run(lambda: app.main([]), scenario)
    finally:
        uidriver.GeoWorker.TWO_HANDS = False

    assert "fusion: 3D (calibrated)" in seen["hud"], seen["hud"]
    assert seen["n_tracks"] == 2, seen
    # Both tracks must have low reprojection error in both cameras (cross-hand fusion blows up reproj)
    for s, rep in seen["reproj"].items():
        assert len(rep) == 2 and all(np.isfinite(v) and v < 5.0 for v in rep.values()), (s, rep)
    # Wrists of the two tracked hands stay clearly separated in 3D
    w0, w1 = seen["wrists"][0], seen["wrists"][1]
    assert np.isfinite(w0).all() and np.isfinite(w1).all() and np.linalg.norm(w0 - w1) > 0.15, seen["wrists"]


def test_j_two_hands_temporal_pairing_calibrates_from_scratch(ui):
    """Calibrate two synthetic RGB cameras from scratch WITH two hands in view:
    1) both hands still -> stays undecided, zero frames leak into BA;
    2) one hand moves, one still (swapped order & flipped labels in cam 2) -> temporal evidence resolves pairing
       and calibrator reaches 'agree' without ever skipping two-hand mode or needing background features."""
    seen = {}

    def scenario(ui):
        yield 3
        ui.press("c")
        yield from ui.until(lambda: ui.screen == "camera_select", 60, "the camera screen")
        yield 3
        uidriver.GeoWorker.TWO_HANDS = "both_still"
        ui.press("1"); ui.press("3")  # 0:RGB + 4:RGB
        yield 40
        seen["still_status"] = ui.select.pair_status
        seen["still_verdicts"] = dict(ui.state()["camera_select"]["verdicts"])
        seen["shot_undecided"] = ui.shot("c_two_hands_undecided")

        # Now one hand moves while the other stays still: temporal evidence resolves pairing -> calibration converges
        uidriver.GeoWorker.TWO_HANDS = "one_moving"
        yield from ui.until(lambda: "paired" in ui.select.pair_status, 200, "temporal pairing to decide")
        seen["paired_status"] = ui.select.pair_status
        yield from ui.until(lambda: ui.state()["camera_select"]["verdicts"].get("4:RGB") == "agree", 900, "4:RGB to agree with two hands")
        seen["final_status"] = ui.select.pair_status
        seen["final_verdicts"] = dict(ui.state()["camera_select"]["verdicts"])
        seen["shot_paired"] = ui.shot("c_two_hands_paired_agree")
        ui.press("escape"); yield 5
        ui.quit()

    try:
        ui.run(lambda: app.main([]), scenario)
    finally:
        uidriver.GeoWorker.TWO_HANDS = False

    assert "undecided" in seen["still_status"], seen
    assert seen["still_verdicts"].get("4:RGB") in (None, "uncalibrated"), seen["still_verdicts"]
    assert "paired" in seen["paired_status"], seen
    assert seen["final_verdicts"].get("4:RGB") == "agree", seen["final_verdicts"]



def _text_on_screen(png, text, colour, x_min=0) -> bool:
    """Whether `text` rendered in `colour` appears pixel for pixel in the screenshot at x >= x_min (a perception check without a viewer)."""
    import pygame as pg

    pg.init()
    s = pg.font.Font(None, 20).render(text, True, colour)
    tpl, mask = pg.surfarray.array3d(s).astype(int), pg.surfarray.array_alpha(s) == 255
    im = pg.surfarray.array3d(pg.image.load(str(png))).astype(int)
    W, H = tpl.shape[:2]
    first = np.argwhere(mask)[0]
    for x, y in np.argwhere((im == tpl[tuple(first)]).all(2)):
        x0, y0 = x - first[0], y - first[1]
        if x0 >= x_min and y0 >= 0 and x0 + W <= im.shape[0] and y0 + H <= im.shape[1] and (im[x0:x0 + W, y0:y0 + H][mask] == tpl[mask]).all():
            return True
    return False


def _bg_scenario(ui, room, no_hand, seen, wait_agree):
    def scenario(ui):
        yield 3
        ui.press("c")
        yield from ui.until(lambda: ui.screen == "camera_select", 60, "the camera screen")
        yield 3
        ui.press("1"); ui.press("3")  # the two RGB cameras: the IR camera has no colour, so no background features (it needs the hand)
        yield from ui.until(lambda: len(ui.select.bg_state) >= 1, 400, "the background state")
        if wait_agree:
            yield from ui.until(lambda: all(v in ("agree", "reference") for v in ui.state()["camera_select"]["verdicts"].values()), 900, "all cameras to agree")
        yield 30
        seen["bg"] = {k: dict(v) for k, v in ui.select.bg_state.items()}
        seen["verdicts"] = dict(ui.state()["camera_select"]["verdicts"])
        seen["text"] = {r[0]: ui.select.bg_text(r[0]) for r in ui.select.rows(ui.select.targets())}
        ui.shot(f"bg_{room}")
        ui.press("escape"); yield 5
        ui.quit()

    return scenario


def test_k_background_features_calibrate_without_a_hand_and_a_blank_wall_falls_back(ui):
    """WP7.26b through the real entry point: a textured wall calibrates the cameras with no hand in view; a blank wall shows why the hand is used."""
    out = {}
    try:
        for room, no_hand in (("texture", True), ("blank", False)):
            uidriver.GeoWorker.ROOM, uidriver.GeoWorker.NO_HAND = room, no_hand
            seen = out[room] = {}
            u = UIDriver(ui.out)
            u.run(lambda: app.main([]), _bg_scenario(u, room, no_hand, seen, wait_agree=no_hand))
    finally:
        uidriver.GeoWorker.ROOM, uidriver.GeoWorker.NO_HAND = None, False
    tex, blank = out["texture"], out["blank"]
    rgb = [k for k, v in tex["bg"].items() if v["ok"]]
    assert rgb and all(tex["bg"][k]["n_inliers"] >= 25 for k in rgb) and all(v in ("agree", "reference") for v in tex["verdicts"].values()), tex
    assert all(not v["ok"] and v["fallback"] and v["reasons"] for v in blank["bg"].values()), blank["bg"]
    assert all(t is not None and not t[1] and "hand only" in t[0] for k, t in blank["text"].items() if t), blank["text"]
    from kineticcomputing.interface import theme as T

    for room, col in (("texture", T.SAGE), ("blank", T.DIM)):  # the line is on the screen, whole, in the right colour (the viewer is not needed for this)
        shot = next(p for p in sorted(Path(ui.out).glob(f"*bg_{room}.png")))
        line = next(t for t in out[room]["text"].values() if t)
        assert _text_on_screen(shot, line[0][:30], col, 700), (room, line)
