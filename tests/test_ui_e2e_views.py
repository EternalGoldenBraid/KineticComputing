"""UI end to end (WP7.8): handprints, calibration pane, fusion view, mode switching, camera switching over the telemetry link, the
single-camera multi-slot path with injected capture, the HUD wrap and the telemetry port fallback. Same driver as test_ui_e2e.py:
the real `app.main` under SDL's dummy drivers, synthetic landmarks only; KINETIC_UI_SHOTS=DIR keeps the screenshots."""

import os
import time
import socket

import numpy as np
import pytest

from kineticcomputing.interface import app
from kineticcomputing.interface.uidriver import UIDriver

TWO_CAMERAS = ["--preset", "hand", "--camera", "0,2"]


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return UIDriver(os.environ.get("KINETIC_UI_SHOTS") or tmp_path / "shots")


def _ready(ui):
    yield from ui.until(lambda: ui.screen == "app", 120, "the app")
    yield from ui.until(lambda: ui.hud, 300, "the HUD line")
    yield 10


def test_handprints_stamp_fade_and_switch_off_with_the_command(ui):
    seen = {}

    def scenario(ui):
        yield from _ready(ui)
        ui.command("prints on")
        yield from ui.until(lambda: len(ui.canvas.prints.items) >= 3, 200, "stamps")
        seen["n"] = len(ui.canvas.prints.items)
        ui.shot("handprints")
        ui.command("prints off")
        yield 3
        seen["off"] = ui.canvas.prints.on
        ui.quit()

    ui.run(lambda: app.main([*TWO_CAMERAS, "--mode", "canvas"]), scenario)
    assert seen["n"] >= 3 and seen["off"] is False and ui.replies[0][1].startswith("handprints on")


def test_calibration_pane_toggles_by_command_and_key(ui):
    seen = {}

    def scenario(ui):
        yield from _ready(ui)
        ui.command("calib on")
        yield from ui.until(lambda: ui.inp.pane is not None, 60, "the pane")
        yield 20
        ui.shot("calib_pane")
        ui.inp.pane.sel.proof_on = True
        yield 40
        seen["plot"] = {t: len(d) for t, d in ui.inp.pane.proof.reproj.data.items()}
        ui.shot("calib_pane_proof")
        ui.inp.pane.sel.proof_on = False
        ui.command("calib off"); yield 3
        seen["off"] = ui.inp.pane is None
        ui.press("y")
        yield from ui.until(lambda: ui.inp.pane is not None, 60, "the pane by key Y")
        ui.press("y"); yield 3
        seen["key_off"] = ui.inp.pane is None
        ui.quit()

    ui.run(lambda: app.main(TWO_CAMERAS), scenario)
    assert seen.pop("plot") and seen == {"off": True, "key_off": True}
    assert "calibration pane on" in ui.replies[0][1] and "2D (uncalibrated)" in ui.replies[0][1]


def test_fusion_view_draws_and_the_hud_wraps_with_both_cameras_visible(ui):
    seen = {}

    def scenario(ui):
        yield from _ready(ui)
        ui.command("fusion on")
        yield 30
        ui.shot("fusion")
        seen["hud"] = ui.hud
        ui.quit()

    ui.run(lambda: app.main(TWO_CAMERAS), scenario)
    assert ui.replies[0][1] == "fusion view on" and "0:RGB" in seen["hud"] and "2:IR" in seen["hud"] and seen["hud"].startswith("fusion: 2D")


def test_hud_status_is_wrapped_not_cut():
    import pygame as pg

    pg.font.init()
    font = pg.font.Font(None, 20)
    text = "live hand, 0 ms   fusion: 3D (calibrated) · cams 0:RGB 30 fps · 2:IR 30 fps (no hand) · trust 0.50 share 78%/22%  calibration: converging (approximate)"
    lines = app.wrap2(font, text, 560)
    assert len(lines) == 2 and all(font.size(x)[0] <= 560 for x in lines)
    assert "2:IR" in lines[0] + lines[1] and "…" not in lines[0] + lines[1]
    assert app.wrap2(font, "short", 560) == ["short"]


def test_mode_command_switches_between_sphere_plane_and_canvas(ui):
    def scenario(ui):
        yield from _ready(ui)
        for m in ("canvas", "plane", "sphere"):
            ui.command(f"mode {m}"); yield 12
            ui.shot(f"mode_{m}")
        ui.command("mode"); yield 3
        ui.quit()

    ui.run(lambda: app.main(TWO_CAMERAS), scenario)
    replies = [r[1] for r in ui.replies]
    assert len(replies) == 4 and not any(r.startswith("usage") for r in replies[:3]), replies
    assert "sphere" in replies[3]


def test_cameras_switch_over_the_telemetry_link_like_the_panel_does(ui):
    from kineticcomputing.interface.telemetry import TelemetryClient

    seen = {}

    def scenario(ui):
        yield from _ready(ui)
        c = TelemetryClient(ui.telemetry.port)
        try:
            yield from ui.until(lambda: c.poll() is not None, 120, "telemetry")
            seen["before"] = [x["name"] for x in c.poll()["telemetry"]["cams"]]
            c.send("cameras 0")  # what the panel sends when the IR camera is toggled off
            yield from ui.until(lambda: [x["name"] for x in (c.poll() or {"telemetry": {"cams": []}})["telemetry"]["cams"]] == ["0:RGB"], 200, "one camera")
            seen["after"] = [x["name"] for x in c.poll()["telemetry"]["cams"]]
            seen["hud"] = ui.hud
        finally:
            c.close()
        ui.shot("one_camera")
        ui.quit()

    ui.run(lambda: app.main([*TWO_CAMERAS, "--telemetry", "7091"]), scenario)
    assert seen["before"] == ["0:RGB", "2:IR"] and seen["after"] == ["0:RGB"] and "2:IR" not in seen["hud"]


def test_tui_falls_back_to_a_free_port_when_7077_is_taken(ui):
    from kineticcomputing.interface.telemetry import PORT

    blocker = socket.socket()
    try:
        blocker.bind(("127.0.0.1", PORT))
        blocker.listen()
    except OSError:
        blocker.close()
        pytest.skip("port 7077 is held by another process that is not ours to release")
    seen = {}

    def scenario(ui):
        yield from _ready(ui)
        seen["port"] = ui.telemetry.port
        ui.quit()

    try:
        ui.run(lambda: app.main([*TWO_CAMERAS, "--tui"]), scenario)
    finally:
        blocker.close()
    assert seen["port"] != PORT and ui.spawned == [seen["port"]]


def test_multi_slot_single_camera_path_runs_on_injected_capture(ui, monkeypatch):
    """--slots 2 on one camera is the MultiLive path: the capture and detector are injectable, so no device and no MediaPipe."""
    from kineticcomputing.interface import multi_input
    from kineticcomputing.interface.hand import HandFrame

    class Cap:
        def __init__(self):
            self.n = 0

        def isOpened(self):
            return True

        def get(self, prop):
            return {3: 640.0, 4: 480.0}.get(int(prop), 0.0)

        def read(self):
            self.n += 1
            import time

            time.sleep(1 / 60)
            return True, np.zeros((48, 64, 3), np.uint8)

        def release(self):
            pass

    class Det:
        def detect_all(self, img, t):
            k = np.arange(21)
            img_xy = np.column_stack([0.5 + 0.1 * np.sin(t) + 0.01 * k, 0.5 + 0.1 * np.cos(t) - 0.01 * k])
            return [HandFrame(t, np.column_stack([img_xy, np.zeros(21)]), np.ones(21), 5.0, img_xy, "Right", False, 0, 0.9, "Left")]

    made, init = [], multi_input.MultiLiveInput.__init__

    def record(self, *a, **k):
        made.append(self)
        init(self, *a, **k)

    monkeypatch.setattr(multi_input.MultiLiveInput, "__init__", record)
    monkeypatch.setattr(multi_input, "open_capture", lambda camera: Cap())
    monkeypatch.setattr(multi_input, "make_hand_detector", lambda n: Det())
    seen = {}

    def scenario(ui):
        yield from ui.until(lambda: ui.screen == "app", 120, "the app")
        yield from ui.until(lambda: "hands 1" in str(getattr(made[0] if made else None, "status", "")), 300, "a tracked hand")
        seen["status"] = made[0].status
        ui.shot("multi_slot")
        ui.quit()

    ui.run(lambda: app.main(["--preset", "hand", "--slots", "2", "--camera", "0"]), scenario)
    assert seen["status"].startswith("hands 1")


def test_telemetry_server_binds_a_free_port_when_the_requested_one_is_taken():
    from kineticcomputing.interface.telemetry import TelemetryServer

    first = TelemetryServer(0, fallback=True)
    second = TelemetryServer(first.port, fallback=True)
    try:
        assert second.port not in (0, first.port)
        with pytest.raises(OSError):
            TelemetryServer(first.port)
    finally:
        first.close(), second.close()


def test_proof_keys_frames_loaded_pane_calibrator_and_pose_updates_without_restart(ui, monkeypatch):
    """Calibrate in the camera screen, save, launch (3D fuser), then: Y opens the pane, `[` the proof panel, `]` cycles its view, the pane
    reads thumbnails through frames_fn, its calibrator starts from the loaded file and refined poses reach the fuser through set_pose."""
    from kineticcomputing.interface.fuse3d import Fuser3D

    poses, orig = [], Fuser3D.set_pose
    monkeypatch.setattr(Fuser3D, "set_pose", lambda self, cam, pose: (poses.append(cam), orig(self, cam, pose))[1])
    seen = {}

    def scenario(ui):
        yield 3
        ui.press("c")
        yield from ui.until(lambda: ui.screen == "camera_select", 60, "the camera screen")
        yield 3
        ui.press("1"); ui.press("2")
        yield from ui.until(lambda: ui.state()["camera_select"]["verdicts"].get("2:IR") == "agree", 900, "agreement")
        ui.press("s"); yield 3
        ui.press("return")
        yield from ui.until(lambda: ui.screen == "start_menu", 60, "the menu")
        ui.press("return")
        yield from ui.until(lambda: "3D (calibrated)" in ui.hud, 400, "the 3D fuser")
        mc = ui.inp.inner
        ui.press("y")
        yield from ui.until(lambda: mc.pane is not None, 60, "the pane")
        seen["loaded"] = [k for k, s in mc.pane.sel.cal.state().items() if s["pose"] is not None]
        seen["frames_fn"] = mc.pane.frames_fn is not None
        ui.press("["); yield 3
        seen["proof"] = mc.pane.sel.proof_on
        v0 = mc.pane.proof.view
        ui.press("]"); yield 3
        seen["view_changed"] = mc.pane.proof.view != v0
        yield from ui.until(lambda: len(poses) >= 2, 300, "set_pose after refinement")
        ui.command("calib feed"); yield 20
        ui.shot("proof_in_app")
        seen["mode"] = ui.hud
        ui.quit()

    ui.run(lambda: app.main([]), scenario)
    assert seen["frames_fn"] and seen["proof"] and seen["view_changed"] and len(seen["loaded"]) == 2
    assert "fusion: 3D (calibrated)" in seen["mode"] and len(poses) >= 2


def test_long_command_answers_wrap_instead_of_running_off_the_canvas(ui):
    def scenario(ui):
        yield from _ready(ui)
        ui.command("mode canvas"); yield 5
        ui.command("prints on"); yield 3
        ui.shot("wrapped_toast")
        ui.quit()

    ui.run(lambda: app.main(TWO_CAMERAS), scenario)


def _reproj_with_lagging_ir(ui, monkeypatch, with_sync: bool, lag=0.2):
    """Calibrate two synthetic cameras, save, launch; after launch the IR camera's pictures trail by `lag` s. With a `.sync` sidecar the app
    pairs on the reference timeline and the 3D fuser sees consistent cameras; without it they disagree. Returns (median reprojection px, HUD)."""
    from kineticcomputing.interface import uidriver
    from kineticcomputing.interface.calibsync import Delays, save_delays

    state = {"lag": 0.0}

    def latest(self):
        from kineticcomputing.interface.hand import HandFrame

        t = time.perf_counter() - self.t0
        n = int(t * 30)
        ts = n / 30
        if n == 0 or (self.cam.grey and n % 3 == 0):
            return n, ts, []
        X = uidriver.hand_cloud(ts - (state["lag"] if self.cam.grey else 0.0))  # the picture shows the past, the stamp does not know
        px = self.pose.project(X) + (self._rng.normal(0, 0.6, (21, 2)) if self.cam.grey else 0.0)
        return n, ts, [HandFrame(ts, X - X[0], np.ones(21), 8.0, px / uidriver.SIZE, "Right", False, 0, 0.6 if self.cam.grey else 0.95, "Left")]

    monkeypatch.setattr(uidriver.GeoWorker, "latest", latest)
    seen = {}

    def scenario(ui):
        yield 3
        ui.press("c")
        yield from ui.until(lambda: ui.screen == "camera_select", 60, "the camera screen")
        yield 3
        ui.press("1"); ui.press("2")
        yield from ui.until(lambda: ui.state()["camera_select"]["verdicts"].get("2:IR") == "agree", 900, "agreement")
        ui.press("s"); yield 3
        path = ui.select.message.split()[1]
        if with_sync:
            save_delays(path, Delays({"0:RGB": 0.0, "2:IR": lag}, "0:RGB", "clap"))
        ui.press("return")
        yield from ui.until(lambda: ui.screen == "start_menu", 60, "the menu")
        ui.press("return")
        yield from ui.until(lambda: "3D (calibrated)" in ui.hud, 400, "the 3D fuser")
        state["lag"] = lag
        yield 90
        mc = ui.inp.inner
        vals = []
        for _ in range(60):
            yield 1
            if mc.post3 is not None:
                vals.append(float(np.nanmedian(mc.post3.reproj)))
        seen["reproj"], seen["hud"], seen["aligned"] = float(np.median(vals)), ui.hud, mc.aligner is not None
        ui.shot("synced" if with_sync else "unsynced")
        ui.quit()

    ui.run(lambda: app.main([]), scenario)
    return seen


def test_saved_clap_delays_put_cameras_with_different_lag_on_one_clock(tmp_path, monkeypatch):
    drv = lambda sub: UIDriver(os.environ.get("KINETIC_UI_SHOTS") or tmp_path / sub)
    monkeypatch.chdir(tmp_path)
    unsynced = _reproj_with_lagging_ir(drv("a"), monkeypatch, False)
    synced = _reproj_with_lagging_ir(drv("b"), monkeypatch, True)
    assert synced["aligned"] and not unsynced["aligned"]
    assert "timing 0:RGB +0 ms  2:IR +200 ms" in synced["hud"] and "timing" not in unsynced["hud"]
    assert synced["reproj"] < 0.7 * unsynced["reproj"], (synced["reproj"], unsynced["reproj"])


def test_a_failing_3d_fuser_drops_to_2d_and_says_so_instead_of_killing_the_worker(ui, monkeypatch):
    from numpy.linalg import LinAlgError

    from kineticcomputing.interface.fuse3d import Fuser3D

    calls = {"n": 0}
    orig = Fuser3D.update

    def update(self, t, obs):
        calls["n"] += 1
        if calls["n"] > 20:
            raise LinAlgError("Singular matrix")
        return orig(self, t, obs)

    monkeypatch.setattr(Fuser3D, "update", update)
    seen = {}

    def scenario(ui):
        yield 3
        ui.press("c")
        yield from ui.until(lambda: ui.screen == "camera_select", 60, "the camera screen")
        yield 3
        ui.press("1"); ui.press("2")
        yield from ui.until(lambda: ui.state()["camera_select"]["verdicts"].get("2:IR") == "agree", 900, "agreement")
        ui.press("s"); yield 3
        ui.press("return")
        yield from ui.until(lambda: ui.screen == "start_menu", 60, "the menu")
        ui.press("return")
        yield from ui.until(lambda: "2D (uncalibrated)" in ui.hud and calls["n"] > 20, 600, "the fall back to 2D")
        mc = ui.inp.inner
        seen["alive"], seen["note"] = mc._thread.is_alive(), mc.fusion_note
        n = mc._seq[:]
        yield 30
        seen["advanced"] = mc._seq != n
        ui.shot("fusion_error_toast")
        ui.quit()

    ui.run(lambda: app.main([]), scenario)
    assert seen["alive"] and seen["advanced"] and "Singular matrix" in seen["note"]
