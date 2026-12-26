"""WP7.23: the numbers-only telemetry link, the sensing panel and the fusion view (synthetic cameras, no frames)."""

import asyncio
import time

import numpy as np
import pytest

from kineticcomputing.interface.telemetry import TelemetryClient, TelemetryServer


def wait(cond, timeout=3.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_telemetry_commands_in_numbers_out():
    srv = TelemetryServer(0)
    try:
        c = TelemetryClient(srv.port)
        assert wait(lambda: srv.connected == 1)
        c.send("cameras 0,1")
        c.send(":blend 0.3")
        assert wait(lambda: len(got := srv.commands()) and (setattr(wait, "got", got) or True))
        assert wait.got[0] == "cameras 0,1"
        srv.publish({"telemetry": {"fps": 30.0}, "reply": "ok"})
        assert wait(lambda: c.poll() is not None) and c.poll()["telemetry"]["fps"] == 30.0
    finally:
        srv.close()


def test_fusion_view_draws_ellipses_and_camera_points():
    import pygame as pg

    from kineticcomputing.interface.fuse_joint import Camera, JointFuser
    from kineticcomputing.interface.fusionview import FusionView, draw_fusion, ellipse_points
    from kineticcomputing.interface.viewmap import CameraMap

    # an ellipse of a diagonal covariance has the right semi-axes
    e = ellipse_points([0, 0], np.diag([4.0, 1.0]), nsig=1.0, n=4)
    assert np.allclose(sorted(np.abs(e).max(0)), [1.0, 2.0])

    jf = JointFuser(21, {"a": Camera(), "b": Camera(bias=0.01)})
    y = np.random.default_rng(0).random((21, 2))
    post = jf.update(0.0, {"a": (y, None, np.ones(21, bool)), "b": (y + 0.1, None, np.ones(21, bool))})

    class Inp:
        fusion = FusionView(post, [("a", y, np.ones(21, bool)), ("b", y + 0.1, np.ones(21, bool))])
        edges = None

    class Cam:
        def project(self, q):
            return np.array([[100 + 400 * q[0], 100 - 400 * q[1]]])

    pg.init()
    surf = pg.Surface((400, 300))
    surf.fill((0, 0, 0))
    head = draw_fusion(pg, surf, Inp(), pg.font.Font(None, 16), CameraMap(mirror=False), Cam(), quiet=True)
    assert "fusion" in head and "a" in head and pg.surfarray.array3d(surf).any()


def test_sensing_panel_renders_telemetry_and_sends_commands():
    pytest.importorskip("textual")
    from kineticcomputing.interface.tui import Sensing

    srv = TelemetryServer(0)
    tele = {"source": "hand", "fps": 30.0, "cams_selected": ["0:RGB", "1:IR"], "devices": ["0:RGB", "1:IR", "2:cam"], "generation": 0, "trust": 0.5,
            "cams": [{"name": "0:RGB", "fps": 30.0, "new": 1.0, "conf": 0.9, "mean": 0.4, "seen": True}, {"name": "1:IR", "fps": 29.0, "new": 0.66, "conf": 0.6, "mean": 0.05, "seen": False}],
            "share": {"0:RGB": 0.7, "1:IR": 0.3}, "dominant": "0:RGB", "mapping": "fitting", "map_status": "40 pairs"}

    async def go():
        app = Sensing(srv.port)
        async with app.run_test() as pilot:
            assert await asyncio.to_thread(wait, lambda: srv.connected == 1)
            srv.publish({"telemetry": tele, "reply": ""})
            await pilot.pause(0.6)
            shown = str(app.query_one("#cams").render()) + str(app.query_one("#fusion").render())
            assert "0:RGB" in shown and "dark" in shown and "dominant 0:RGB" in shown
            await pilot.press("2")
            await pilot.press("equals_sign")
            await pilot.pause(0.3)
            return await asyncio.to_thread(lambda: (wait(lambda: srv.connected) and time.sleep(0.3), srv.commands())[1])

    try:
        cmds = asyncio.run(go())
    finally:
        srv.close()
    assert cmds == ["source pose", "blend 0.55"]
