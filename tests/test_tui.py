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
            got = []
            await pilot.press("2")
            await asyncio.to_thread(wait, lambda: len(got.extend(srv.commands()) or got) >= 1)
            for _ in range(3):  # a key pressed while the list re-renders can be dropped by the pilot
                await pilot.press("equals_sign")
                if await asyncio.to_thread(wait, lambda: len(got.extend(srv.commands()) or got) >= 2, 0.6):
                    break
            await asyncio.to_thread(wait, lambda: len(got.extend(srv.commands()) or got) >= 2)
            return got

    try:
        cmds = asyncio.run(go())
    finally:
        srv.close()
    assert cmds == ["source pose", "blend 0.55"]


def test_clap_sync_run_counts_claps_then_reports_offsets():
    from kineticcomputing.interface.sources import Cam
    from kineticcomputing.interface.syncrun import SyncRun, pick_mic
    from test_audio_sync import make

    assert pick_mic("Webcam C930e", ["Core Array Microphone", "Webcam C930e Analog Stereo"]) == "Webcam C930e Analog Stereo"
    assert pick_mic("Integrated Camera", ["Webcam C930e Analog Stereo"]) is None
    cams = [Cam(0, "Integrated Camera"), Cam(2, "Webcam C930e", False)]
    run = SyncRun(cams, 0.0, ["Webcam C930e Analog Stereo"], tap=False)
    assert run.reference == "laptop" and run.mic_of["2:RGB"] == "Webcam C930e Analog Stereo"
    claps = [1.0, 1.6, 2.2]
    a, b = make(claps, 4, 0.0, 0.0, seed=1), make(claps, 4, 0.08, 0.0, seed=2, gain=0.6)
    for name, s in (("laptop", a), ("Webcam C930e Analog Stereo", b)):
        for i in range(0, len(s.x), 4800):
            run.feed_audio(name, s.x[i:i + 4800], s.fs, i / s.fs)
    t = np.arange(0, 4, 1 / 30)  # the hands meet at each clap, picture 40 ms late
    for tag in ("0:RGB", "2:RGB"):
        d = np.full(len(t), 0.4)
        for c in claps:
            d = np.minimum(d, 0.01 + 0.4 * np.abs(t - c - 0.04) / 0.2)
        for tk, dk in zip(t, d):
            run.feed_hands(tag, tk, [np.tile([0.5 - dk / 2, 0.5], (21, 1)), np.tile([0.5 + dk / 2, 0.5], (21, 1))])
    assert "laptop 3/3" in run.status() and run.ready()
    text = run.finish()
    assert "sync done" in text and abs(run.report["offset_s"]["2:RGB"] - 0.08) < 0.002 and run.report["offset_s"]["0:RGB"] == 0.0
    assert abs(run.report["av_latency_s"]["0:RGB"] - 0.04) < 0.02


def test_hand_telemetry_carries_sync_and_mapping_fields():
    from kineticcomputing.interface.sources import Cam, MultiCamHandInput
    from test_viewmap import _FakeWorker, _hand_img

    rgb, ir = _FakeWorker(Cam(0, "rgb", False)), _FakeWorker(Cam(2, "ir", True))
    inp = MultiCamHandInput([rgb, ir], start=False)
    for k in range(5):
        rgb.push(k / 30, _hand_img([0.5, 0.5]))
        ir.push(k / 30, _hand_img([0.52, 0.5]))
        inp.step()
    t = inp.telemetry()
    assert t["sync"] == "" and t["sync_claps"] == {} and t["sync_ready"] is False
    assert "map_residual" in t and t["jump"] is False


def test_sync_alignment_removes_the_picture_lag_between_cameras():
    from kineticcomputing.interface.sources import Cam, MultiCamHandInput
    from test_viewmap import _FakeWorker, _hand_img

    class Result:
        def to_ref(self, name, t):
            return np.asarray(t, float)

    def spread(report):
        rgb, ir = _FakeWorker(Cam(0, "rgb", False)), _FakeWorker(Cam(2, "ir", True))
        inp = MultiCamHandInput([rgb, ir], start=False)
        inp.apply_sync(report)
        for k in range(40):
            t = k / 30
            rgb.push(t, _hand_img([0.2 + 0.5 * t, 0.5]))
            ir.push(t, _hand_img([0.2 + 0.5 * (t - 0.1), 0.5]))  # the IR picture shows the hand 0.1 s earlier
            inp.step()
        (_, a, ok_a), (_, b, ok_b) = inp.fusion.obs
        assert ok_a.all() and ok_b.all()
        return float(np.abs(a - b).max())

    lag = {"result": Result(), "av_latency_s": {"0:RGB": 0.0, "2:IR": 0.1}, "mic_of": {"0:RGB": "laptop", "2:IR": "laptop"}}
    assert spread(None) > 0.04  # 0.5/s * 0.1 s
    assert spread(lag) < 0.005
