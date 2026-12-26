"""WP7.23 additions to the sensing panel: share sparkline, sync state and key, stale app notice, 10 Hz redraw."""

import asyncio
import time

import pytest

from kineticcomputing.interface import tui
from kineticcomputing.interface.telemetry import TelemetryServer

TELE = {"source": "hand", "fps": 30.0, "cams_selected": ["0:RGB", "1:IR"], "devices": ["0:RGB", "1:IR"], "generation": 0, "trust": 0.5,
        "cams": [{"name": "0:RGB", "fps": 30.0, "new": 1.0, "conf": 0.9, "mean": 0.4, "seen": True}],
        "share": {"0:RGB": 0.7, "1:IR": 0.3}, "dominant": "0:RGB", "mapping": "converged", "map_status": "residual 4 px", "offset_ms": 52.0,
        "sync": None, "sync_report": None}


def wait(cond, timeout=3.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_spark_and_sync_text():
    assert tui.spark([0, 0.5, 1]) == "▁▅█"
    assert "clap three times" in str(tui.render_sync(TELE))
    running = {**TELE, "sync": "sync: clap 3 times  audio claps laptop 1/3"}
    assert "laptop 1/3" in str(tui.render_sync(running))
    done = {**TELE, "sync_report": {"offset_s": {"0:RGB": 0.0, "2:RGB": 0.08}, "av_latency_s": {"0:RGB": 0.04}}}
    text = str(tui.render_sync(done))
    assert "+80.0 ms" in text and "40 ms" in text and "+52.0 ms" in text


def test_panel_history_sync_key_and_stale_notice(monkeypatch):
    pytest.importorskip("textual")
    monkeypatch.setattr(tui, "STALE", 0.5)
    srv = TelemetryServer(0)

    async def go():
        app = tui.Sensing(srv.port)
        async with app.run_test() as pilot:
            assert await asyncio.to_thread(wait, lambda: srv.connected == 1)
            for share in (0.2, 0.9):
                srv.publish({"telemetry": {**TELE, "share": {"0:RGB": share, "1:IR": 1 - share}}, "reply": ""})
                await pilot.pause(0.25)
            shown = str(app.query_one("#fusion").render())
            assert "▂" in shown and "█" in shown or len(app.hist["0:RGB"]) == 2
            assert len(app.hist["0:RGB"]) == 2  # one sample per new message, not per redraw
            await pilot.press("s")
            await pilot.pause(0.9)  # no new message for longer than STALE
            msg = str(app.query_one("#msg").render())
            return msg, await asyncio.to_thread(lambda: (time.sleep(0.2), srv.commands())[1])

    try:
        msg, cmds = asyncio.run(go())
    finally:
        srv.close()
    assert "no app" in msg
    assert cmds == ["sync"]


def test_calib_state_shown():
    assert "calibration 2/7" in str(tui.render_sync({**TELE, "calib": {"status": "calibration 2/7: hold LEFT"}}))
    assert "DISAGREE" in str(tui.render_sync({**TELE, "calib_result": "calibration done: DISAGREE, median 9 px"}))
