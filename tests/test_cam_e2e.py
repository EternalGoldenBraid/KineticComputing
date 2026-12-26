"""WP7.23 end to end: the real app process with --telemetry, then the sensing panel attached to its live port.

Numbers only (fps, which cameras are active, the payload); no frame is saved or read. The synthetic case always runs; the real-device
case runs with KINETIC_REAL_CAMERAS=1 and the given indices (default 0,2), and needs the cameras to be free."""

import asyncio
import json
import os
import socket
import subprocess
import sys
import time

import pytest

from kineticcomputing.interface import cameras
from kineticcomputing.interface.cameras import Device


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def read_telemetry(port, want, timeout):
    """First telemetry dict from the app on `port` for which want(t) holds (None on timeout)."""
    t0, last = time.time(), None
    while time.time() - t0 < timeout:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1) as s:
                s.settimeout(2)
                f = s.makefile()
                while time.time() - t0 < timeout:
                    t = json.loads(f.readline())["telemetry"]
                    last = t
                    if want(t):
                        return t
        except (OSError, ValueError):
            time.sleep(0.3)
    return last


def start_app(args, port):
    env = {**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"}
    return subprocess.Popen([sys.executable, "-m", "kineticcomputing.interface.app", *args, "--telemetry", str(port)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


async def attach_panel(port, cams):
    pytest.importorskip("textual")
    from kineticcomputing.interface.tui import Sensing

    app = Sensing(port)
    async with app.run_test() as pilot:
        await pilot.pause(1.5)
        return str(app.query_one("#cams").render()), str(app.query_one("#msg").render()), app.client is not None


def run_case(args, port, cams):
    p = start_app(args, port)
    try:
        t = read_telemetry(port, lambda t: len(t.get("cams", [])) == len(cams) and all(c["fps"] > 3 for c in t["cams"]), 60)
        panel, msg, attached = asyncio.run(attach_panel(port, cams))
    finally:
        p.terminate()
        p.wait(10)
    return t, panel, msg, attached


def check(t, panel, attached, n):
    assert t is not None and t["source"] == "hand" and len(t["cams"]) == n, t
    assert all(c["fps"] > 3 for c in t["cams"]), t["cams"]
    assert attached and all(c["name"] in panel for c in t["cams"]), panel


def test_resolve_kinds_and_clear_error():
    devs = [Device(0, "Integrated Camera", False), Device(2, "Integrated Camera", True), Device(4, "Logitech C930e", False), Device(6, "Trust Webcam", False)]
    assert [cameras.resolve(x, devs) for x in ("rgb", "ir", "logi", "4")] == [0, 2, 4, 4]
    with pytest.raises(SystemExit, match="Example: --camera 0,2"):
        cameras.resolve("integrated", devs)  # two devices: ambiguous


def test_synthetic_two_cameras_reach_telemetry_and_panel():
    t, panel, _, attached = run_case(["--preset", "hand", "--headless", "--camera", "0,1"], free_port(), [0, 1])
    check(t, panel, attached, 2)
    assert set(t["cams_selected"]) == {"0:RGB", "1:IR"} and t["share"]


@pytest.mark.skipif(not os.environ.get("KINETIC_REAL_CAMERAS"), reason="real cameras: set KINETIC_REAL_CAMERAS=1 (cameras must be free)")
@pytest.mark.parametrize("cams", [("0", "2"), ("0", "4"), ("rgb", "ir")])
def test_real_cameras_active_in_telemetry(cams):
    t, panel, _, attached = run_case(["--preset", "hand", "--camera", ",".join(cams)], free_port(), cams)
    check(t, panel, attached, 2)
