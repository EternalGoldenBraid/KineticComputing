import numpy as np

from kineticcomputing.interface import uidriver
from kineticcomputing.interface.calibpane import Pairer
from kineticcomputing.interface.calibsync import Delays, load_delays, pair_gap, save_delays


def test_to_ref_shifts_stamps_by_the_difference_of_delays():
    d = Delays({"a": 0.0, "b": 0.12}, "a")
    assert np.isclose(d.to_ref("b", 1.0), 0.88) and np.isclose(d.to_ref("a", 1.0), 1.0)
    assert Delays().text() == "unsynced" and "+120 ms" in d.text()


def test_from_report_adds_clock_offset_and_picture_lag_and_treats_nan_as_zero():
    d = Delays.from_report({"offset_s": {"a": 0.0, "b": 0.01}, "av_latency_s": {"a": float("nan"), "b": 0.1}})
    assert np.isclose(d.delay["b"] - d.delay["a"], 0.11) and d.ref == "a"


def test_sidecar_round_trip(tmp_path):
    d = Delays({"a": 0.0, "b": 0.05}, "a", "clap")
    assert save_delays(tmp_path / "x.json", d) is not None and load_delays(tmp_path / "x.json").delay == d.delay
    assert save_delays(tmp_path / "y.json", Delays()) is None and load_delays(tmp_path / "y.json") is None


def test_pairing_by_corrected_stamps_cuts_the_error_when_one_camera_lags():
    # b's picture shows t-0.12 at stamp t; paired by raw stamp the two views are 0.12 s apart, after the sync they show the same instant
    def err(delays):
        pr, e = Pairer(["a", "b"], "a", 0.04, to_ref=delays.to_ref), []
        for k in range(1, 60):
            t = k / 30
            pr.push("a", t, uidriver.SimpleNamespace(content=t))
            pr.push("b", t, uidriver.SimpleNamespace(content=t - 0.12))
            for tr, got in pr.pairs(t):
                e.append(abs(got["a"].content - got["b"].content))
        return np.median(e)

    assert err(Delays()) > 0.1 and err(Delays({"a": 0.0, "b": 0.12}, "a")) < 0.03  # left over: 0.12 s is not a whole number of frames
    assert np.isnan(pair_gap([])[0])


def test_timing_lines_wrap_to_the_width_and_keep_every_camera():
    import pygame as pg

    from kineticcomputing.interface.calibview import timing_lines

    pg.init()
    font = pg.font.Font(None, 20)
    sel = uidriver.SimpleNamespace(delays=Delays({"0:RGB": 0.0, "2:IR": 0.12, "4:Logitech C930e": 0.03}, "0:RGB"), gap=(20.0, 200))
    lines = timing_lines(font, sel, 220)
    assert len(lines) >= 2 and all(font.size(x)[0] <= 220 for x in lines)
    joined = " ".join(lines)
    assert "+120 ms" in joined and "n=200" in joined and "4:Logitech C930e" in joined
