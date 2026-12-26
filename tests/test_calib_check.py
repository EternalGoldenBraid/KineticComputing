import json

import numpy as np

from kineticcomputing.interface import calib_check as cc
from kineticcomputing.interface import fuse_bench as fb

RGB, IR = (1000.0, 750.0), (400.0, 400.0)  # width, height in px


def hand_shape(rng):
    s = 0.08 * rng.standard_normal((21, 2))
    s[0] = 0
    s[9] = [0.0, -0.12]  # palm length 0.12 of the width
    return s


def synth(tmp_path, tau=0.04, sd=0.002, parallax=0.0, seed=0):
    """Paired 21-node hands: IR sees the same hand through a scale/shift map, clock late by tau; `parallax` scales a fixed per-node IR shift."""
    rng = np.random.default_rng(seed)
    shape = hand_shape(rng)
    off = 0.03 * rng.standard_normal((21, 2))  # fixed per-node shift: what a planar map cannot absorb
    head = {"format": fb.FORMAT, "cameras": {"rgb": {"width_px": RGB[0], "height_px": RGB[1]}, "ir": {"width_px": IR[0], "height_px": IR[1]}}}
    rows, t = [], 100.0
    pos = [(.5, .5), (.2, .5), (.8, .5), (.5, .2), (.5, .8)]
    phases = [(f"calib{i}", 2.5, pos[i]) for i in range(5)] + [("still", 6.0, (.5, .5)), ("move", 8.0, None)]

    def centre(u, p):
        return np.array(p) if p is not None else np.array([.5 + .25 * np.sin(2 * np.pi * 1.2 * u), .5 + .1 * np.sin(2 * np.pi * .7 * u)])

    t0 = t
    for name, dur, p in phases:
        for cam, fps in (("rgb", 30.0), ("ir", 20.0)):
            for ti in np.arange(t, t + dur, 1 / fps):
                c = centre(ti - (tau if cam == "ir" else 0) - t0, p)
                pts = c * [1, 0.75] + shape + sd * rng.standard_normal((21, 2))  # width units
                if cam == "rgb":
                    img = pts / [1, 0.75]
                else:
                    img = (0.9 * pts + 0.05 + parallax * off) / [1, 1]
                rows.append({"cam": cam, "phase": name, "t": float(ti), "wrist": img[0].tolist(), "img21": img.tolist(), "score": 0.9})
        t += dur
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps(head) + "\n" + "\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_consistent_cameras_agree(tmp_path):
    o = cc.check(synth(tmp_path))
    assert abs(o["offset_ms"] - 40) <= 15
    assert o["maps"]["homography"]["still"]["median_px"] < 6 and o["verdict"]["agree"]


def test_node_dependent_disagreement_is_reported(tmp_path):
    o = cc.check(synth(tmp_path, parallax=1.0))
    assert not o["verdict"]["agree"]
    assert "DISAGREE" in cc.report(o)


def test_guided_run_collects_phases_and_reports(tmp_path):
    from types import SimpleNamespace as NS

    from kineticcomputing.interface.calibrun import LEAD, CalibRun

    src = synth(tmp_path)
    head, rows = fb.load(src)
    cams = [NS(tag="0:RGB", grey=False), NS(tag="2:IR", grey=True)]
    run = CalibRun(cams, 0.0, {"0:RGB": RGB, "2:IR": IR}, save_to=str(tmp_path / "out.jsonl"))
    assert "get ready" in run.status(0.5) and run.phase(0.5)[1] == "calib0"
    # replay the synthetic hands through the app hook, on a clock whose phases follow the run's own schedule
    by_phase = {}
    for r in rows:
        by_phase.setdefault(r["phase"], []).append(r)
    for i, (name, dur, _) in enumerate(run.protocol):
        t0 = run.ends[i] - dur
        base = min(r["t"] for r in by_phase[name])
        for r in by_phase[name]:
            tag = "0:RGB" if r["cam"] == "rgb" else "2:IR"
            now = t0 + (r["t"] - base)
            if now < run.ends[i]:
                run.feed_hands(tag, r["t"], [np.array(r["img21"])], now)
    run.feed_hands("0:RGB", 1.0, [np.zeros((21, 2))], 0.5)  # inside the get-ready lead: dropped
    assert not any(r["t"] == 1.0 for r in run.rows)
    assert run.done(run.ends[-1] + 0.1) and LEAD > 0
    line = run.finish()
    assert line.startswith("calibration done: AGREE") and "px" in line and (tmp_path / "out.jsonl").exists()
    assert run.full_report().startswith("pairs for the fit")
