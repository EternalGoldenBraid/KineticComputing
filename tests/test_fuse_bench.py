import json

import numpy as np

from kineticcomputing.interface import fuse_bench as fb


def synth(tmp_path, tau=0.06, sd_rgb=0.004, sd_ir=0.002, seed=0):
    """Synthetic paired landmarks: IR = scaled/shifted RGB view, its clock later by tau, strobing drops every 2nd IR frame."""
    rng = np.random.default_rng(seed)
    head = {"format": fb.FORMAT, "cameras": {"rgb": {"width_px": 1000.0}, "ir": {"width_px": 400.0}}}
    rows = []
    t0 = 100.0
    phases = [(f"calib{i}", 2.5, np.array([[.5, .5], [.2, .5], [.8, .5], [.5, .2], [.5, .8]][i])) for i in range(5)]
    phases += [("still", 10.0, np.array([.5, .5])), ("move", 10.0, None)]
    t = t0
    for name, dur, pos in phases:
        for cam, fps in (("rgb", 30.0), ("ir", 20.0)):
            tt = np.arange(t, t + dur, 1 / fps)
            for k, ti in enumerate(tt):
                u = (ti - t0)
                if pos is None:
                    p = np.array([.5 + .25 * np.sin(2 * np.pi * 1.2 * u), .5 + .1 * np.sin(2 * np.pi * .7 * u)])
                else:
                    p = pos
                if cam == "rgb":
                    xy, stamp, sd = p + sd_rgb * rng.standard_normal(2), ti, sd_rgb
                else:
                    u2 = ti - tau  # the event happened tau earlier than its IR stamp
                    p2 = np.array([.5 + .25 * np.sin(2 * np.pi * 1.2 * (u2 - t0)), .5 + .1 * np.sin(2 * np.pi * .7 * (u2 - t0))]) if pos is None else pos
                    xy, stamp = 0.9 * p2 + 0.05 + sd_ir * rng.standard_normal(2), ti
                det = not (cam == "ir" and k % 2)
                rows.append({"cam": cam, "phase": name, "t": float(stamp), "wrist": xy.tolist() if det else None,
                             "img21": None, "score": 0.9 if det else None})
        t += dur
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps(head) + "\n" + "\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_offset_mapping_and_weights_recovered(tmp_path):
    out = fb.analyse(synth(tmp_path))
    assert abs(out["offset_ms"] - 60) <= 10
    assert out["mapping"]["similarity"]["still_rms_px"] < 8  # px at 1000 px width; the 2-D noise of the pair alone is ~6 px
    assert out["w_invvar_ir"] > 0.6  # IR is the quieter camera
    m = out["methods"]
    assert m["fused (b) inverse variance"]["missing_move"] < m["IR alone"]["missing_move"]
