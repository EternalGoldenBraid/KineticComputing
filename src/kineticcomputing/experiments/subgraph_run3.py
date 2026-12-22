"""WP7.7: a recorded hand run (hand-bench-v1, MediaPipe hand img21) through HandNormaliser and the unchanged mapper.

    uv run python -m kineticcomputing.experiments.subgraph_run3 data/hand/run3.jsonl
Prints per phase: frames, missing, wrist SD (x, y, z in shoulder-width equivalents) and peak |wrist - neutral|.
Landmarks only; the run is a still phase then a fast wave. Not a depth test unless the run moves toward the camera.
"""

import json
import sys

import numpy as np

from ..interface.graph import HandNormaliser
from ..interface.hand import HandFrame
from ..interface.pose_control import PoseToForce


def analyse(path: str) -> dict:
    with open(path) as f:
        header = json.loads(f.readline())
        rows = [json.loads(line) for line in f]
    aspect = header["width_px"] / (header.get("height_px") or header["width_px"] * 3 / 4)
    out = {}
    for phase in ("still", "move"):
        m = PoseToForce(wrist=0, normalise_fn=HandNormaliser(aspect=aspect))
        wrist, miss, rs = [], 0, [r for r in rows if r["phase"] == phase]
        for r in rs:
            h = r["mediapipe-hand"]
            if h["img21"] is None:
                miss += 1
                frame = HandFrame(r["t"], None, None)
            else:
                frame = HandFrame(r["t"], np.zeros((21, 3)), np.full(21, h["score"]), 0.0, np.array(h["img21"]))
            m.update(frame)
            if m.wrist_xyz is not None and m.neutral is not None:
                wrist.append(m.wrist_xyz - m.neutral)
        w = np.array(wrist)
        out[phase] = {"frames": len(rs), "missing": miss, "wrist_sd": np.std(w, axis=0).round(4).tolist(),
                      "peak_abs": np.abs(w).max(axis=0).round(3).tolist()}
    return out


if __name__ == "__main__":
    print(json.dumps(analyse(sys.argv[1]), indent=1))
