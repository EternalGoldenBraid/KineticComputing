"""Load a saved camera calibration into the 3D fuser (WP7.25 wiring; poses only, no frames).

`load_fuser3d(path, cams)` matches the saved cameras to the cameras of this run (by name and resolution via
`calibrate_online.identity_matches`; a file without identities matches by position) and returns a `Fuser3D` plus the pixel size of each
camera. The 3D posterior is projected back onto the image plane of the first camera (`project_to_plane`), which is the plane the 2D fuser,
the flux and the graph already use."""

import json
from pathlib import Path

import numpy as np

from .calibrate_online import OnlineCalibrator, identity_matches
from .fuse3d import Camera3D, Fuser3D


def load_fuser3d(path, cams, n_nodes: int = 21, sd: float = 2.0):
    """(Fuser3D, {tag: (w, h)}, text) for the cameras `cams` (objects with .tag and .name), or (None, None, reason)."""
    try:
        doc = json.loads(Path(path).read_text())
        oc = OnlineCalibrator.load(path)
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, None, f"cannot read calibration {path}: {e}"
    saved = sorted(int(k) for k in doc["cameras"])
    if len(saved) < len(cams):
        return None, None, f"calibration has {len(saved)} camera(s), the run uses {len(cams)}"
    idents = {i: oc.identities.get(i) for i in saved}
    if all(idents.values()):
        devs = [{"label": c.name, "width": idents[saved[min(k, len(saved) - 1)]]["width"], "height": idents[saved[min(k, len(saved) - 1)]]["height"], "index": getattr(c, "index", k)}
                for k, c in enumerate(cams)]
        where = identity_matches({i: idents[i] for i in saved}, devs)  # saved camera -> position among `cams`
        pos = {j: i for i, j in where.items() if j is not None}
        if len(pos) < len(cams):
            return None, None, "calibration cameras do not match the detected cameras: " + ", ".join(i["label"] for i in idents.values())
    else:
        pos = {j: saved[j] for j in range(len(cams))}  # no identities saved: by order
    st = oc.state()
    poses, sizes = {}, {}
    for j, c in enumerate(cams):
        s = st.get(pos[j])
        if s is None or s.get("pose") is None:
            return None, None, f"calibration has no pose for camera {c.tag}"
        poses[c.tag], sizes[c.tag] = s["pose"], (2 * float(s["pose"].K[0, 2]), 2 * float(s["pose"].K[1, 2]))
    models = {t: Camera3D(p, sd=sd) for t, p in poses.items()}
    return Fuser3D(n_nodes, models), sizes, f"calibration {Path(path).name}: " + ", ".join(c.tag for c in cams)


def project_to_plane(mean3: np.ndarray, pose, size) -> np.ndarray:
    """(N, 3) reference-frame positions -> (N, 2) normalised image coordinates of the camera `pose` (NaN stays NaN)."""
    return pose.project(np.asarray(mean3, float)) / np.asarray(size, float)
