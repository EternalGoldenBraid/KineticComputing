"""Timestamped pose frames: log format, normalisation and replay. No camera or estimator imports.

Log: JSON lines. Line 1 is a header {"format": "pose-log-v1", ...}; each next line is one frame
{"t": seconds since start, "lm": [[x, y, z] x 33] or null, "vis": [v x 33] or null, "latency_ms": float}.
Landmarks are the estimator's world coordinates in metres (MediaPipe layout, 33 points).
`lm` is null when no person was detected: gaps are kept, not interpolated.
No image data is ever stored.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

N_LM = 33
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_WRIST, R_WRIST, NOSE = 11, 12, 23, 24, 15, 16, 0
HEADER = {"format": "pose-log-v1", "landmarks": N_LM, "units": "metres, estimator world frame"}


@dataclass
class PoseFrame:
    t: float
    lm: np.ndarray | None  # (33, 3) or None when nothing was detected
    vis: np.ndarray | None  # (33,)
    latency_ms: float = 0.0


def normalise(frame: PoseFrame, min_vis: float = 0.5) -> np.ndarray | None:
    """Body-relative pose: origin at the shoulder midpoint, unit = shoulder width, y up, z toward the camera.

    The shoulder midpoint (not the hips) is the origin because a laptop camera sees the upper body only.
    Returns None (missing) when a shoulder is not visible enough or the scale is degenerate.
    The estimator's frame has y down and z away from the camera; both are flipped here.
    """
    if frame.lm is None or frame.vis is None:
        return None
    if np.any(frame.vis[[L_SHOULDER, R_SHOULDER]] < min_vis):
        return None
    lm = frame.lm
    origin = 0.5 * (lm[L_SHOULDER] + lm[R_SHOULDER])
    scale = float(np.linalg.norm(lm[L_SHOULDER] - lm[R_SHOULDER]))
    if scale < 1e-3:
        return None
    return (lm - origin) / scale * np.array([1.0, -1.0, -1.0])


def write_log(path: Path, frames, extra: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write(json.dumps({**HEADER, **(extra or {})}) + "\n")
        for fr in frames:
            f.write(json.dumps({
                "t": round(fr.t, 4),
                "lm": None if fr.lm is None else np.round(fr.lm, 5).tolist(),
                "vis": None if fr.vis is None else np.round(fr.vis, 3).tolist(),
                "latency_ms": round(fr.latency_ms, 2),
            }) + "\n")


def read_log(path: Path) -> tuple[dict, list[PoseFrame]]:
    with Path(path).open() as f:
        header = json.loads(f.readline())
        if header.get("format") != HEADER["format"]:
            raise ValueError(f"unsupported pose log format: {header.get('format')}")
        frames = []
        for line in f:
            d = json.loads(line)
            lm = None if d["lm"] is None else np.asarray(d["lm"], float)
            vis = None if d["vis"] is None else np.asarray(d["vis"], float)
            frames.append(PoseFrame(d["t"], lm, vis, d.get("latency_ms", 0.0)))
    return header, frames


def replay(frames: list[PoseFrame], speed: float = 1.0, realtime: bool = True) -> Iterator[PoseFrame]:
    """Yield frames on their recorded clock (scaled by `speed`); realtime=False yields immediately."""
    t0 = time.perf_counter()
    for fr in frames:
        if realtime:
            wait = fr.t / speed - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)
        yield fr


def summary(frames: list[PoseFrame]) -> dict:
    """Missing-data rate, frame rate and latency, the observables listed for WP7.2."""
    n = len(frames)
    if n < 2:
        return {"frames": n}
    ts = np.array([f.t for f in frames])
    lat = np.array([f.latency_ms for f in frames])
    miss = sum(normalise(f) is None for f in frames)
    return {
        "frames": n,
        "duration_s": float(ts[-1] - ts[0]),
        "fps": float((n - 1) / (ts[-1] - ts[0])),
        "missing_rate": miss / n,
        "latency_ms_p50": float(np.percentile(lat, 50)),
        "latency_ms_p95": float(np.percentile(lat, 95)),
    }


def synthetic_log(seconds: float = 6.0, fps: float = 30.0, seed: int = 0, gap=(2.0, 2.5)) -> list[PoseFrame]:
    """A made-up standing figure with a waving right arm, in the estimator frame. For tests, not data."""
    rng = np.random.default_rng(seed)
    base = np.zeros((N_LM, 3))
    base[NOSE] = [0, -0.65, 0]
    base[L_SHOULDER], base[R_SHOULDER] = [0.2, -0.45, 0], [-0.2, -0.45, 0]
    base[L_HIP], base[R_HIP] = [0.1, 0, 0], [-0.1, 0, 0]
    base[L_WRIST] = [0.25, -0.1, 0]
    frames = []
    for k in range(int(seconds * fps)):
        t = k / fps
        if gap[0] <= t < gap[1]:
            frames.append(PoseFrame(t, None, None, 0.0))
            continue
        lm = base + 0.002 * rng.standard_normal(base.shape)
        lm[R_WRIST] = [-0.3 + 0.1 * np.sin(2 * np.pi * t), -0.7 + 0.1 * np.cos(2 * np.pi * t), -0.05]
        frames.append(PoseFrame(t, lm, np.full(N_LM, 0.95), 25.0 + 3 * rng.random()))
    return frames
