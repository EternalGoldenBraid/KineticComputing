"""Minimal BVH reader with forward kinematics to 3-D joint positions."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Motion:
    names: list[str]
    parents: list[int]  # -1 for the root
    positions: np.ndarray  # (T, J, 3), BVH native units
    fps: float


def _rot(axis: str, deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "X":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "Y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def load_bvh(path: str) -> Motion:
    with open(path) as f:
        tokens = f.read().split("\n")
    names: list[str] = []
    parents: list[int] = []
    offsets: list[np.ndarray] = []
    channels: list[list[str]] = []
    stack: list[int] = []
    i = 0
    in_end_site = False
    while i < len(tokens):
        parts = tokens[i].split()
        i += 1
        if not parts:
            continue
        if parts[0] == "MOTION":
            break
        if parts[0] in ("ROOT", "JOINT"):
            names.append(parts[1])
            parents.append(stack[-1] if stack else -1)
            channels.append([])
            offsets.append(np.zeros(3))
            stack.append(len(names) - 1)
        elif parts[:2] == ["End", "Site"]:
            in_end_site = True
        elif parts[0] == "OFFSET" and not in_end_site:
            offsets[stack[-1]] = np.array(parts[1:4], dtype=float)
        elif parts[0] == "CHANNELS":
            channels[stack[-1]] = parts[2:]
        elif parts[0] == "}":
            if in_end_site:
                in_end_site = False
            else:
                stack.pop()
    n_frames = int(tokens[i].split()[1])
    frame_time = float(tokens[i + 1].split()[2])
    data = np.array([t.split() for t in tokens[i + 2 : i + 2 + n_frames]], dtype=float)

    J = len(names)
    pos = np.zeros((n_frames, J, 3))
    for t in range(n_frames):
        col = 0
        world_rot: list[np.ndarray] = [np.eye(3)] * J
        for j in range(J):
            local_t = offsets[j].copy()
            rot = np.eye(3)
            for ch in channels[j]:
                v = data[t, col]
                col += 1
                if ch.endswith("position"):
                    local_t["XYZ".index(ch[0])] += v
                else:
                    rot = rot @ _rot(ch[0], v)
            if parents[j] < 0:
                world_rot[j] = rot
                pos[t, j] = local_t
            else:
                p = parents[j]
                world_rot[j] = world_rot[p] @ rot
                pos[t, j] = pos[t, p] + world_rot[p] @ local_t
    return Motion(names, parents, pos, 1.0 / frame_time)
