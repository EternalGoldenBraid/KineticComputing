"""Docs clips of the flux parameters (WP7.13): one scripted synthetic motion per input graph, one parameter varied at a time.

    uv run python -m kineticcomputing.interface.param_clips --out docs/public/clips --page docs/work-packages/wp7-13-flux-parameters.md

Each clip puts three (or two) cube views side by side. The motion, the sphere start and every other parameter are identical,
so a difference between panels is the parameter. The motions are synthetic frames (no camera, no user data). The numbers
are read from the same simulation that is rendered. Needs `ffmpeg` on the PATH for mp4 encoding.
"""

import argparse
import copy
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .controlmode import Flux
from .controls import PARAM_DOC
from .slotstate import slots_of
from .devpanel import Script
from .face import FaceFrame
from .face_input import FACE_NODES, TEMPLATE, FaceInput
from .hand import HandFrame
from .hand_input import HandInput
from .physics import Sphere
from .pose_control import AvatarInput, PoseToForce

T_END, FPS, PANEL, HEAD, FOOT = 5.0, 15, 240, 30, 34
F_REF = 2.5  # |F| of the top colour, fixed so brightness is comparable across panels

SWEEPS = {  # parameter -> values (low, default, high); a bool or a choice has its own list
    "kappa": [2.0, 8.0, 24.0],
    "tau_s": [0.2, 0.6, 2.0],
    "sigma": [0.1, 0.3, 0.8],
    "diffuse": [0.0, 0.3, 1.5],
    "substrate": ["uniform", "spatial"],
    "rho": [0.0, 0.5, 2.0],
    "gamma_s": [0.5, 1.0, 3.0],
    "k_s": [0.0, 0.6, 3.0],
    "c": [0.0, 0.4, 1.5],
    "dynamics": ["first", "second"],
    "mouth": [False, True],
}
PARAMS_OF = {"pose": ["kappa", "tau_s", "sigma", "diffuse", "substrate"], "hand": ["kappa", "tau_s", "sigma", "c"],
             "face": ["kappa", "tau_s", "sigma", "mouth"],
             "swipes": ["dynamics", "rho", "gamma_s", "k_s"]}


def smooth(t, t0, t1):
    return float(np.clip((t - t0) / (t1 - t0), 0.0, 1.0))


@dataclass
class Motion:
    name: str
    title: str
    phases: list  # (t0, t1, label)
    inp: object
    push: object  # callable(t): feed one synthetic frame to the input
    mouth: bool = False  # the motion opens the mouth (face)


def pose_motion() -> Motion:
    inp = AvatarInput(None, PoseToForce(mirror=True), script=Script("lift:1.0-2.0,lower:3.0-4.0"))
    return Motion("pose", "pose (33 nodes): both hands up 1-2 s, down 3-4 s", [(1, 2, "hands up"), (3, 4, "hands down")], inp,
                  lambda t: inp.sample(None, None, t))


def hand_motion() -> Motion:
    inp = HandInput(mirror=True)
    fan = np.zeros((21, 2))
    for k in range(1, 21):  # fingers fanned above the wrist
        f, j = divmod(k - 1, 4)
        a = (f - 2) * 0.3
        fan[k] = (0.03 * (j + 1) + 0.02) * np.array([np.sin(a), -np.cos(a)])
    fan[9] = (0.0, -0.1)  # hand size 0.1

    def push(t):
        x = 0.5 + 0.12 * (smooth(t, 1.0, 1.6) - smooth(t, 3.0, 3.6))
        inp.push(HandFrame(t, np.zeros((21, 3)), np.full(21, 0.9), 0.0, fan + [x, 0.6]))
    return Motion("hand", "hand (21 nodes): sweep to image-right 1-1.6 s, back 3-3.6 s (mirror on: the sphere goes left first)", [(1, 1.6, "sweep to image-right"), (3, 3.6, "sweep back")], inp, push)


def face_motion() -> Motion:
    inp = FaceInput(mirror=True)
    base = np.zeros((478, 3))
    base[list(FACE_NODES), :2] = TEMPLATE

    def push(t):
        lm = base.copy()
        lm[:, 1] += 0.04 * (smooth(t, 1.0, 1.3) - smooth(t, 1.5, 1.8))  # nod: head down then up (image y is down)
        lm[:, 0] += 0.04 * np.sin(2 * np.pi * 2 * (t - 3.0)) * (3.0 <= t < 4.0)  # shake: two cycles
        jaw = 0.8 if 0.9 <= t < 1.9 else 0.0  # the mouth is open during the nod
        inp.push(FaceFrame(t, lm, None, {"jawOpen": jaw}, 0.0))
    return Motion("face", "face (23 nodes): nod 1-1.8 s, shake 3-4 s", [(1, 1.8, "nod"), (3, 4, "shake")], inp, push, mouth=True)


def swipes_motion() -> Motion:
    """Four left-to-right swipes, each fast out (0.25 s) and slow back (0.75 s), one per second: does the medium build up?"""
    inp = HandInput(mirror=True)
    shape = np.zeros((21, 2))
    for k in range(1, 21):
        f, j = divmod(k - 1, 4)
        a = (f - 2) * 0.3
        shape[k] = (0.03 * (j + 1) + 0.02) * np.array([np.sin(a), -np.cos(a)])
    shape[9] = (0.0, -0.1)

    def push(t):
        ph = (t - 0.5) % 1.0 if 0.5 <= t < 4.5 else 0.0
        out = smooth(ph, 0.0, 0.25) - smooth(ph, 0.25, 1.0)
        inp.push(HandFrame(t, np.zeros((21, 3)), np.full(21, 0.9), 0.0, shape + [0.4 + 0.2 * out, 0.6]))
    return Motion("swipes", "hand (21 nodes): four swipes to image-right, 0.25 s out and 0.75 s back, one per second from 0.5 s",
                  [(0.5 + k, 1.5 + k, f"swipe {k + 1}") for k in range(4)], inp, push)


MOTIONS = {"pose": pose_motion, "hand": hand_motion, "face": face_motion, "swipes": swipes_motion}


def simulate(motion: str, param: str, value) -> dict:
    """One run: the named motion with only `param` set to `value`. Returns the summary numbers and per-frame snapshots."""
    m = MOTIONS[motion]()
    fx, sphere = Flux(), Sphere()
    use_mouth = False
    if motion == "swipes":
        fx.substrate = "uniform"  # one force everywhere, so the sphere stays in the field however far it is pushed
    if param == "mouth":
        use_mouth = bool(value)
    else:
        if param == "tau_s":
            fx.dynamics = "first"  # tau_s is the first-order law's memory
        setattr(fx, param, value)
    snaps, trail, forces, ys, xs, path, prev = [], [], [], [], [], 0.0, sphere.r.copy()
    steps, frame_every = round(T_END / sphere.dt), round(1 / FPS / sphere.dt)
    push_every = round(1 / 30 / sphere.dt)
    for k in range(steps):
        t = k * sphere.dt
        if k % push_every == 0:
            m.push(t)
        fx.gain_mod = 1.0 + 2.0 * m.inp.mouth_open if use_mouth else 1.0
        fx.tick(slots_of(m.inp), sphere.dt)
        fx.felt = fx.force(sphere.r)
        sphere.step(fx.felt)
        path += float(np.linalg.norm(sphere.r - prev))
        prev = sphere.r.copy()
        forces.append(float(np.linalg.norm(fx.felt)))
        ys.append(float(sphere.r[1]))
        xs.append(float(sphere.r[0]))
        if k % frame_every == 0:
            trail.append(sphere.r.copy())
            snaps.append({"t": t, "flux": copy.deepcopy(fx), "r": sphere.r.copy(), "trail": list(trail[-40:]), "F": fx.felt.copy()})
    ts = np.arange(len(forces)) * sphere.dt
    phase_peaks = [round(max(f for t, f in zip(ts, forces) if p0 <= t < p1), 2) for p0, p1, _ in m.phases]
    return {"phase_peaks": phase_peaks, "peak_force": max(forces), "y_min": min(ys), "y_max": max(ys), "x_min": min(xs), "x_max": max(xs), "path": path,
            "snaps": snaps, "motion": m}


def label(param, value) -> str:
    default = {"substrate": "spatial", "mouth": False, "dynamics": "second"}.get(param, getattr(Flux(), param, None))
    shown = ("on" if value else "off") if isinstance(value, bool) else f"{value:g}" if not isinstance(value, str) else value
    return f"{param} = {shown}" + ("  (default)" if value == default else "")


def render_frame(pg, runs, labels, i, motion: Motion, fonts):
    """One video frame: header, the views side by side, numbers under each. `runs` are simulate() results."""
    from .app import Camera, C_SPHERE, C_FORCE
    from .fluxview import draw_slice

    small, tiny = fonts
    n = len(runs)
    surf = pg.Surface((PANEL * n + 6 * (n + 1), HEAD + PANEL + FOOT + 22))
    surf.fill((14, 16, 20))
    t = runs[0]["snaps"][i]["t"]
    phase = next((p[2] for p in motion.phases if p[0] <= t < p[1]), "")
    surf.blit(small.render(f"synthetic motion, not user data   t {t:3.1f} s   {phase}", True, (255, 213, 79)), (8, surf.get_height() - 20))
    for k, (run, text) in enumerate(zip(runs, labels)):
        s = run["snaps"][i]
        x0 = 6 + k * (PANEL + 6)
        view = surf.subsurface(pg.Rect(x0, HEAD, PANEL, PANEL))
        view.fill((20, 24, 30))
        cam = Camera((PANEL, PANEL), dist=3.3)
        c = [np.array([a, b, d]) for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]
        for p in range(8):
            for q in range(p + 1, 8):
                if np.sum(np.abs(c[p] - c[q])) == 2:
                    pg.draw.line(view, (90, 96, 106), cam.project(c[p])[0], cam.project(c[q])[0], 1)
        fx = s["flux"]
        if fx.substrate == "spatial" or fx.substrate == "uniform":
            draw_slice(pg, view, cam, fx.force, 2, s["r"][2], F_REF, fx.n, tiny, arrows=7, legend=False)
        if fx.nodes is not None:
            for nd in fx.nodes[fx.nodes_ok]:
                pg.draw.circle(view, (170, 175, 185), cam.project(nd)[0], 2)
        pts = [cam.project(p)[0] for p in s["trail"]]
        if len(pts) > 1:
            pg.draw.lines(view, (60, 130, 170), False, pts, 2)
        sp, ss, _ = cam.project(s["r"])
        pg.draw.circle(view, C_SPHERE, sp, max(3, int(0.08 * ss)))
        if np.linalg.norm(s["F"]) > 1e-6:
            pg.draw.line(view, C_FORCE, sp, cam.project(s["r"] + 0.12 * s["F"])[0], 3)
        surf.blit(small.render(text, True, (230, 230, 230)), (x0 + 4, 6))
        surf.blit(tiny.render(f"|F| {np.linalg.norm(s['F']):4.1f}   sphere y {s['r'][1]:+.2f}", True, (200, 205, 215)), (x0 + 4, HEAD + PANEL + 4))
        surf.blit(tiny.render(f"peak |F| {run['peak_force']:.1f}   path {run['path']:.2f}", True, (140, 150, 165)), (x0 + 4, HEAD + PANEL + 20))
    return surf


def encode(frames: list[bytes], size, path: Path):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "30", "-preset", "slow", "-movflags", "+faststart", str(path)]
    subprocess.run(cmd, input=b"".join(frames), check=True)


def make_clip(pg, motion: str, param: str, out: Path | None) -> dict:
    values = SWEEPS[param]
    runs = [simulate(motion, param, v) for v in values]
    labels = [label(param, v) for v in values]
    fonts = (pg.font.SysFont("dejavusans", 15, bold=True), pg.font.SysFont("dejavusans", 12))
    frames, size = [], None
    n = len(runs[0]["snaps"]) if out is not None else 1
    for i in range(n):
        surf = render_frame(pg, runs, labels, i, runs[0]["motion"], fonts)
        size = surf.get_size()
        frames.append(pg.image.tostring(surf, "RGB"))
    name = f"{param}-{motion}.mp4"
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        encode(frames, size, out / name)
    rows = [{"value": v, "label": lab, **{k: round(r[k], 3) for k in ("peak_force", "y_min", "y_max", "x_min", "x_max", "path")}, "phase_peaks": r["phase_peaks"]}
            for v, lab, r in zip(values, labels, runs)]
    return {"param": param, "motion": motion, "clip": name, "rows": rows}


NOTES = {  # what the numbers of this run show, written next to them; update if the motions or defaults change
    "kappa": "Force grows with kappa but less than in proportion once motion saturates and the sphere meets the cube walls.",
    "sigma": "sigma changes the force scale as well as the spread: a wider kernel makes more nodes overlap and add, so peak force rises (hand: about 1 to 8).",
    "diffuse": "In these motions the effect is small (peak force and path agree within a few percent): diffusion mostly blurs fine structure of the field.",
    "substrate": "Uniform applies the mean motion everywhere, so the sphere feels the gesture wherever it is; spatial only where the nodes are, so a sphere far from the body feels less.",
    "mouth": "An open mouth (jawOpen 0.8 during the nod) raises kappa to 2.6 times; the clip shows the larger force.",
    "dynamics": "First order tracks the gesture and is flat from swipe to swipe (about 2.7 to 3.4 in the table); second order starts slower and builds up (0.8 to 5.5): repeated swipes accumulate.",
    "rho": "More inertia delays the response and lets repeated swipes keep adding (rho 2: 0.3 to 4.8); rho 0 is exactly the first-order law.",
    "gamma_s": "Less damping lets momentum survive between swipes, so the build-up is larger (0.5: up to 7.2); more damping flattens it.",
    "k_s": "Restoring pulls the field back to zero: with k_s 0 momentum is free and keeps growing (up to 12.6 here); with 3 the field relaxes and no build-up is seen. Uniform substrate in these clips.",
    "c": "Wave speed lets the medium carry the disturbance away from the nodes: a fast medium (1.5) spreads and weakens the push at the sphere; 0 keeps it local. Spatial substrate.",
    "tau_s": "First-order law only (dynamics set to first for this clip). Longer memory gives a larger and longer push from the same gesture; the opposite motion later has to undo a larger stored momentum.",
}


def page(results: list[dict], clip_url: str = "/clips") -> str:
    """The docs page text, built from the same results and PARAM_DOC as the panel."""
    d = Flux()
    out = ["""---
parent: work-packages/wp7-13-body-flux-force
nav: "Flux parameters (demos)"
status: active
owner: ux-testbench
issue: 13
date: 2026-12-23
---

# Flux parameters, one at a time

What each panel parameter of the flux force does ([WP7.13](/work-packages/wp7-13-body-flux-force)), shown with short clips.

**Everything here is a synthetic-motion demo, not user data.** Each clip replays one scripted motion through the real flux code (`controlmode.Flux`) and the real sphere physics. Only one parameter changes per clip (low / default / high); the motion, the sphere start (the centre, at rest) and all other parameters are identical. The cube shows the field on the slice through the sphere (arrows and heat: colour = |F|, with the same colour scale in every panel), the grey dots are the skeleton nodes, the blue line the sphere's recent path, and the red line the force on the sphere.

Regenerate with `uv run python -m kineticcomputing.interface.param_clips --out docs/public/clips --page docs/work-packages/wp7-13-flux-parameters.md` (needs `ffmpeg`).

**Limits.** The motions are idealised: clean, noise-free, 30 frames per second, with no tracking dropouts. The numbers are one run each, not a statistic, and depend on the motion. Rank the parameters by what you see, not by the digits. The sphere bounces off the cube walls (restitution 0.5), which clips the largest values. Whether a value feels right to a person is not tested here. `inject` (the per-node injection weight) is not a panel parameter and is not swept.

Numbers per row: peak |F| is the largest force on the sphere; y and x are the sphere's lowest and highest position (cube units, walls at ±0.92); path is the distance the sphere travelled in 5 s.
"""]
    by = {}
    for r in results:
        by.setdefault(r["param"], []).append(r)
    for param, rs in by.items():
        unit, effect = PARAM_DOC[param]
        default = {"substrate": "spatial", "mouth": "off", "dynamics": "second"}.get(param) or f"{getattr(d, param):g}"
        rng = " / ".join(str(v if not isinstance(v, bool) else ("on" if v else "off")) for v in SWEEPS[param])
        out.append(f"\n## {param}\n\n- Meaning: {effect}.\n- Unit: {unit}. Default: {default}. Values in the clips: {rng}.\n- Reading: {NOTES[param]}\n")
        for r in rs:
            out.append(f"\n### {r['motion']} motion\n\nMotion: {MOTIONS[r['motion']]().title}.\n\n<video controls loop muted src=\"{clip_url}/{r['clip']}\"></video>\n")
            sw = r["motion"] == "swipes"
            out.append("\n| value | peak \\|F\\| | y min | y max | x min | x max | path |" + (" peak \\|F\\| in swipes 1 / 2 / 3 / 4 |" if sw else "") + "\n|---|---|---|---|---|---|---|" + ("---|" if sw else "") + "\n")
            for w in r["rows"]:
                out.append(f"| {w['label']} | {w['peak_force']:.1f} | {w['y_min']:+.2f} | {w['y_max']:+.2f} | {w['x_min']:+.2f} | {w['x_max']:+.2f} | {w['path']:.2f} |"
                           + (" " + " / ".join(f"{q:.1f}" for q in w["phase_peaks"]) + " |" if sw else "") + "\n")
    return "".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="docs/public/clips")
    ap.add_argument("--page", default="", help="also write the docs page to this path")
    ap.add_argument("--only", default="", help="a parameter name, or motion name, to render")
    ap.add_argument("--no-video", action="store_true", help="simulate and write numbers only")
    a = ap.parse_args(argv)
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame as pg

    pg.init()
    out, results = Path(a.out), []
    for motion, params in PARAMS_OF.items():
        for param in params:
            if a.only and a.only not in (motion, param):
                continue
            results.append(make_clip(pg, motion, param, None if a.no_video else out))
            print(results[-1]["clip"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(results, indent=1))
    if a.page:
        Path(a.page).write_text(page(results))
    pg.quit()


if __name__ == "__main__":
    main()
