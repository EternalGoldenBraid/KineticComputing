"""WP7.7 benchmark: sphere-control quality and compute versus the number of interpreted nodes (synthetic, no camera).

    uv run python -m kineticcomputing.experiments.subgraph_bench --seeds 10 --out docs/public/exp/adaptive-subgraph

Scripted motion (still, up, right, toward, each held then returned) is rendered either as pose landmarks (the pose
subgraph presets) or as hand21 image landmarks (the hand-model preset) and fed to the unchanged PoseToForce mapper.
Noise levels are assumptions, not measurements (see NOISE). Metrics per movement segment: latency (10 % of plateau),
acquisition time (90 % of plateau), overshoot (peak over plateau), plus mapper compute per frame.
A second scenario hides hips and legs mid-sequence to compare fixed subgraphs with the selector.
"""

import argparse
import json
import time
from pathlib import Path
from unittest import mock

import numpy as np

from ..interface import pose_control
from ..interface.graph import HAND_SUBGRAPH, POSE_SUBGRAPHS, HandNormaliser, SubgraphSelector
from ..interface.hand import HandFrame
from ..interface.pose import R_WRIST, PoseFrame, normalise
from ..interface.pose_control import PoseToForce, scripted_motion

SW, HAND_M, CAM_M = 0.4, 0.09, 1.0  # shoulder width, hand length, camera distance (m); assumed
IMG_PER_M = 0.5  # image-height units per metre at the camera distance; assumed
NOISE = {"pose": 0.008, "hand_img": 0.0004}  # per-coordinate SD: pose in m, hand in image units (hand ~10x steadier)
AXES = {"up": 1, "right": 0, "toward": 2}
SUBS = {s.name: s for s in POSE_SUBGRAPHS}
CONDITIONS = ["full_body", "upper_body", "hand_torso", "hand_torso_nohips", "hand21"]
LABEL = {
    "full_body": "subgraph: full_body", "upper_body": "subgraph: upper_body", "hand_torso": "subgraph: hand_torso",
    "hand_torso_nohips": "subgraph: hand_torso_nohips",
    "hand21": "subgraph: hand21 (hand model)", "adaptive": "subgraph: adaptive selector",
}


def noisy_pose(frames, rng, sigma):
    return [PoseFrame(f.t, f.lm + sigma * rng.standard_normal(f.lm.shape), f.vis, f.latency_ms) for f in frames]


def hand_frames(frames, rng, sigma):
    """Hand21 image landmarks from the scripted wrist offset: x right, y image-down, size from camera distance."""
    rest = frames[0].lm[R_WRIST]
    shape = np.zeros((21, 2))
    shape[9] = [0.0, -HAND_M * IMG_PER_M]  # middle MCP above the wrist
    out = []
    for f in frames:
        off = f.lm[R_WRIST] - rest  # estimator frame: +x image right, +y down, +z away
        size = CAM_M / (CAM_M + off[2])
        img = 0.5 + shape * size + off[:2] * IMG_PER_M + sigma * rng.standard_normal((21, 2))
        out.append(HandFrame(f.t, np.zeros((21, 3)), np.full(21, 0.9), 0.0, img))
    return out


def run(norm_fn, wrist_idx, frames):
    """Force trajectory (n, 3) and mean compute per frame (us) of the unchanged mapper with a given normaliser."""
    m = PoseToForce(wrist=wrist_idx)
    out, wr, t0 = [], [], time.perf_counter()
    with mock.patch.object(pose_control, "normalise", norm_fn):
        for f in frames:
            out.append(m.update(f))
            wr.append(np.full(3, np.nan) if m.wrist_xyz is None else m.wrist_xyz)
    us = (time.perf_counter() - t0) / len(frames) * 1e6
    run.wrist = np.array(wr)  # filtered wrist position before the dead zone
    return np.array(out), us


def segment_metrics(force, ts, segs, gain=6.0):
    res = {}
    for name, a, b in segs:
        k, sel = AXES[name], (ts >= a) & (ts < b)
        x = np.abs(force[sel, k])
        plateau = float(np.mean(x[int(0.6 * len(x)):]))
        if plateau < 0.2 * gain:
            res[name] = dict(latency_ms=np.nan, acquisition_ms=np.nan, overshoot_pct=np.nan, plateau=plateau)
            continue
        tt = ts[sel] - a
        res[name] = dict(latency_ms=1e3 * float(tt[np.argmax(x >= 0.1 * plateau)]),
                         acquisition_ms=1e3 * float(tt[np.argmax(x >= 0.9 * plateau)]),
                         overshoot_pct=100 * max(float(x.max()) - plateau, 0) / plateau, plateau=plateau)
    return res


def condition_run(cond, frames, hframes):
    if cond == "hand21":
        return run(HandNormaliser(unit_sw=HAND_M / SW), 0, hframes), HAND_SUBGRAPH.n
    sub = SUBS[cond]
    idx = sub.nodes.index(R_WRIST)

    def fn(fr, sub=sub):
        return sub.normalise(fr.lm) if fr.lm is not None and sub.usable(fr.vis) else None
    return run(fn, idx, frames), sub.n


def drop_scenario(frames, drop_t, hips_legs=range(23, 33)):
    out = []
    for f in frames:
        if f.t >= drop_t and f.vis is not None:
            v = f.vis.copy()
            v[list(hips_legs)] = 0.0
            f = PoseFrame(f.t, f.lm, v, f.latency_ms)
        out.append(f)
    return out


def adaptive_run(frames):
    sel = SubgraphSelector()
    state = {"sub": None, "switches": 0}

    def fn(fr):
        sub = sel.update(fr.vis)
        if sub is not state["sub"] and state["sub"] is not None:
            state["switches"] += 1
        state["sub"] = sub
        if sub is None or fr.lm is None:
            return None
        full = np.zeros((33, 3))
        full[list(sub.nodes)] = sub.normalise(fr.lm)
        return full

    force, us = run(fn, R_WRIST, frames)
    return force, us, state["switches"]


def main(seeds: int, out: Path):
    base, segs = scripted_motion()
    ts = np.array([f.t for f in base])
    drop_t = segs[0][1] + 0.3  # hips and legs vanish during the first movement
    res = {"conditions": {}, "drop": {}, "n": seeds, "noise": NOISE}
    per = {c: {"seg": [], "us": [], "still": []} for c in CONDITIONS}
    n_nodes = {}
    dropd = {c: [] for c in ("full_body", "upper_body", "adaptive")}
    switches = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        frames = noisy_pose(base, rng, NOISE["pose"])
        hframes = hand_frames(base, rng, NOISE["hand_img"])
        for c in CONDITIONS:
            (force, us), n_nodes[c] = condition_run(c, frames, hframes)
            per[c]["seg"].append(segment_metrics(force, ts, segs))
            per[c]["us"].append(us)
            calm = (ts >= 1.0) & (ts < segs[0][1])  # after calibration, before the first movement
            per[c]["still"].append(float(np.mean(np.std(run.wrist[calm], axis=0))))
        ref, _ = condition_run("upper_body", frames, hframes)[0]
        dropped = drop_scenario(frames, drop_t)
        for c in dropd:
            if c == "adaptive":
                force, _, sw = adaptive_run(dropped)
                switches.append(sw)
            else:
                (force, _), _ = condition_run(c, dropped, hframes)
            dropd[c].append(dict(rmse=float(np.sqrt(np.mean((force - ref) ** 2)))))
    for c in CONDITIONS:
        entry = {"nodes": n_nodes[c], "compute_us": _ms(per[c]["us"]), "still_wrist_sd": _ms(per[c]["still"])}
        for seg in AXES:
            for key in ("latency_ms", "acquisition_ms", "overshoot_pct"):
                entry[f"{seg}.{key}"] = _ms([s[seg][key] for s in per[c]["seg"]])
        res["conditions"][c] = entry
    for c, rows in dropd.items():
        res["drop"][c] = {k: _ms([r[k] for r in rows]) for k in ("rmse",)}
    res["drop"]["adaptive"]["switches"] = _ms(switches)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    figures(res, out)
    return res


def figures(res, out: Path):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from ..palette import BG, COLOUR, FG, GRID

    conds = res["conditions"]
    n = res["n"]
    x = [f"{c}<br>({conds[c]['nodes']} nodes)" for c in CONDITIONS]
    cols = [COLOUR[LABEL[c]] for c in CONDITIONS]
    fig = make_subplots(rows=2, cols=2, subplot_titles=(
        f"Still: wrist SD (shoulder widths), n={n}", f"Acquisition time (up), ms, n={n}",
        f"Mapper compute per frame, us, n={n}", f"Hips/legs hidden: force RMSE, n={n}"))

    def bars(key, row, col, name=None, show=False):
        fig.add_bar(x=x, y=[conds[c][key]["mean"] for c in CONDITIONS], name=name or key, showlegend=show,
                    error_y=dict(type="data", array=[conds[c][key]["sd"] for c in CONDITIONS], color=FG),
                    marker_color=cols, row=row, col=col,
                    hovertemplate="%{x}<br>%{y:.3g}<extra>" + (name or key) + "</extra>")

    bars("still_wrist_sd", 1, 1)
    bars("up.acquisition_ms", 1, 2, "up")
    bars("compute_us", 2, 1)
    drop = res["drop"]
    dn = ["full_body", "upper_body", "adaptive"]
    fig.add_bar(x=[d.replace("_", " ") for d in dn], y=[drop[d]["rmse"]["mean"] for d in dn], showlegend=False,
                error_y=dict(type="data", array=[drop[d]["rmse"]["sd"] for d in dn], color=FG),
                marker_color=[COLOUR[LABEL[d]] for d in dn], row=2, col=2,
                hovertemplate="%{x}: %{y:.3g}<extra></extra>")
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=760, font=dict(color=FG),
                      margin=dict(l=60, r=20, t=60, b=60))
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    fig.write_html(out / "summary.html", include_plotlyjs="directory", full_html=True)


def _ms(vals):
    v = np.array(vals, float)
    ok = v[~np.isnan(v)]
    return {"mean": float(ok.mean()) if len(ok) else None, "sd": float(ok.std(ddof=1)) if len(ok) > 1 else 0.0, "n": int(len(ok))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("docs/public/exp/adaptive-subgraph"))
    a = ap.parse_args()
    r = main(a.seeds, a.out)
    for c, e in r["conditions"].items():
        print(c, e["nodes"], "compute us", round(e["compute_us"]["mean"], 1), "up acq ms",
              e["up.acquisition_ms"]["mean"], "overshoot", e["up.overshoot_pct"]["mean"])
    print(json.dumps(r["drop"], indent=1))
