"""Experiment: infer recorded motion from noisy simulated camera + IMU observations.

Reference: CMU mocap (BVH). Observations are SIMULATED from it (see sim.py).
Run: uv run python -m kineticcomputing.experiments.mocap_fusion --bvh data/cmu/02_05.bvh
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter

from ..bvh import load_bvh
from ..inference import map_estimate
from ..model import Model, Observations
from ..sim import simulate

JOINTS = ["Hips", "LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot",
          "Spine1", "Neck", "Head", "LeftArm", "LeftForeArm", "LeftHand",
          "RightArm", "RightForeArm", "RightHand"]
IMU_SITES = ["Hips", "Head", "LeftHand", "RightHand", "LeftFoot", "RightFoot", "Spine1"]
ARMS = ["LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm", "RightHand"]
LEGS = ["LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot"]
SEG = 200  # frames per segment at 30 Hz
VARIANTS = {  # name: (use_cam, use_imu, use_bone, imu_shift)
    "model: camera": (True, False, False, 0),
    "model: camera+bones": (True, False, True, 0),
    "model: camera+IMU": (True, True, False, 0),
    "model: camera+IMU+bones": (True, True, True, 0),
    "control: camera+IMU(shifted)+bones": (True, True, True, 15),
}


def load_reference(path: str):
    m = load_bvh(path)
    step = int(round(m.fps / 30))
    ids = [m.names.index(n) for n in JOINTS]
    pos = m.positions[::step][:, ids]
    names = JOINTS
    parent_of = {}
    for n in names:
        p = m.parents[m.names.index(n)]
        while p >= 0 and m.names[p] not in names:
            p = m.parents[p]
        parent_of[n] = m.names[p] if p >= 0 else None
    edges = np.array([[names.index(p), names.index(n)] for n, p in parent_of.items() if p])
    return pos, names, edges, m.fps / step


def interp_cam(obs: Observations, T: int, J: int) -> np.ndarray:
    out = np.zeros((T, J, 3))
    for j in range(J):
        sel = obs.cam_j == j
        for c in range(3):
            out[:, j, c] = np.interp(np.arange(T), obs.cam_t[sel], obs.cam_y[sel, c])
    return out


def make_obs(truth, dt, u, names, seed, shift):
    gaps = [(50, 85, np.array([names.index(n) for n in ARMS])),
            (120, 155, np.array([names.index(n) for n in LEGS]))]
    mask = np.zeros(truth.shape[:2], bool)
    for a, b, js in gaps:
        mask[a:b, js] = True
    obs = simulate(truth, dt, imu_joints=np.array([names.index(n) for n in IMU_SITES]),
                   sigma_cam=0.1 * u, sigma_imu=0.02 * u / dt**2, cam_every=3,
                   occlusions=gaps, rng=np.random.default_rng(seed), imu_shift=shift)
    return obs, mask


def run_variant(truth, edges, bone_len, dt, u, names, variant, sig, seed, interp_cache):
    use_cam, use_imu, use_bone, shift = VARIANTS[variant]
    obs, mask = make_obs(truth, dt, u, names, seed, shift)
    T, J, _ = truth.shape
    model = Model(T, J, dt, edges, bone_len, sig["dyn"], 0.1 * u, 0.02 * u / dt**2,
                  sig["bone"], obs, use_imu=use_imu, use_bone=use_bone, use_cam=use_cam)
    x0 = interp_cam(obs, T, J)
    t0 = time.perf_counter()
    est, info = map_estimate(model, x0)
    info["seconds"] = time.perf_counter() - t0
    return est, x0, mask, info


def metrics(est, truth, mask, edges, bone_len, u):
    err = np.linalg.norm(est - truth, axis=2) / u
    d = np.linalg.norm(est[:, edges[:, 1]] - est[:, edges[:, 0]], axis=2)
    return {"rmse_all": float(np.sqrt((err**2).mean())),
            "rmse_occluded": float(np.sqrt((err[mask] ** 2).mean())),
            "bone_violation": float(np.abs(d - bone_len).mean() / u)}


def tune(truth, edges, bone_len, dt, u, names, variant, s0):
    best = None
    for dyn in s0 * np.array([0.3, 1, 3]):
        for bone in u * np.array([0.02]):
            sig = {"dyn": dyn, "bone": bone}
            est, _, mask, _ = run_variant(truth, edges, bone_len, dt, u, names, variant, sig, 100, None)
            m = metrics(est, truth, mask, edges, bone_len, u)["rmse_all"]
            if best is None or m < best[0]:
                best = (m, sig)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bvh", default="data/cmu/02_05.bvh")
    ap.add_argument("--out", default="docs/public/exp/mocap-fusion")
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    pos, names, edges, fps = load_reference(a.bvh)
    dt = 1.0 / fps
    tune_seg, test_seg = pos[:SEG], pos[SEG + 32 : 2 * SEG + 32]  # disjoint, 32-frame gap
    bone_len = np.linalg.norm(pos[:, edges[:, 1]] - pos[:, edges[:, 0]], axis=2).mean(0)
    u = float(bone_len.mean())  # unit: mean bone length
    s0 = float(np.std(test_seg[2:] - 2 * test_seg[1:-1] + test_seg[:-2]))

    # Hyperparameters chosen on the tuning segment only, then fixed for the test segment.
    sigs = {v: tune(tune_seg, edges, bone_len, dt, u, names, v, s0) for v in VARIANTS}

    rows, first = {}, {}
    for v in VARIANTS:
        ms = []
        for s in range(a.seeds):
            est, x0, mask, info = run_variant(test_seg, edges, bone_len, dt, u, names, v, sigs[v], 1000 + s, None)
            ms.append({**metrics(est, test_seg, mask, edges, bone_len, u), **info})
            if s == 0:
                first[v], first["raw"], first["mask"] = est, x0, mask
        rows[v] = ms
    base = []
    for s in range(a.seeds):
        obs, mask = make_obs(test_seg, dt, u, names, 1000 + s, 0)
        raw = interp_cam(obs, *test_seg.shape[:2])
        sg = savgol_filter(raw, 9, 2, axis=0)
        base.append({"raw camera (interpolated)": metrics(raw, test_seg, mask, edges, bone_len, u),
                     "baseline: Savitzky-Golay": metrics(sg, test_seg, mask, edges, bone_len, u)})
        if s == 0:
            first["sg"] = sg
    for k in ("raw camera (interpolated)", "baseline: Savitzky-Golay"):
        rows[k] = [b[k] for b in base]

    summary = {k: {m: [float(np.mean([r[m] for r in v])), float(np.std([r[m] for r in v]))]
                   for m in ("rmse_all", "rmse_occluded", "bone_violation")} for k, v in rows.items()}
    result = {
        "reference": "CMU mocap subject 02 trial 05 (BVH via una-dinosauria/cmu-mocap), 30 Hz",
        "observations": "SIMULATED camera positions and IMU accelerations; not real sensor data",
        "unit": "mean bone length (u)", "u_value": u, "frames_per_segment": SEG, "fps": fps,
        "tuning_segment": [0, SEG], "test_segment": [SEG + 32, 2 * SEG + 32],
        "noise_seeds": [1000 + s for s in range(a.seeds)], "tuning_seed": 100,
        "chosen_sigmas": {k: {a_: float(b_ / u) for a_, b_ in v.items()} for k, v in sigs.items()},
        "sigma_units": "sigma_dyn and sigma_bone in u; camera sigma 0.1u; IMU sigma 0.02u/dt^2",
        "metrics_mean_std_over_seeds": summary,
        "solver_seconds_mean": float(np.mean([r["seconds"] for v in VARIANTS for r in rows[v]])),
        "total_seconds": time.perf_counter() - t_start,
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    plots(test_seg, first, summary, names, edges, u, out)
    for k, v in summary.items():
        print(f"{k:40s} all {v['rmse_all'][0]:.3f}±{v['rmse_all'][1]:.3f}  "
              f"occl {v['rmse_occluded'][0]:.3f}±{v['rmse_occluded'][1]:.3f}  bone {v['bone_violation'][0]:.3f}")
    print(f"total {result['total_seconds']:.1f}s")


def plots(truth, first, summary, names, edges, u, out):
    t = np.arange(len(truth)) / 30
    best = "model: camera+IMU+bones"
    j = names.index("RightHand")
    fig, axs = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    for c, ax in enumerate(axs):
        ax.axvspan(50 / 30, 85 / 30, color="orange", alpha=0.15, label="arm occluded")
        ax.plot(t, truth[:, j, c] / u, "k", lw=2, label="reference")
        ax.plot(t, first["raw"][:, j, c] / u, color="tab:red", lw=1, label="camera, interpolated")
        ax.plot(t, first[best][:, j, c] / u, color="tab:blue", lw=1.5, label=best)
        ax.set_ylabel("xyz"[c] + " (u)")
    axs[0].legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.35))
    axs[-1].set_xlabel("time (s)")
    fig.suptitle("Right hand trajectory, test segment", y=0.995, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "trajectory.png", dpi=130)
    plt.close(fig)

    keys = list(summary)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.38
    xs = np.arange(len(keys))
    for off, m, lab in ((-w / 2, "rmse_all", "all joints, all frames"), (w / 2, "rmse_occluded", "occluded joint-frames only")):
        ax.bar(xs + off, [summary[k][m][0] for k in keys], w, yerr=[summary[k][m][1] for k in keys], label=lab, capsize=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([k.replace(": ", ":\n").replace("+", "+\n", 1) if len(k) > 24 else k.replace(": ", ":\n") for k in keys], fontsize=6)
    ax.set_ylabel("RMSE vs reference (u = mean bone length)")
    ax.legend(fontsize=8)
    ax.set_title("Held-out segment, mean ± std over noise seeds (one recording)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "rmse.png", dpi=130)
    plt.close(fig)

    err = {k: np.linalg.norm(first[k] - truth, axis=2).mean(1) / u
           for k in ("raw", best, "model: camera")}
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.axvspan(50 / 30, 85 / 30, color="orange", alpha=0.15, label="arms occluded")
    ax.axvspan(120 / 30, 155 / 30, color="green", alpha=0.12, label="legs occluded")
    ax.plot(t, err["raw"], color="tab:red", label="camera, interpolated")
    ax.plot(t, err["model: camera"], color="tab:gray", label="model: camera")
    ax.plot(t, err[best], color="tab:blue", label=best)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mean joint error (u)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "error_over_time.png", dpi=130)
    plt.close(fig)

    fr = 70  # inside the arm occlusion
    panels = [("reference", truth), ("camera, interpolated", first["raw"]), (best, first[best])]
    fig, axs = plt.subplots(1, 3, figsize=(9, 4.2), sharex=True, sharey=True)
    for ax, (title, X) in zip(axs, panels):
        for p, c in edges:
            ax.plot(truth[fr, [p, c], 0] / u, truth[fr, [p, c], 1] / u, color="0.8", lw=3)
            ax.plot(X[fr, [p, c], 0] / u, X[fr, [p, c], 1] / u, "o-", color="tab:blue" if "model" in title else "k", ms=3)
        ax.set_title(title, fontsize=8)
        ax.set_aspect("equal")
    fig.suptitle("Skeleton at t = %.1f s (arms occluded); grey = reference" % (fr / 30), fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "skeleton.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
