"""Evaluation harness for the WP7.18 predictive wind dialogue (issue #24). Synthetic traces only.

A predictor reads the wind state only: s = (F, P), shape (2, n, n, 2) (field and its rate on the planar slice). It
implements `observe(t, s)` and `forecast(s, h) -> (h, 2, n, n, 2)` (the next h frames, 30 Hz), plus `freeze()`,
`unfreeze()`, `reset()`, `version`, `state()`. The driver feeds frames in order and commits a forecast after each one;
forecasts are scored afterwards against later observations only. Cue, pose identity and the event labels never reach a
predictor: the observation file holds only t, F, P and the sphere (r, v), and the labels are opened by the scorer.

The sphere path of a forecast is the unchanged `physics.Sphere` pushed by the forecast field from the observed sphere
state; it is visual feedback and is never applied to the live sphere.

    uv run python -m kineticcomputing.interface.wind_eval --out docs/public/wind --seeds 5
"""

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .physics import Sphere
from .trace_gen import FRAME_HZ, SUB, generate

H = 30  # forecast horizon, frames (1 s)
LEADS = (1, 5, 10, 20, 30)  # forecast leads at which the wind is stored and scored
TRAIN_FRAC = 0.6  # chronological split: the first part is only observed (learning), the rest is held out


class PlanarWind:
    """The wind transition on the z = 0 slice: one 120 Hz substep of Flux._step2 (2D Laplacian and diffusion), exact for a
    uniform drive and an approximation for the real 3D grid (the z neighbours of the slice are taken equal to it)."""

    def __init__(self, inertia=0.5, damping=1.0, restoring_pull=0.6, wave_speed=0.4, push_gain=8.0, n=12, smoothing=0.3, **_):
        self.rho, self.gs, self.ks, self.c2, self.kappa, self.n, self.diffuse = inertia, damping, restoring_pull, wave_speed**2, push_gain, n, smoothing
        self.h = 1.0 / (FRAME_HZ * SUB)
        self.dx2 = (2.0 / (n - 1)) ** 2
        g = self.frame(np.zeros((2, n, n, 2)), np.ones((n, n, 2)))
        self.gF, self.gP = float(g[0].mean()), float(g[1].mean())  # response of (F, P) to a unit uniform drive over one frame

    @staticmethod
    def _sum4(a):
        q = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
        return q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:]

    def substep(self, s, d):
        F, P = s
        h = self.h
        lap = (self._sum4(F) - 4 * F) / self.dx2
        P = (self.rho * P + h * (self.kappa * d - self.ks * F + self.c2 * lap)) / (self.rho + self.gs * h)
        F = F + h * P
        F = F + min(self.diffuse * h, 0.2) * (self._sum4(F) - 4 * F) / 6.0
        return np.stack([F, P])

    def frame(self, s, d):
        for _ in range(SUB):
            s = self.substep(s, d)
        return s

    def drive_from(self, s_prev, s):
        """Drive (n, n, 2) that explains the observed transition under the known f (the consistent residual)."""
        r = s - self.frame(s_prev, np.zeros_like(s_prev[0]))
        return (self.gF * r[0] + self.gP * r[1]) / (self.gF**2 + self.gP**2)

    def sample(self, F, xy):
        u = (np.clip(xy, -1.0, 1.0) + 1.0) * 0.5 * (self.n - 1)
        i0 = np.minimum(u.astype(int), self.n - 2)
        f = u - i0
        return ((1 - f[0]) * (1 - f[1]) * F[i0[0], i0[1]] + f[0] * (1 - f[1]) * F[i0[0] + 1, i0[1]]
                + (1 - f[0]) * f[1] * F[i0[0], i0[1] + 1] + f[0] * f[1] * F[i0[0] + 1, i0[1] + 1])


def sphere_path(wind: PlanarWind, fields, r0, v0, extra=None) -> np.ndarray:
    """Predicted sphere positions (h, 3): the unchanged Sphere, pushed by the forecast F(r) held over each frame.
    `extra(xy) -> (2,)` is a known static force (the cell lattice of WP7.19), part of the substrate and not of the wind."""
    sp = Sphere()
    sp.r, sp.v = np.array(r0, float), np.array(v0, float)
    out = np.empty((len(fields), 3))
    for k, F in enumerate(fields):
        for _ in range(SUB):
            f = np.zeros(3)
            f[:2] = wind.sample(F, sp.r[:2])
            if extra is not None:
                f[:2] += extra(sp.r[:2])
            sp.step(f)
        out[k] = sp.r
    return out


class Coast:
    """Reference forecast: the known transition with no external drive (the field rings down)."""

    version = "coast-1"

    def __init__(self, **flux):
        self.wind = PlanarWind(**flux)

    def observe(self, t, s): ...
    def freeze(self): ...
    def unfreeze(self): ...
    def reset(self): ...
    def state(self): return {"learning": False}

    def forecast(self, s, h):
        out, zero = [], np.zeros_like(s[0])
        for _ in range(h):
            s = self.wind.frame(s, zero)
            out.append(s)
        return np.stack(out)


class DriveAR(Coast):
    """Stub for Cairn's WindTPC: a one-parameter linear latent. The latent z is the external drive that explains each
    observed transition; it decays as z[t+1] = a z[t], with a learned online by normalised LMS on the observed drives
    (an error that only needs data up to t). Forecast: the transition driven by a^k z. Replace by `wind_tpc.WindTPC`."""

    version = "drive-ar-stub-1"

    def __init__(self, a0=0.5, lr=0.05, **flux):
        super().__init__(**flux)
        self.a0, self.lr = a0, lr
        self.reset()

    def reset(self):
        self.a, self.z, self.prev, self.learning, self.updates = self.a0, None, None, True, 0

    def freeze(self): self.learning = False
    def unfreeze(self): self.learning = True
    def state(self): return {"learning": self.learning, "a": round(float(self.a), 4), "updates": self.updates}

    def observe(self, t, s):
        if self.prev is not None:
            z = self.wind.drive_from(self.prev, s)
            if self.learning and self.z is not None:
                zz = float((self.z**2).sum())
                if zz > 1e-12:
                    self.a = float(np.clip(self.a + self.lr * float(((z - self.a * self.z) * self.z).sum()) / zz, 0.0, 1.0))
                    self.updates += 1
            self.z = z
        self.prev = s

    def forecast(self, s, h):
        out, z = [], self.z if self.z is not None else np.zeros_like(s[0])
        for _ in range(h):
            z = self.a * z
            s = self.wind.frame(s, z)
            out.append(s)
        return np.stack(out)


class TPCAdapter:
    """Cairn's `wind_tpc.WindTPC` behind the predictor protocol of this module (it reads only t and s)."""

    def __init__(self, flux: dict):
        from .wind_tpc import Substrate, WindTPC

        self.m = WindTPC(sub=Substrate(**{k: flux[v] for k, v in (("rho", "inertia"), ("gamma_s", "damping"), ("k_s", "restoring_pull"), ("c", "wave_speed"), ("kappa", "push_gain"))}))
        self.version = self.m.version

    def observe(self, t, s): self.m.observe(t, s)
    def freeze(self): self.m.freeze()
    def unfreeze(self): self.m.unfreeze()
    def reset(self): self.m.reset()

    def state(self):
        d = self.m.state_dict()
        return {"learning": not d["frozen"], "updates": d["updates"], "spectral_radius": round(d["spectral_radius"], 4),
                "e_s": round(d["last"]["e_s"], 5)}

    def forecast(self, s, h):
        f = self.m.forecast(s, h)
        return np.stack([f.F, f.P], axis=1)


def have_tpc() -> bool:
    try:
        import importlib

        importlib.import_module(".wind_tpc", __package__)
        return True
    except ImportError:
        return False


def make_predictor(name: str, flux: dict):
    if name == "coast":
        return Coast(**flux)
    if name in ("stub", "stub-frozen"):
        return DriveAR(**flux)
    if name in ("tpc", "tpc-frozen"):
        return TPCAdapter(flux)
    raise ValueError(name)


def variants() -> list[str]:
    return ["coast", "stub", "stub-frozen"] + (["tpc", "tpc-frozen"] if have_tpc() else [])


@dataclass
class Log:
    """The prediction log: one committed forecast per observed frame."""

    t: list = field(default_factory=list)
    frame: list = field(default_factory=list)
    path: list = field(default_factory=list)  # predicted sphere path (H, 3)
    wind: list = field(default_factory=list)  # predicted s at LEADS, (len(LEADS), 2, n, n, 2), float32
    update: list = field(default_factory=list)  # predictor state at commit time
    ms: list = field(default_factory=list)  # wall time of observe + forecast
    finite: list = field(default_factory=list)
    version: str = ""


def run_causal(obs: dict, predictor, flux: dict, t_from: int = 0, h: int = H, freeze_at: int | None = None, extra=None) -> Log:
    """Feed frames in order. Frames before `t_from` are only observed (learning). From `t_from` a forecast is committed
    after each observation. At `freeze_at` learning is switched off. Nothing after frame i is read at frame i."""
    wind = PlanarWind(**flux)
    log = Log(version=predictor.version)
    nT = len(obs["t"])
    for i in range(nT):
        t0 = time.perf_counter()
        if freeze_at is not None and i == freeze_at:
            predictor.freeze()
        s = np.stack([obs["F"][i], obs["P"][i]]).astype(float)
        predictor.observe(float(obs["t"][i]), s)
        if i < t_from or i + h >= nT:
            continue
        fc = predictor.forecast(s, h)
        path = sphere_path(wind, fc[:, 0], obs["r"][i], obs["v"][i], extra)
        log.t.append(float(obs["t"][i]))
        log.frame.append(i)
        log.path.append(path)
        log.wind.append(fc[[k - 1 for k in LEADS]].astype(np.float32))
        log.update.append(predictor.state())
        log.ms.append((time.perf_counter() - t0) * 1e3)
        log.finite.append(bool(np.isfinite(fc).all()))
    return log


def score(obs: dict, log: Log, events: list, h: int = H) -> dict[str, np.ndarray]:
    """Per-forecast errors against the observations that came after the commit; labels only select windows."""
    fr = np.array(log.frame)
    r = obs["r"][:, :2]
    path = np.stack(log.path)[..., :2]
    actual = np.stack([r[i + 1 : i + 1 + h] for i in fr])
    disp = np.linalg.norm(path - actual, axis=-1)
    wind_err = np.empty((len(fr), len(LEADS)))
    pw = np.stack(log.wind)
    for j, k in enumerate(LEADS):
        act = np.stack([np.stack([obs["F"][i + k], obs["P"][i + k]]) for i in fr])
        wind_err[:, j] = np.sqrt(((pw[:, j, 0] - act[:, 0]) ** 2).mean(axis=(1, 2, 3)))
    t = obs["t"][fr]
    change = np.zeros(len(fr), bool)
    reversal = np.zeros(len(fr), bool)
    for e in events:
        win = (t < e["t"]) & (e["t"] <= t + h / FRAME_HZ)
        if e["kind"] in ("swipe_start", "swipe_end", "reversal"):
            change |= win
        if e["kind"] == "reversal":
            reversal |= win
    return {
        "frame": fr,
        "disp": disp.mean(axis=1),
        "end": disp[:, -1],
        "wind": wind_err.mean(axis=1),
        "path_len": np.linalg.norm(np.diff(path, axis=1), axis=-1).sum(axis=1),
        "change": change,
        "reversal": reversal,
        "ms": np.array(log.ms),
        "finite": np.array(log.finite),
        "peak": np.abs(pw[:, -1]).max(axis=(1, 2, 3, 4)),
    }


WINDOWS = {"all": lambda m: np.ones_like(m["change"]), "steady": lambda m: ~m["change"], "change": lambda m: m["change"],
           "reversal": lambda m: m["reversal"]}


def summarise(m: dict) -> dict:
    out = {}
    for name, sel in WINDOWS.items():
        k = sel(m)
        out[name] = {"n": int(k.sum())} | ({q: float(m[q][k].mean()) for q in ("disp", "end", "wind", "path_len")} if k.any() else {})
    out["ms_mean"] = float(m["ms"].mean())
    out["all_finite"] = bool(m["finite"].all())
    out["peak_max"] = float(m["peak"].max())
    return out


def one_run(args):
    scenario, seed, T, flux = args
    obs, lab = generate(scenario, seed, T, flux or None)
    fl = lab["flux"]
    nT = len(obs["t"])
    cut = 0 if scenario == "stillness" else int(TRAIN_FRAC * nT)
    res = {"scenario": scenario, "seed": seed, "obs_sha256": lab["obs_sha256"], "cut_frame": cut}
    for name in variants():
        p = make_predictor(name, fl)
        log = run_causal(obs, p, fl, t_from=cut, freeze_at=cut if name.endswith("frozen") else None)
        res[name] = summarise(score(obs, log, lab["events"])) | {"final_state": p.state(), "version": p.version}
    return res


def aggregate(runs: list[dict]) -> dict:
    out = {}
    for sc in sorted({r["scenario"] for r in runs}):
        rs = [r for r in runs if r["scenario"] == sc]
        out[sc] = {}
        for name in [v for v in variants() if v in rs[0]]:
            out[sc][name] = {}
            for w in WINDOWS:
                for q in ("disp", "end", "wind"):
                    v = np.array([r[name][w][q] for r in rs if q in r[name][w]])
                    base = np.array([r["coast"][w][q] for r in rs if q in r["coast"][w]])
                    if len(v):
                        out[sc][name][f"{w}/{q}"] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                                                     "n": len(v), "ratio_to_coast": float(v.mean() / base.mean()) if base.mean() > 0 else None}
    return out


def write_log(obs: dict, labels: dict, log: Log, coast: Log, m: dict, path: Path, trace: str, every: int = 5) -> int:
    """Prediction log (JSONL, every `every`-th committed forecast): observed wind at the sphere, the prediction made at that
    time, model version and update state, and (filled in after the horizon passed) the actual trajectory and the errors."""
    wind = PlanarWind(**labels["flux"])
    rows = 0
    with path.open("w") as f:
        f.write(json.dumps({"format": "wind-pred-log-v1", "generator_version": labels["generator_version"], "trace": trace,
                            "obs_sha256": labels["obs_sha256"], "seed": labels["seed"], "scenario": labels["scenario"]}) + "\n")
        for j in range(0, len(log.frame), every):
            i = log.frame[j]
            xy = obs["r"][i, :2]
            st = log.update[j]
            f.write(json.dumps({
                "t": round(log.t[j], 4), "frame": int(i),
                "s": {"F": np.round(wind.sample(obs["F"][i].astype(float), xy), 5).tolist(),
                      "P": np.round(wind.sample(obs["P"][i].astype(float), xy), 5).tolist()},
                "r": np.round(obs["r"][i], 5).tolist(), "v": np.round(obs["v"][i], 5).tolist(),
                "pred": {"h": H, "dt": 1 / FRAME_HZ, "r": np.round(log.path[j][:, :2], 4).tolist(),
                         "coast": np.round(coast.path[j][:, :2], 4).tolist()},
                "model": {"version": st.get("version", log.version), "update": "learn" if st.get("learning") else "frozen", **st},
                "eval": {"actual_r": np.round(obs["r"][i + 1 : i + 1 + H, :2], 4).tolist(), "disp": round(float(m["disp"][j]), 5),
                         "end": round(float(m["end"][j]), 5), "wind": round(float(m["wind"][j]), 5),
                         "window": "reversal" if m["reversal"][j] else "change" if m["change"][j] else "steady"},
            }) + "\n")
            rows += 1
    return rows


def demo(out: Path, scenario="mixed", seed=0, T=120.0) -> dict:
    """One logged held-out run (learning predictor, coast) for the prediction-log file and the timeline figure."""
    obs, lab = generate(scenario, seed, T)
    fl, cut = lab["flux"], int(TRAIN_FRAC * len(obs["t"]))
    name = "tpc" if have_tpc() else "stub"
    p, pc = make_predictor(name, fl), make_predictor("coast", fl)
    log, logc = run_causal(obs, p, fl, t_from=cut), run_causal(obs, pc, fl, t_from=cut)
    m = score(obs, log, lab["events"])
    rows = write_log(obs, lab, log, logc, m, out / f"predlog-{scenario}-s{seed}.jsonl", f"{scenario}-s{seed}")
    # timeline: |F| at the sphere, observed and forecast 10 frames earlier (committed before it was observed)
    wind = PlanarWind(**fl)
    k = LEADS.index(10)
    fr = np.array(log.frame)
    ok = fr + 10 < len(obs["t"])
    obs_mag = np.array([np.linalg.norm(wind.sample(obs["F"][i + 10].astype(float), obs["r"][i + 10, :2])) for i in fr[ok]])
    pw, cw = np.stack(log.wind), np.stack(logc.wind)
    pred = lambda w: np.array([np.linalg.norm(wind.sample(w[j, k, 0].astype(float), obs["r"][i, :2])) for j, i in enumerate(fr[ok])])
    return {"model": name, "t": obs["t"][fr[ok] + 10].tolist(), "observed": obs_mag.tolist(), "model_pred": pred(pw).tolist(),
            "coast_pred": pred(cw).tolist(), "events": [e for e in lab["events"] if e["t"] >= obs["t"][cut]], "log_rows": rows,
            "sha": lab["obs_sha256"]}


def main() -> None:
    from concurrent.futures import ProcessPoolExecutor

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("docs/public/wind"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--T", type=float, default=120.0)
    ap.add_argument("--scenarios", nargs="*", default=["swipes", "reversals", "stillness", "two", "mixed"])
    a = ap.parse_args()
    jobs = [(sc, s, a.T, None) for sc in a.scenarios for s in range(a.seeds)]
    with ProcessPoolExecutor() as ex:
        runs = list(ex.map(one_run, jobs))
    a.out.mkdir(parents=True, exist_ok=True)
    res = {"seeds": a.seeds, "T": a.T, "horizon_frames": H, "train_frac": TRAIN_FRAC, "runs": runs, "aggregate": aggregate(runs)}
    res["demo"] = demo(a.out)
    (a.out / "eval.json").write_text(json.dumps(res, indent=1))
    for sc, d in res["aggregate"].items():
        for name, q in d.items():
            print(sc, name, {k: f"{v['mean']:.4f}±{v['sd']:.4f}" for k, v in q.items() if k.startswith(("all/", "change/", "reversal/"))})


if __name__ == "__main__":
    main()
