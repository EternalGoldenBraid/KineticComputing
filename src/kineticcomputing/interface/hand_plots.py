"""WP7.6 figures from a hand-bench-v1 recording: dark interactive Plotly, one palette hex per estimator.

    uv run python -m kineticcomputing.interface.hand_plots data/hand/run1.jsonl docs/public/exp/hand-pose-benchmark
    uv run python -m kineticcomputing.interface.hand_plots compare RGB.jsonl IR.jsonl OUT_DIR   (rgb-vs-ir.html)
Writes jitter.html, trace.html (still and move wrist x over time) and metrics.json. Landmarks only.
"""

import json
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..palette import BG, COLOUR, FG, GRID
from .hand_bench import FILTERS, _xy, analyse

LABEL = {"pose": "wrist: MediaPipe Pose", "mediapipe-hand": "wrist: MediaPipe HandLandmarker",
         "rtmpose-hand": "wrist: RTMPose-hand"}
PATTERN = {"none": "", "OneEuro(1,3)": "/", "OneEuro(0.5,10)": "x"}


def _style(fig, height):
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=height,
                      font=dict(color=FG), margin=dict(l=60, r=20, t=50, b=50), barmode="group")
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)


def build(path: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    res = analyse(path)
    with Path(path).open() as f:
        header = json.loads(f.readline())
        rows = [json.loads(line) for line in f]
    models, width = ["pose", *header["models"]], header["width_px"]

    fig = make_subplots(rows=1, cols=2, subplot_titles=(
        "Still wrist: jitter std (px; lower is steadier)", "Fast wave: frames with no wrist (%)"))
    for fname in FILTERS:
        fig.add_bar(x=[LABEL[m] for m in models], y=[res["results"][f"{m}|{fname}"]["jitter_std_px"] for m in models],
                    name=fname, marker=dict(color=[COLOUR[LABEL[m]] for m in models], pattern_shape=PATTERN[fname],
                                            pattern_fgcolor=BG),
                    hovertemplate="%{x}<br>" + fname + ": %{y:.2f} px<extra></extra>", row=1, col=1)
    fig.add_bar(x=[LABEL[m] for m in models], showlegend=False,
                y=[100 * res["results"][f"{m}|none"]["missing_rate_move"] for m in models],
                marker=dict(color=[COLOUR[LABEL[m]] for m in models]),
                hovertemplate="%{x}: %{y:.0f}%<extra></extra>", row=1, col=2)
    jit = [res["results"][f"{m}|{f}"]["jitter_std_px"] for m in models for f in FILTERS]
    if max(jit) / min(jit) > 20:  # bars on a log axis start at the axis minimum, so use it only for wide ranges
        fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(rangemode="tozero", row=1, col=2)
    _style(fig, 460)
    fig.write_html(out / "jitter.html", include_plotlyjs="directory", full_html=True)

    side = res["pose_side"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=False, subplot_titles=(
        "Still phase: wrist x (px), raw", "Fast wave: wrist x (px), raw (gaps = no detection)"))
    for k, phase in enumerate(("still", "move"), 1):
        pr = [r for r in rows if r["phase"] == phase]
        t = np.array([r["t"] for r in pr])
        for m in models:
            x = _xy(pr, m, side[phase])[:, 0] * width
            fig.add_scatter(x=t - t[0], y=x, mode="lines+markers", name=LABEL[m], showlegend=k == 1,
                            line=dict(color=COLOUR[LABEL[m]], width=1.5), marker=dict(size=4),
                            connectgaps=False, row=k, col=1)
    fig.update_xaxes(title_text="time in phase (s)", row=2, col=1)
    _style(fig, 620)
    fig.write_html(out / "trace.html", include_plotlyjs="directory", full_html=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))


def compare_rgb_ir(rgb: Path, ir: Path, out: Path):
    """HandLandmarker wrist, RGB vs IR camera, same room: jitter (frame-to-frame RMS), missing rate, fps."""
    out.mkdir(parents=True, exist_ok=True)
    runs = {"wrist: MediaPipe HandLandmarker": analyse(rgb)["results"], "wrist: HandLandmarker, IR camera": analyse(ir)["results"]}
    fig = make_subplots(rows=1, cols=3, subplot_titles=(
        "Still jitter RMS (px)", "No hand (% of frames)", "Frame rate (fps)"))
    for name, res in runs.items():
        r = res["mediapipe-hand|none"]
        colour = COLOUR[name]
        for fname in ("none", "OneEuro(1,3)"):
            fig.add_bar(x=["none" if fname == "none" else "One-Euro (1, 3)"], y=[res[f"mediapipe-hand|{fname}"]["jitter_rms_px"]],
                        name=name.replace("wrist: ", ""), legendgroup=name, showlegend=fname == "none",
                        marker=dict(color=colour), row=1, col=1)
        fig.add_bar(x=[name.replace("wrist: ", "")], y=[100 * r["missing_rate_move"]], marker=dict(color=colour),
                    showlegend=False, row=1, col=2)
        fig.add_bar(x=[name.replace("wrist: ", "")], y=[r["fps"]], marker=dict(color=colour), showlegend=False, row=1, col=3)
    fig.update_yaxes(rangemode="tozero")
    _style(fig, 440)
    fig.write_html(out / "rgb-vs-ir.html", include_plotlyjs="directory", full_html=True)


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare_rgb_ir(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        build(Path(sys.argv[1]), Path(sys.argv[2]))
