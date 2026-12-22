"""WP7.6 figures from a hand-bench-v1 recording: dark interactive Plotly, one palette hex per estimator.

    uv run python -m kineticcomputing.interface.hand_plots data/hand/run1.jsonl docs/public/exp/hand-pose-benchmark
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


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
