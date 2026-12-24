"""WP7.19 figures from eval.json: dark interactive Plotly, one palette hex per condition. Synthetic traces only.

    uv run python -m kineticcomputing.interface.cell_plots docs/public/cells/eval.json docs/public/cells
Writes acquisition.html (outcomes by well depth) and stopcell.html (top-1, log loss and reliability).
"""

import json
import sys
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..palette import BG, COLOUR, FG, GRID

DEPTH = {0.0: "cells: wells off", 0.05: "cells: depth 0.05", 0.1: "cells: depth 0.1", 0.2: "cells: depth 0.2"}
PRED = {"coast": "wind: coast", "tpc": "wind: tPC, learning", "tpc-frozen": "wind: tPC, frozen", "persistence": "cells: persistence",
        "uniform": "cells: uniform"}


def _style(fig, height):
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=height, font=dict(color=FG),
                      margin=dict(l=60, r=20, t=60, b=50), barmode="group")
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)


def acquisition(res: dict, out: Path) -> None:
    agg = res["aggregate"]
    metrics = [("success", "Right cell committed"), ("time_ok", "Time to commit, right cell (s)"), ("neighbour_entries", "Neighbour-cell entries after the cue cell"),
               ("sequence_error", "Spelling: 5-cell sequence error")]
    fig = make_subplots(rows=2, cols=2, subplot_titles=[m[1] for m in metrics], vertical_spacing=0.18)
    for d, lab in DEPTH.items():
        for col, (key, _) in enumerate(metrics, 1):
            kind = "spell" if key == "sequence_error" else "reach"
            a = agg.get(f"{kind}/{d}", {}).get("acq", {}).get(key)
            if a is None:
                continue
            fig.add_bar(x=[lab], y=[a["mean"]], name=lab, legendgroup=lab, showlegend=col == 1, marker=dict(color=COLOUR[lab]),
                        error_y=dict(type="data", array=[a["sd"]], color=FG),
                        hovertemplate=lab + ": %{y:.3f} ± SD " + f"{a['sd']:.3f}, n={a['n']} seeds<extra></extra>", row=(col + 1) // 2, col=2 - col % 2)
    fig.update_xaxes(showticklabels=False)
    fig.update_layout(title="Cell acquisition by well depth (synthetic user, mean ± SD over seeds; hypothesis: wells help)")
    _style(fig, 620)
    fig.write_html(out / "acquisition.html", include_plotlyjs="directory")


def stopcell(res: dict, out: Path, depth: float = 0.1) -> None:
    pa = res["aggregate"][f"spell/{depth}"]["pred"]
    wins = ["all", "change", "moving"]
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Stop cell = argmax p(cell), top-1", "Log loss (nats)", "Reliability, windows pooled"))
    for name, lab in PRED.items():
        if name not in pa:
            continue
        for col, key in ((1, "top1"), (2, "logloss")):
            if name == "uniform" and key == "top1":
                continue
            ws = [w for w in wins if w in pa[name]]
            fig.add_bar(x=ws, y=[pa[name][w][key]["mean"] for w in ws], name=lab, legendgroup=lab, showlegend=col == 1,
                        marker=dict(color=COLOUR[lab]), error_y=dict(type="data", array=[pa[name][w][key]["sd"] for w in ws], color=FG),
                        customdata=[[pa[name][w][key]["n"]] for w in ws],
                        hovertemplate="%{x}<br>" + lab + ": %{y:.3f} ± SD, n=%{customdata[0]} seeds<extra></extra>", row=1, col=col)
        if name in ("coast", "tpc") and pa[name]["all"]["reliability"]:
            b = pa[name]["all"]["reliability"]
            fig.add_scatter(x=[x["conf"] for x in b], y=[x["acc"] for x in b], mode="markers", name=lab, legendgroup=lab, showlegend=False,
                            marker=dict(color=COLOUR[lab], size=7), customdata=[[x["n"]] for x in b],
                            hovertemplate="confidence %{x:.2f}, accuracy %{y:.2f}, bin n=%{customdata[0]}<extra>" + lab + "</extra>", row=1, col=3)
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=FG, dash="dot"), name="perfect", showlegend=False, row=1, col=3)
    fig.update_layout(title=f"Stop-cell prediction at +1 s, spelling sessions, well depth {depth} (held-out 40 %, synthetic)")
    _style(fig, 440)
    fig.write_html(out / "stopcell.html", include_plotlyjs="directory")


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    res = json.loads(src.read_text())
    out.mkdir(parents=True, exist_ok=True)
    acquisition(res, out)
    stopcell(res, out)


if __name__ == "__main__":
    main()
