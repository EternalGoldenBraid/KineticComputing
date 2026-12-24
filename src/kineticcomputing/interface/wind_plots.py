"""WP7.18 figures from eval.json: dark interactive Plotly, one palette hex per condition. Synthetic traces only.

    uv run python -m kineticcomputing.interface.wind_plots docs/public/wind/eval.json docs/public/wind
Writes bars.html (errors by scenario and window, mean ± SD over seeds) and timeline.html (one held-out run).
"""

import json
import sys
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..palette import BG, COLOUR, FG, GRID

LABEL = {"coast": "wind: coast", "tpc": "wind: tPC, learning", "tpc-frozen": "wind: tPC, frozen",
         "stub": "wind: AR stub, learning", "stub-frozen": "wind: AR stub, frozen"}


def _style(fig, height):
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=height, font=dict(color=FG),
                      margin=dict(l=60, r=20, t=60, b=50), barmode="group")
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)


def build(res: dict, out: Path) -> None:
    agg = res["aggregate"]
    scen = [s for s in ("swipes", "reversals", "two", "mixed") if s in agg]
    fig = make_subplots(rows=1, cols=3, subplot_titles=(
        "Wind error, change windows", "Wind error, reversal windows", "Endpoint error at 1 s (half-sides)"))
    for name, lab in LABEL.items():
        if name not in agg[scen[0]]:
            continue
        for col, key in enumerate(("change/wind", "reversal/wind", "change/end"), 1):
            ss = [s for s in scen if key in agg[s][name]]
            fig.add_bar(x=ss, y=[agg[s][name][key]["mean"] for s in ss], name=lab, legendgroup=lab, showlegend=col == 1,
                        error_y=dict(type="data", array=[agg[s][name][key]["sd"] for s in ss], color=FG),
                        marker=dict(color=COLOUR[lab]), customdata=[[agg[s][name][key]["n"], agg[s][name][key]["ratio_to_coast"]] for s in ss],
                        hovertemplate="%{x}<br>" + lab + ": %{y:.4f} ± SD, n=%{customdata[0]} seeds<br>vs coast ×%{customdata[1]:.2f}<extra></extra>",
                        row=1, col=col)
    fig.update_yaxes(rangemode="tozero")
    fig.update_yaxes(title="RMS of F (lower is better)", row=1, col=1)
    _style(fig, 500)
    fig.update_layout(legend=dict(orientation="h", y=-0.15), margin=dict(l=60, r=20, t=60, b=110))
    fig.write_html(out / "bars.html", include_plotlyjs="directory", full_html=True)

    d = res["demo"]
    fig = go.Figure()
    for key, lab, dash in (("observed", "observed |F| at the sphere", None), ("coast_pred", LABEL["coast"], "dot"),
                           ("model_pred", LABEL["tpc" if d["model"] == "tpc" else "stub"], None)):
        colour = FG if key == "observed" else COLOUR[lab]
        fig.add_scatter(x=d["t"], y=d[key], name=lab, mode="lines", line=dict(color=colour, dash=dash, width=1.6),
                        hovertemplate="t=%{x:.2f} s<br>%{y:.3f}<extra>" + lab + "</extra>")
    for e in d["events"]:
        if e["kind"] == "reversal":
            fig.add_vline(x=e["t"], line=dict(color="#ef5350", width=1, dash="dash"))
    fig.update_layout(title="Held-out segment (one run): |F| at the sphere 0.33 s ahead; dashed: reversal labels", title_font_size=13,
                      legend=dict(orientation="h", y=-0.25))
    fig.update_xaxes(title="time (s)")
    fig.update_yaxes(title="|F| at the sphere", rangemode="tozero")
    _style(fig, 420)
    fig.write_html(out / "timeline.html", include_plotlyjs="directory", full_html=True)


if __name__ == "__main__":
    build(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
