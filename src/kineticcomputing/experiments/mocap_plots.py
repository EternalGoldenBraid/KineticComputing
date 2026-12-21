"""Interactive Plotly figures for the mocap fusion experiment (dark theme, fixed colour per condition)."""

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BG, FG, GRID = "#111418", "#e6e6e6", "#2a2f36"
COLOUR = {  # one hex per condition, identical in every figure
    "reference": "#e6e6e6",
    "raw camera (interpolated)": "#ef5350",
    "baseline: Savitzky-Golay": "#ffd54f",
    "model: camera": "#9e9e9e",
    "model: camera+bones": "#ffb74d",
    "model: camera+IMU": "#ba68c8",
    "model: camera+IMU+bones": "#4fc3f7",
    "control: camera+IMU(shifted)+bones": "#8d6e63",
}
OCCLUSION = [(50, 85, "arms occluded"), (120, 155, "legs occluded")]
SHADE = "rgba(255,255,255,0.07)"
FPS = 30


def _style(fig, height):
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=height,
                      font=dict(color=FG, size=14), margin=dict(l=70, r=30, t=70, b=70),
                      legend=dict(orientation="h", yanchor="top", y=-0.12, x=0))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)


def _write(fig, out: Path, name: str):
    # plotly.min.js is written next to the HTML so the figure works offline.
    fig.write_html(out / name, include_plotlyjs="directory", full_html=True, auto_play=False)


def _bones(X, edges):
    xs, ys = [], []
    for p, c in edges:
        xs += [X[p, 0], X[c, 0], None]
        ys += [X[p, 1], X[c, 1], None]
    return xs, ys


def explorer(truth, est, err_t, names, edges, u, out: Path, n_seeds: int):
    """Skeleton panels, hand coordinate and mean joint error, driven by one time cursor.

    est: seed-0 estimates keyed by condition. err_t: condition -> (n_seeds, T) mean joint error in u.
    """
    T = len(truth)
    t = np.arange(T) / FPS
    j = names.index("RightHand")
    axis = int(np.argmax(truth[:, j].std(0)))
    label = "xyz"[axis]
    panels = [("reference", truth), ("raw camera (interpolated)", est["raw"]),
              ("model: camera+IMU+bones", est["model: camera+IMU+bones"])]
    series = ["raw camera (interpolated)", "model: camera", "model: camera+IMU+bones"]
    hand = {"reference": truth[:, j, axis] / u, "raw camera (interpolated)": est["raw"][:, j, axis] / u,
            "model: camera": est["model: camera"][:, j, axis] / u,
            "model: camera+IMU+bones": est["model: camera+IMU+bones"][:, j, axis] / u}

    fig = make_subplots(rows=3, cols=3, row_heights=[0.5, 0.25, 0.25], vertical_spacing=0.09,
                        specs=[[{}, {}, {}], [{"colspan": 3}, None, None], [{"colspan": 3}, None, None]],
                        subplot_titles=[p[0] for p in panels] + [None, None])
    f0 = 0
    for k, (name, X) in enumerate(panels):
        rx, ry = _bones(truth[f0] / u, edges)
        fig.add_trace(go.Scatter(x=rx, y=ry, mode="lines", line=dict(color="#555b66", width=7),
                                 hoverinfo="skip", showlegend=False), row=1, col=k + 1)
        ex, ey = _bones(X[f0] / u, edges)
        fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines+markers", line=dict(color=COLOUR[name], width=3),
                                 marker=dict(size=5), hoverinfo="skip", showlegend=False), row=1, col=k + 1)
    lim = (truth[..., :2] / u)
    pad = 0.5
    for k in range(3):
        xr = [lim[..., 0].min() - pad, lim[..., 0].max() + pad]
        yr = [lim[..., 1].min() - pad, lim[..., 1].max() + pad]
        fig.update_xaxes(range=xr, row=1, col=k + 1, title_text="x (u)" if k == 1 else None)
        fig.update_yaxes(range=yr, scaleanchor=f"x{k + 1 if k else ''}", scaleratio=1, row=1, col=k + 1,
                         title_text="y (u)" if k == 0 else None)

    first_series = len(fig.data)
    for name in series:
        e = err_t["raw" if name.startswith("raw") else name]
        m, s = e.mean(0), e.std(0)
        fig.add_trace(go.Scatter(x=np.r_[t, t[::-1]], y=np.r_[m + s, (m - s)[::-1]], fill="toself",
                                 fillcolor=COLOUR[name], opacity=0.18, line=dict(width=0),
                                 hoverinfo="skip", showlegend=False), row=2, col=1)
        fig.add_trace(go.Scatter(x=t, y=m, mode="lines", name=f"{name} (mean ±1 SD, n={n_seeds})",
                                 line=dict(color=COLOUR[name], width=2)), row=2, col=1)
    for name in ["reference"] + series:
        fig.add_trace(go.Scatter(x=t, y=hand[name], mode="lines", name=name,
                                 line=dict(color=COLOUR[name], width=3 if name == "reference" else 2),
                                 showlegend=name == "reference"), row=3, col=1)
    ymax2 = max(float(err_t[k if k != "raw camera (interpolated)" else "raw"].mean(0).max()) for k in series) * 1.15
    hy = np.concatenate(list(hand.values()))
    cur_idx = len(fig.data)
    fig.add_trace(go.Scatter(x=[0, 0], y=[0, ymax2], mode="lines", line=dict(color="#ffffff", width=1.5, dash="dot"),
                             hoverinfo="skip", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=[0, 0], y=[hy.min(), hy.max()], mode="lines",
                             line=dict(color="#ffffff", width=1.5, dash="dot"), hoverinfo="skip", showlegend=False),
                  row=3, col=1)
    for a, b, lab in OCCLUSION:
        for r in (2, 3):
            extra = dict(annotation_text=lab, annotation_position="top left", annotation_font_size=11) if r == 2 else {}
            fig.add_vrect(x0=a / FPS, x1=b / FPS, fillcolor=SHADE, line_width=0, row=r, col=1, **extra)
    fig.update_yaxes(title_text="mean joint error (u)", range=[0, ymax2], row=2, col=1)
    fig.update_yaxes(title_text=f"right hand {label} (u)", row=3, col=1)
    fig.update_xaxes(title_text="time since segment start (s)", row=3, col=1)
    for r in (2, 3):
        fig.update_xaxes(showspikes=True, spikemode="across", spikecolor="#888", spikethickness=1, row=r, col=1)
    fig.update_layout(hovermode="x unified")

    step = 2
    skel_traces = list(range(6))
    frames = []
    for f in range(0, T, step):
        data = []
        for k, (name, X) in enumerate(panels):
            data.append(go.Scatter(x=_bones(truth[f] / u, edges)[0], y=_bones(truth[f] / u, edges)[1]))
            data.append(go.Scatter(x=_bones(X[f] / u, edges)[0], y=_bones(X[f] / u, edges)[1]))
        data.append(go.Scatter(x=[f / FPS] * 2, y=[0, ymax2]))
        data.append(go.Scatter(x=[f / FPS] * 2, y=[hy.min(), hy.max()]))
        frames.append(go.Frame(data=data, traces=skel_traces + [cur_idx, cur_idx + 1], name=str(f)))
    fig.frames = frames
    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=-0.19, xanchor="left", yanchor="top",
                          buttons=[dict(label="Play", method="animate",
                                        args=[None, dict(frame=dict(duration=66, redraw=True), fromcurrent=True,
                                                         transition=dict(duration=0))]),
                                   dict(label="Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0), mode="immediate")])])],
        sliders=[dict(active=0, x=0.12, len=0.88, y=-0.19, yanchor="top",
                      currentvalue=dict(prefix="frame ", font=dict(size=13)),
                      steps=[dict(method="animate", label=str(f),
                                  args=[[str(f)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                       transition=dict(duration=0))])
                             for f in range(0, T, step)])])
    fig.update_layout(title=dict(text="Simulated camera + IMU observations of a recorded motion (CMU 02_05, "
                                      "hypothesis, not real sensors)", font=dict(size=15)))
    _style(fig, 980)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.1, x=0), margin=dict(l=70, r=30, t=90, b=220))
    _write(fig, out, "explorer.html")


def rmse_bars(summary, n_seeds: int, out: Path):
    keys = list(summary)
    fig = make_subplots(rows=1, cols=2, subplot_titles=["all joint-frames", "occluded joint-frames only"],
                        shared_yaxes=True)
    for c, m in enumerate(("rmse_all", "rmse_occluded"), start=1):
        fig.add_trace(go.Bar(x=[k.replace("model: ", "") for k in keys], y=[summary[k][m][0] for k in keys],
                             error_y=dict(type="data", array=[summary[k][m][1] for k in keys], color=FG),
                             marker_color=[COLOUR[k] for k in keys], showlegend=False,
                             hovertemplate="%{x}<br>%{y:.3f}<extra></extra>"), row=1, col=c)
    fig.update_yaxes(title_text="RMSE (u = mean bone length)", row=1, col=1)
    fig.update_xaxes(tickangle=-35)
    fig.update_layout(title=dict(text=f"Held-out segment: mean ±1 SD over n={n_seeds} noise seeds, one recording, "
                                      "simulated observations (hypothesis)", font=dict(size=15)))
    _style(fig, 560)
    fig.update_layout(margin=dict(b=170))
    _write(fig, out, "rmse.html")
