"""Plotly figure builders (pure functions of DataFrames -> figures)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go

BLUE, ORANGE, GREY, GREEN, RED = "#4F8BF9", "#F28E2B", "#9AA0A6", "#59A14F", "#E15759"


def _layout(fig, title=None, height=320):
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def pmf_chart(pmf_json: str, line: float | None, title: str, x_label: str, positive_label: str | None = None):
    pmf = json.loads(pmf_json) if isinstance(pmf_json, str) else {}
    k = np.array([int(x) for x in pmf]) if pmf else np.array([])
    p = np.array(list(pmf.values()), float) if pmf else np.array([])
    colors = [GREEN if (line is not None and not pd.isna(line) and kk > line) else
              (GREY if (line is not None and not pd.isna(line) and kk == line) else BLUE) for kk in k]
    fig = go.Figure(go.Bar(x=k, y=p, marker_color=colors, hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
    if line is not None and not pd.isna(line):
        fig.add_vline(x=line, line_dash="dash", line_color=ORANGE, annotation_text=f"line {line:+g}"
                      if positive_label else f"line {line:g}")
    fig.update_xaxes(title=x_label)
    fig.update_yaxes(title="probability", tickformat=".0%")
    return _layout(fig, title)


def factors_chart(factors: list[dict], home: str, away: str):
    if not factors:
        return None
    df = pd.DataFrame(factors).sort_values("points_home")
    fig = go.Figure(go.Bar(x=df["points_home"], y=df["label"], orientation="h",
                           marker_color=[BLUE if v > 0 else ORANGE for v in df["points_home"]],
                           hovertemplate="%{y}: %{x:+.2f} pts<extra></extra>"))
    fig.update_xaxes(title=f"points toward {home} (+) / {away} (-), vs. average matchup")
    return _layout(fig, "Largest drivers of the predicted margin", height=260)


def calibration_chart(cal: pd.DataFrame, group_col: str, title: str):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color=GREY), name="perfect"))
    for name, d in cal.groupby(group_col):
        fig.add_trace(go.Scatter(x=d["mean_pred"], y=d["obs_rate"], mode="lines+markers", name=str(name),
                                 error_y=dict(type="data", symmetric=False, array=d["ci_hi"] - d["obs_rate"],
                                              arrayminus=d["obs_rate"] - d["ci_lo"], thickness=1),
                                 text=d["n"], hovertemplate="pred %{x:.2f} / obs %{y:.2f} (n=%{text})<extra></extra>"))
    fig.update_xaxes(title="forecast probability", range=[0, 1])
    fig.update_yaxes(title="observed frequency", range=[0, 1])
    return _layout(fig, title, height=380)


def trend_chart(logs: pd.DataFrame, stat: str, line: float | None, label: str):
    d = logs.sort_values("kickoff_utc").copy()
    d["x"] = d["season"].astype(str) + " " + d["week_label"].astype(str)
    d["roll5"] = d[stat].rolling(5, min_periods=1).mean()
    colors = [GREEN if (line is not None and v > line) else (RED if line is not None else BLUE) for v in d[stat]]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=d["x"], y=d[stat], marker_color=colors, name=label,
                         customdata=d["opponent"], hovertemplate="%{x} vs %{customdata}: %{y}<extra></extra>"))
    fig.add_trace(go.Scatter(x=d["x"], y=d["roll5"], mode="lines", line=dict(color=ORANGE), name="rolling L5 avg"))
    if line is not None:
        fig.add_hline(y=line, line_dash="dash", line_color=GREY, annotation_text=f"threshold {line:g}")
    fig.update_xaxes(type="category", tickangle=-45)
    return _layout(fig, None, height=340)


def usage_chart(logs: pd.DataFrame):
    d = logs.sort_values("kickoff_utc").copy()
    d["x"] = d["season"].astype(str) + " " + d["week_label"].astype(str)
    fig = go.Figure()
    for col, name, color in (("offense_pct", "snap share", BLUE), ("target_share", "target share", GREEN),
                             ("rush_share", "rush share", ORANGE)):
        if col in d and d[col].notna().any():
            fig.add_trace(go.Scatter(x=d["x"], y=d[col], mode="lines+markers", name=name, line=dict(color=color)))
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
    fig.update_xaxes(type="category", tickangle=-45)
    return _layout(fig, "Usage", height=300)


def wp_chart(plays: pd.DataFrame, home: str, away: str):
    d = plays.dropna(subset=["home_wp"]).sort_values("play_id")
    d["elapsed_min"] = (3600 - d["game_seconds_remaining"]) / 60
    fig = go.Figure(go.Scatter(x=d["elapsed_min"], y=d["home_wp"], mode="lines", line=dict(color=BLUE),
                               customdata=d["desc"], hovertemplate="%{y:.0%}<br>%{customdata}<extra></extra>"))
    fig.add_hline(y=0.5, line_dash="dot", line_color=GREY)
    fig.update_yaxes(title=f"{home} win probability", tickformat=".0%", range=[0, 1])
    fig.update_xaxes(title="game minutes elapsed")
    return _layout(fig, "Historical in-game win probability (nflfastR model via nflverse, computed after the game)",
                   height=320)


def team_trend_chart(tg: pd.DataFrame, team: str):
    d = tg[tg["team"] == team].sort_values("kickoff_utc").dropna(subset=["off_epa_play"]).copy()
    d["x"] = d["season"].astype(str) + " W" + d["week"].astype(str)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["x"], y=d["off_epa_play"].rolling(4, min_periods=1).mean(), name="offense EPA/play (4-gm avg)",
                             line=dict(color=BLUE)))
    fig.add_trace(go.Scatter(x=d["x"], y=d["def_epa_play"].rolling(4, min_periods=1).mean(),
                             name="defense EPA/play allowed (4-gm avg)", line=dict(color=ORANGE)))
    fig.add_hline(y=0, line_dash="dot", line_color=GREY)
    fig.update_xaxes(type="category", tickangle=-45)
    return _layout(fig, f"{team} efficiency trend", height=320)


def week_metric_chart(df: pd.DataFrame, x: str, y: str, color: str, title: str):
    fig = go.Figure()
    for name, d in df.groupby(color):
        fig.add_trace(go.Scatter(x=d[x], y=d[y], mode="lines+markers", name=str(name)))
    return _layout(fig, title, height=320)
