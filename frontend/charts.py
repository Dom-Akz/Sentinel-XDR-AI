"""Plotly figures used by the dashboard."""
from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Normal is neutral grey so attacks stand out; attack classes use a colour-blind-safe palette.
CLASS_COLORS = {
    "Normal": "#9AA5B1",
    "Generic": "#E69F00", "Exploits": "#D55E00", "Fuzzers": "#CC79A7", "DoS": "#0072B2",
    "Reconnaissance": "#56B4E9", "Analysis": "#009E73", "Backdoor": "#8E44AD",
    "Shellcode": "#B8860B", "Worms": "#6C757D",
}
_LAYOUT = dict(margin=dict(l=10, r=10, t=50, b=10), template="plotly_white", title_font_size=16)


def _color(label: str) -> str:
    return CLASS_COLORS.get(label, "#4C78A8")


def attack_distribution(frame: pd.DataFrame) -> go.Figure:
    attacks = frame.loc[frame["prediction"] == "Attack", "attack_type"].value_counts()
    if attacks.empty:
        fig = go.Figure()
        fig.add_annotation(text="No attacks detected at this threshold", showarrow=False, font=dict(size=14))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
    else:
        df = attacks.rename_axis("attack_type").reset_index(name="flows").sort_values("flows")
        fig = px.bar(df, x="flows", y="attack_type", orientation="h", text="flows",
                     color="attack_type", color_discrete_map=CLASS_COLORS)
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(showlegend=False, xaxis_title="Flagged flows", yaxis_title=None)
    fig.update_layout(title="Detected attacks by type", height=340, **_LAYOUT)
    return fig


def decision_split(frame: pd.DataFrame) -> go.Figure:
    counts = frame["prediction"].value_counts()
    labels = ["Normal", "Attack"]
    fig = go.Figure(go.Pie(
        labels=labels, values=[int(counts.get(k, 0)) for k in labels], hole=0.55,
        marker=dict(colors=[CLASS_COLORS["Normal"], "#D55E00"]), sort=False, textinfo="percent+label",
    ))
    fig.update_layout(title="Normal vs suspicious", showlegend=False, height=340, **_LAYOUT)
    return fig


def confidence_histogram(frame: pd.DataFrame) -> go.Figure:
    fig = px.histogram(frame, x="confidence", color="prediction", nbins=30, barmode="overlay", opacity=0.75,
                       color_discrete_map={"Normal": CLASS_COLORS["Normal"], "Attack": "#D55E00"})
    fig.update_layout(title="Confidence of the decisions", xaxis_title="Confidence", yaxis_title="Flows",
                      legend_title=None, height=340, **_LAYOUT)
    fig.update_xaxes(range=[0.4, 1.0])
    return fig


def confusion_matrix_fig(matrix: list[list[int]], labels: list[str], title: str) -> go.Figure:
    df = pd.DataFrame(matrix, index=labels, columns=labels)
    fig = px.imshow(df, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                    labels=dict(x="Predicted", y="True", color="Flows"))
    fig.update_layout(title=title, height=max(320, 40 * len(labels) + 120), coloraxis_showscale=False, **_LAYOUT)
    fig.update_xaxes(side="bottom")
    return fig


def contributions_fig(features: list[dict[str, Any]], explained_class: str) -> go.Figure:
    df = pd.DataFrame(features).iloc[::-1]
    colors = ["#D55E00" if d == "toward" else "#0072B2" for d in df["direction"]]
    labels = [f"{f} = {v:.4g}" if isinstance(v, (int, float)) else f"{f} = {v}"
              for f, v in zip(df["feature"], df["value"])]
    fig = go.Figure(go.Bar(x=df["contribution"], y=labels, orientation="h", marker_color=colors))
    fig.update_layout(
        title=f"Feature contributions (SHAP) for class '{explained_class}'",
        xaxis_title=f"Pushes away from '{explained_class}'   <-   0   ->   pushes toward '{explained_class}'",
        height=max(280, 34 * len(df) + 110), **_LAYOUT)
    return fig


def threshold_sweep_fig(sweep: list[dict[str, Any]], current: float | None = None) -> go.Figure:
    df = pd.DataFrame(sweep)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["threshold"], y=df["fn"], name="Missed attacks (FN)", mode="lines+markers",
                             line=dict(color="#D55E00")))
    fig.add_trace(go.Scatter(x=df["threshold"], y=df["fp"], name="False alarms (FP)", mode="lines+markers",
                             line=dict(color="#0072B2")))
    if current is not None:
        fig.add_vline(x=current, line_dash="dot", line_color="#666")
    fig.update_layout(title="Validation set: missed attacks vs false alarms by threshold",
                      xaxis_title="Decision threshold on P(attack)", yaxis_title="Flows",
                      height=340, legend=dict(orientation="h", y=-0.25), **_LAYOUT)
    return fig
