"""'Explore the data' tab: statistics of the TRAINING file, read from reports/exploration.json.

Standalone module. To add it to the dashboard (frontend/app.py), import it and add one tab:

    from frontend import exploration
    ...
    t1, t2, t3, t4 = st.tabs(["Analysis", "Model & evaluation", "Explore the data", "Help"])
    with t3:
        exploration.render_exploration()

The JSON is produced by `python -m training.explore`. The tab never loads the CSV and never reads the test file.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.charts import CLASS_COLORS

EXPLORATION_FILE = "exploration.json"
ATTACK_COLOR = "#D55E00"
_LAYOUT = dict(margin=dict(l=10, r=10, t=50, b=10), template="plotly_white", title_font_size=16)


# ----------------------------------------------------------------------------- loading
def reports_path(reports_dir: str | Path | None = None) -> Path:
    return Path(reports_dir or os.getenv("IDS_REPORTS_DIR", "reports")) / EXPLORATION_FILE


def load_exploration(reports_dir: str | Path | None = None) -> dict | None:
    """Return the exploration data, or None when the file is missing or unreadable."""
    p = reports_path(reports_dir)
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


# ----------------------------------------------------------------------------- figures (pure functions)
def class_balance_figure(counts: dict[str, dict[str, int]], after_dedup: bool) -> go.Figure:
    data = counts["after_dedup" if after_dedup else "raw"]
    s = pd.Series(data).sort_values()
    fig = go.Figure(go.Bar(
        x=s.values, y=s.index, orientation="h", text=[f"{v:,}" for v in s.values], textposition="outside",
        cliponaxis=False, marker_color=[CLASS_COLORS.get(k, "#4C78A8") for k in s.index]))
    fig.update_layout(title="Flows per class (training file" + (", duplicates removed)" if after_dedup else ")"),
                      xaxis_title="Flows", yaxis_title=None, height=380, **_LAYOUT)
    return fig


def _tick_label(v: float) -> str:
    return f"{v:.3g}"


def histogram_figure(feature: str, hist: dict, log_counts: bool = False) -> go.Figure:
    edges = hist["edges"]
    n = len(hist["normal"])
    labels = [f"{_tick_label(edges[i])} to {_tick_label(edges[i + 1])}" for i in range(n)] if n > 1 \
        else [_tick_label(edges[0])]
    fig = go.Figure()
    fig.add_bar(x=list(range(n)), y=hist["normal"], name="Normal", marker_color=CLASS_COLORS["Normal"],
                customdata=labels, hovertemplate="%{customdata}<br>Normal flows: %{y}<extra></extra>")
    fig.add_bar(x=list(range(n)), y=hist["attack"], name="Attack", marker_color=ATTACK_COLOR,
                customdata=labels, hovertemplate="%{customdata}<br>Attack flows: %{y}<extra></extra>")
    step = max(1, n // 6)
    ticks = list(range(0, n, step))
    fig.update_xaxes(tickmode="array", tickvals=ticks,
                     ticktext=[_tick_label(edges[i]) for i in ticks] if n > 1 else [_tick_label(edges[0])],
                     title=f"{feature} (log-compressed axis, original units)")
    fig.update_yaxes(title="Flows", type="log" if log_counts else "linear")
    fig.update_layout(barmode="overlay", title=f"Distribution of {feature}: Normal vs Attack", height=380,
                      legend_title=None, **_LAYOUT)
    fig.update_traces(opacity=0.75)
    return fig


def ranking_figure(ranking: list[dict], top: int = 15) -> go.Figure:
    df = pd.DataFrame(ranking).head(top).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=df["separation"], y=df["feature"], orientation="h", text=[f"{v:.2f}" for v in df["separation"]],
        textposition="outside", cliponaxis=False,
        marker_color=[ATTACK_COLOR if h == "attack" else CLASS_COLORS["Normal"] for h in df["higher_means"]],
        customdata=df["higher_means"],
        hovertemplate="%{y}: separation %{x:.3f}<br>higher value means %{customdata}<extra></extra>"))
    fig.update_xaxes(range=[0.5, 1.0], title="Single-feature separation (ROC-AUC, 0.5 = none, 1.0 = perfect)")
    fig.update_layout(title=f"Top {top} most informative features (orange: higher value = attack; "
                            "grey: higher value = normal)", height=460, **_LAYOUT)
    return fig


def categorical_figure(name: str, top: list[dict]) -> go.Figure:
    df = pd.DataFrame(top).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=df["attack_share"], y=df["value"], orientation="h",
        text=[f"{s:.0%}  ({n:,} flows)" for s, n in zip(df["attack_share"], df["flows"])],
        textposition="outside", cliponaxis=False, marker_color=ATTACK_COLOR))
    fig.update_xaxes(range=[0, 1.25], tickformat=".0%", title="Share of attack flows")
    fig.update_layout(title=f"'{name}': most frequent values and their attack share",
                      height=max(260, 28 * len(df) + 90), **_LAYOUT)
    return fig


# ----------------------------------------------------------------------------- the tab
def render_exploration(reports_dir: str | Path | None = None) -> None:
    data = load_exploration(reports_dir)
    if data is None:
        st.info("No exploration data yet. Create it once from the project folder:  \n"
                "`python -m training.explore`  \n"
                "(with Docker: add the three `-v` folder options and run it in the image). "
                "It reads only the training file and writes `reports/exploration.json`.")
        return

    if data.get("is_synthetic"):
        st.warning("These statistics come from SYNTHETIC data (plumbing test), not from UNSW-NB15.")
    st.caption(f"Source: {data.get('source') or 'training file'} - {data.get('scope', '')}")

    o = data["overview"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training flows", f"{o['rows']:,}")
    c2.metric("Features", f"{o['n_features']}", help=f"{o['numeric_features']} numeric + "
              f"{len(o['categorical_features'])} categorical ({', '.join(o['categorical_features'])})")
    c3.metric("Attack share", f"{o['attack_share']:.1%}")
    c4.metric("Missing values", f"{o['missing_values']:,}")

    st.subheader("Data quality")
    q1, q2, q3 = st.columns(3)
    q1.metric("Duplicate rows (features and class)", f"{o['duplicate_rows_features_and_class']:,}",
              help="Identical rows. They are removed before training so the model cannot just memorise repeats.")
    q2.metric("Rows left after de-duplication", f"{o['rows_after_dedup']:,}")
    q3.metric("Feature vectors with conflicting labels", f"{o['feature_vectors_with_conflicting_labels']:,}",
              help="The same feature values appear with different classes: no model can get these all right.")

    st.subheader("Class balance")
    dedup = st.toggle("Remove duplicates", value=False, key="explore_dedup")
    st.plotly_chart(class_balance_figure(data["class_counts"], dedup), width="stretch")
    counts = data["class_counts"]["after_dedup" if dedup else "raw"]
    if counts:
        big, small = max(counts, key=counts.get), min(counts, key=counts.get)
        st.caption(f"Largest class: {big} ({counts[big]:,}). Smallest: {small} ({counts[small]:,}), "
                   f"{counts[big] / max(counts[small], 1):,.0f} times fewer. Rare classes are hard to learn and "
                   "their per-class scores are unstable.")

    st.subheader("Explore one feature")
    features = [r["feature"] for r in data["numeric_summary"]]
    ranked = [r["feature"] for r in data["feature_ranking"]]
    choice = st.selectbox("Numeric feature (sorted from most to least informative)", ranked or features,
                          key="explore_feature")
    left, right = st.columns([3, 2])
    with left:
        log_y = st.toggle("Log scale for flow counts", value=False, key="explore_logy")
        st.plotly_chart(histogram_figure(choice, data["histograms"][choice], log_y), width="stretch")
        h = data["histograms"][choice]
        if h.get("folded_low") or h.get("folded_high"):
            st.caption(f"{h['folded_low'] + h['folded_high']:,} extreme flows are folded into the first/last bar.")
    with right:
        row = next(r for r in data["numeric_summary"] if r["feature"] == choice)
        rank = next(r for r in data["feature_ranking"] if r["feature"] == choice)
        st.markdown(f"**{choice}**")
        stats = pd.DataFrame({"value": {
            "mean": row["mean"], "std": row["std"], "min": row["min"], "1st percentile": row["p1"],
            "median": row["median"], "99th percentile": row["p99"], "max": row["max"],
            "share of zeros": row["zero_share"], "skew": row["skew"],
            "median (Normal flows)": row["median_normal"], "median (Attack flows)": row["median_attack"],
            "single-feature separation": rank["separation"]}})
        st.dataframe(stats.style.format("{:,.4g}"), width="stretch", height=36 * (len(stats) + 1) + 3)
        st.caption(f"A higher {choice} tends to mean **{rank['higher_means']}** "
                   f"(separation {rank['separation']:.2f}; 0.5 = no information).")

    st.subheader("Which features carry the most information?")
    st.plotly_chart(ranking_figure(data["feature_ranking"]), width="stretch")
    st.caption("Each bar is one feature used alone to tell attack from normal. High bars are what the models can "
               "exploit; this is correlation in a lab dataset, not proof of cause.")

    st.subheader("Categorical features")
    cat_names = list(data["categorical"])
    if cat_names:
        pick = st.radio("Feature", cat_names, horizontal=True, key="explore_cat")
        info = data["categorical"][pick]
        st.plotly_chart(categorical_figure(pick, info["top"]), width="stretch")
        st.caption(f"{info['n_unique']} distinct values; the {len(info['top'])} most frequent are shown.")

    st.subheader("Features that say almost the same thing")
    pairs = data.get("high_correlations", [])
    if pairs:
        st.dataframe(pd.DataFrame(pairs).rename(columns={"a": "feature A", "b": "feature B",
                                                         "abs_pearson": "|correlation|"}),
                     hide_index=True, width="stretch")
        st.caption("Pairs with |correlation| >= 0.9 after log-compression. Redundant features are harmless for "
                   "tree models but make linear coefficients and SHAP shares harder to read.")
    else:
        st.caption("No feature pair has |correlation| >= 0.9.")

    st.subheader("What each class looks like")
    profile = pd.DataFrame(data["class_profile"]).T
    chosen = st.multiselect("Features to compare (median per class)", features,
                            default=ranked[:6] if ranked else features[:6], key="explore_profile")
    if chosen:
        st.dataframe(profile[chosen].style.format("{:,.4g}"), width="stretch")

    with st.expander("How to read this tab"):
        for n in data.get("notes", []):
            st.markdown(f"- {n}")
