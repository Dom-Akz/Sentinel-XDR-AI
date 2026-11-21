"""Model comparison + calibration sections for the 'Model & evaluation' tab. Standalone module.

It reads CSV/JSON files written by the training scripts (default folder: reports/, or $IDS_REPORTS_DIR):

    model_comparison.csv                  python -m training.train                 (Logistic Regression, Random Forest, HGB)
    isolation_forest_comparison_row.csv   python -m training.isolation_forest     (anomaly detector)
    mlp_comparison_row.csv                python -m training.mlp                   (PyTorch MLP)
    calibration_summary.csv / _reliability.csv   python -m training.calibration

and never needs the API, the model files or the datasets. Whatever is missing is simply reported with the
command that creates it.

To add it to the dashboard (frontend/app.py):

    from frontend import comparison
    ...
    with t2:
        model_tab(info, threshold)
        comparison.render_comparison()

(The old 'Model comparison' table inside model_tab only knows the three supervised models; you can keep it
or delete that block, this module shows all five.)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.charts import CLASS_COLORS

COMPARISON_FILES = ("model_comparison.csv", "isolation_forest_comparison_row.csv", "mlp_comparison_row.csv")
JSON_FILES = ("isolation_forest_metrics.json", "mlp_metrics.json", "calibration_metrics.json")
ORDER = ["logistic_regression", "random_forest", "hist_gradient_boosting", "isolation_forest", "mlp_pytorch"]
LABELS = {
    "logistic_regression": "Logistic Regression", "random_forest": "Random Forest",
    "hist_gradient_boosting": "Hist. Gradient Boosting", "isolation_forest": "Isolation Forest",
    "mlp_pytorch": "MLP (PyTorch)",
}
COLORS = {
    "logistic_regression": "#6C757D", "random_forest": "#0072B2", "hist_gradient_boosting": "#56B4E9",
    "isolation_forest": "#D55E00", "mlp_pytorch": "#009E73",
}
SHORT = {"logistic_regression": "LogReg", "random_forest": "RF", "hist_gradient_boosting": "HGB",
         "isolation_forest": "IsoForest", "mlp_pytorch": "MLP"}
HOW_TO_CREATE = {
    "model_comparison.csv": "`python -m training.train`",
    "isolation_forest_comparison_row.csv": "`python -m training.isolation_forest`",
    "mlp_comparison_row.csv": "`python -m training.mlp`",
}
_LAYOUT = dict(margin=dict(l=10, r=10, t=50, b=10), template="plotly_white", title_font_size=16)


def label(model: str) -> str:
    return LABELS.get(model, model.replace("_", " "))


def reports_folder(reports_dir: str | Path | None = None) -> Path:
    return Path(reports_dir or os.getenv("IDS_REPORTS_DIR", "reports"))


# ----------------------------------------------------------------------------- loading
def _read_csv(path: Path) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(path)
    except (OSError, ValueError):  # missing, empty or unreadable
        return None
    return df if len(df) else None


def load_comparison(reports_dir: str | Path | None = None) -> tuple[pd.DataFrame | None, list[str]]:
    """All models in one table (one row per model) + the names of the files that were not found."""
    base = reports_folder(reports_dir)
    frames, missing = [], []
    for name in COMPARISON_FILES:
        df = _read_csv(base / name)
        (frames if df is not None else missing).append(df if df is not None else name)
    if not frames:
        return None, missing
    df = pd.concat(frames, ignore_index=True).drop_duplicates("model", keep="last")
    rank = {m: i for i, m in enumerate(ORDER)}
    df = df.assign(_rank=df["model"].map(rank).fillna(len(ORDER))).sort_values("_rank", kind="stable")
    return df.drop(columns="_rank").reset_index(drop=True), missing


def load_calibration(reports_dir: str | Path | None = None) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    base = reports_folder(reports_dir)
    return _read_csv(base / "calibration_summary.csv"), _read_csv(base / "calibration_reliability.csv")


def any_synthetic(reports_dir: str | Path | None = None) -> bool:
    """True when one of the result files says it was produced from SYNTHETIC (plumbing-test) data."""
    base = reports_folder(reports_dir)
    for name in JSON_FILES:
        try:
            if json.loads((base / name).read_text()).get("is_synthetic"):
                return True
        except (OSError, ValueError, AttributeError):
            continue
    return False


# ----------------------------------------------------------------------------- tables and text
def display_table(df: pd.DataFrame) -> pd.DataFrame:
    """Readable column names; macro-F1 is '-' for models that do not predict attack classes."""
    out = pd.DataFrame({
        "Model": [f"{label(m)} ({r})" for m, r in zip(df["model"], df["role"])],
        "Macro-F1": ["-" if pd.isna(v) else f"{v:.3f}" for v in df["macro_f1"]],
        # 10-class accuracy. An anomaly detector has no class output (its stored 'accuracy' is the binary one),
        # so it gets '-' here instead of a number that would not be comparable.
        "Accuracy (10 classes)": ["-" if (pd.isna(a) or pd.isna(m)) else f"{a:.3f}"
                                  for a, m in zip(df["accuracy"], df["macro_f1"])],
        "Precision": df["binary_precision"],
        "Recall": df["binary_recall"], "F1": df["binary_f1"], "FPR": df["binary_fpr"],
        "Missed attacks (FN)": df["false_negatives"], "False alarms (FP)": df["false_positives"],
        "PR-AUC": df["pr_auc"], "ms / 1000 flows": df["latency_ms_per_1000"], "Fit time (s)": df["fit_seconds"],
    })
    return out


def calibration_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Readable calibration summary (log-loss stays in the CSV)."""
    return pd.DataFrame({
        "Model": [label(m) for m in summary["model"]], "Correction": summary["method"],
        "Brier before": summary["brier_before"], "Brier after": summary["brier_after"],
        "ECE before": summary["ece_before"], "ECE after": summary["ece_after"],
        "Missed attacks at 0.5, before": summary["missed_attacks_at_0.5_before"],
        "Missed attacks at 0.5, after": summary["missed_attacks_at_0.5_after"],
        "False alarms at 0.5, before": summary["false_alarms_at_0.5_before"],
        "False alarms at 0.5, after": summary["false_alarms_at_0.5_after"],
    })


def calibration_verdicts(summary: pd.DataFrame) -> list[tuple[str, str]]:
    """One plain sentence per model: did calibration help on the test file? kind is 'good', 'bad' or 'neutral'."""
    out = []
    for _, r in summary.iterrows():
        name = label(r["model"])
        if r["method"] == "none":
            out.append(("neutral", f"{name}: no correction beat the raw probabilities on validation, so none is applied."))
            continue
        d = r["brier_after"] - r["brier_before"]
        if abs(d) < 1e-6:
            kind, word = "neutral", "unchanged"
        elif d < 0:
            kind, word = "good", "better"
        else:
            kind, word = "bad", "WORSE"
        out.append((kind, f"{name} ({r['method']}): Brier {r['brier_before']:.4f} -> {r['brier_after']:.4f} ({word}), "
                          f"ECE {r['ece_before']:.4f} -> {r['ece_after']:.4f} on the official test set."))
    return out


# ----------------------------------------------------------------------------- figures (pure functions)
def operating_points_figure(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    positions = ["top center", "bottom center"]  # alternate so that neighbouring labels do not overlap
    for i, (_, r) in enumerate(df.iterrows()):
        m = r["model"]
        fig.add_trace(go.Scatter(
            x=[r["binary_fpr"]], y=[r["binary_recall"]], mode="markers+text", name=label(m),
            text=[SHORT.get(m, label(m))], textposition=positions[i % 2],
            marker=dict(size=15, color=COLORS.get(m, "#4C78A8")),
            hovertemplate=f"{label(m)}<br>false-alarm rate %{{x:.3f}}<br>recall %{{y:.3f}}<extra></extra>"))
    xmax = max(0.05, float(df["binary_fpr"].max()) * 1.25)
    fig.update_xaxes(range=[0, min(1.0, xmax)], title="False-alarm rate on Normal flows (lower is better)")
    fig.update_yaxes(range=[0, 1.05], title="Share of attacks caught (higher is better)")
    fig.update_layout(title="Detection vs false alarms (threshold 0.5): top-left is best", showlegend=False,
                      height=420, **_LAYOUT)
    return fig


def cost_figure(df: pd.DataFrame) -> go.Figure:
    names = [label(m) for m in df["model"]]
    fig = go.Figure()
    fig.add_bar(x=names, y=df["fit_seconds"], name="Training time (s)", marker_color="#0072B2",
                text=[f"{v:.3g}" for v in df["fit_seconds"]], textposition="outside")
    fig.add_bar(x=names, y=df["latency_ms_per_1000"], name="Inference (ms per 1000 flows)", marker_color="#E69F00",
                text=[f"{v:.3g}" for v in df["latency_ms_per_1000"]], textposition="outside")
    fig.update_yaxes(type="log", title="Log scale", tickmode="array",
                     tickvals=[0.01, 0.1, 1, 10, 100, 1000, 10000],
                     ticktext=["0.01", "0.1", "1", "10", "100", "1000", "10000"])
    fig.update_layout(barmode="group", title="Cost: training time and inference time", height=420,
                      legend=dict(orientation="h", y=-0.2), **_LAYOUT)
    return fig


def reliability_figure(rel: pd.DataFrame, model: str, split: str = "test") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect calibration",
                             line=dict(dash="dash", color="#9AA5B1")))
    for stage, color in (("before", "#D55E00"), ("after", "#0072B2")):
        d = rel[(rel["model"] == model) & (rel["split"] == split) & (rel["stage"] == stage) & (rel["n"] > 0)]
        fig.add_trace(go.Scatter(
            x=d["mean_predicted"], y=d["observed_attack_share"], mode="lines+markers", name=f"{stage} calibration",
            line=dict(color=color), marker=dict(size=9), customdata=d["n"],
            hovertemplate="predicted %{x:.2f}<br>observed %{y:.2f}<br>%{customdata:,} flows<extra></extra>"))
    fig.update_xaxes(range=[0, 1], title="Predicted P(attack)")
    fig.update_yaxes(range=[0, 1], title="Observed share of attacks")
    fig.update_layout(title=f"Reliability diagram: {label(model)} ({split} set)", height=420,
                      legend=dict(orientation="h", y=-0.2), **_LAYOUT)
    return fig


def detection_rate_figure(per_class: pd.DataFrame) -> go.Figure:
    df = per_class.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=df["rate"], y=df["class"], orientation="h", text=[f"{v:.0%}" for v in df["rate"]], textposition="outside",
        cliponaxis=False, marker_color=[CLASS_COLORS.get(c, "#4C78A8") for c in df["class"]],
        customdata=df["support"], hovertemplate="%{y}: %{x:.1%} of %{customdata:,} flows<extra></extra>"))
    fig.update_xaxes(range=[0, 1.15], tickformat=".0%", title="Flagged as attack")
    fig.update_layout(title="Isolation Forest: detection rate per class (Normal = false-alarm rate)",
                      height=400, **_LAYOUT)
    return fig


def training_curve_figure(curve: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve["epoch"], y=curve["train_loss"], mode="lines+markers", name="training loss",
                             line=dict(color="#0072B2")))
    if "val_loss" in curve and curve["val_loss"].notna().any():
        fig.add_trace(go.Scatter(x=curve["epoch"], y=curve["val_loss"], mode="lines+markers", name="validation loss",
                                 line=dict(color="#D55E00")))
    fig.update_xaxes(title="Epoch")
    fig.update_yaxes(title="Cross-entropy loss")
    fig.update_layout(title="MLP training curve", height=380, legend=dict(orientation="h", y=-0.2), **_LAYOUT)
    return fig


# ----------------------------------------------------------------------------- the sections
def render_comparison(reports_dir: str | Path | None = None) -> None:
    base = reports_folder(reports_dir)
    if any_synthetic(base):
        st.warning("Some of these results come from SYNTHETIC data (plumbing test): they have no meaning "
                   "for intrusion detection.")
    _comparison_section(base, reports_dir)
    _calibration_section(reports_dir)
    _details_section(base)


def _comparison_section(base: Path, reports_dir) -> None:
    st.subheader("All models compared on the official test set")
    df, missing = load_comparison(reports_dir)
    if df is None:
        st.info("No comparison files yet. Run `python -m training.train` first (and then the other models below).")
        return
    for name in missing:
        st.info(f"Not shown yet: {HOW_TO_CREATE[name]} creates `{name}`.")
    fmt = {k: st.column_config.NumberColumn(format="%.3f") for k in
           ("Precision", "Recall", "F1", "FPR", "PR-AUC", "ms / 1000 flows", "Fit time (s)")}
    fmt.update({k: st.column_config.NumberColumn(format="%d") for k in ("Missed attacks (FN)", "False alarms (FP)")})
    st.dataframe(display_table(df), hide_index=True, width="stretch", column_config=fmt)
    st.caption("Binary columns treat Normal vs Attack at the default threshold. Macro-F1 is over the 10 classes; "
               "so is the 10-class accuracy; both are '-' for the Isolation Forest, which only says 'unusual' and cannot name the attack. "
               "The Isolation Forest is tuned for a 5% false-alarm budget, the others for 0.5, so compare them "
               "with PR-AUC rather than with Recall alone.")
    left, right = st.columns(2)
    left.plotly_chart(operating_points_figure(df), width="stretch")
    right.plotly_chart(cost_figure(df), width="stretch")

    with st.expander("Rows seen in training (same table, restricted to unseen test rows)"):
        cols = df[["model", "recall_on_unseen_rows", "fpr_on_unseen_rows"]].copy()
        cols["model"] = [label(m) for m in cols["model"]]
        st.dataframe(cols.rename(columns={"model": "Model", "recall_on_unseen_rows": "Recall (unseen rows)",
                                          "fpr_on_unseen_rows": "FPR (unseen rows)"}),
                     hide_index=True, width="stretch", column_config={
            k: st.column_config.NumberColumn(format="%.3f") for k in ("Recall (unseen rows)", "FPR (unseen rows)")})
        st.caption("About 10% of the test rows have features identical to a training row, which flatters the "
                   "scores. This is the more honest view.")


def _calibration_section(reports_dir) -> None:
    st.subheader("Probability calibration")
    summary, rel = load_calibration(reports_dir)
    if summary is None or rel is None:
        st.info("Not shown yet: `python -m training.calibration` creates the calibration results.")
        return
    st.caption("Is P(attack) trustworthy? Among flows scored 0.8, about 80% should really be attacks. "
               "The correction is learned on the validation split only and measured on the test set. "
               "Brier score and ECE: lower is better.")
    for kind, text in calibration_verdicts(summary):
        {"good": st.success, "bad": st.warning, "neutral": st.info}[kind](text)
    table = calibration_table(summary)
    fmt = {c: st.column_config.NumberColumn(format="%.4f") for c in table.columns if c.startswith(("Brier", "ECE"))}
    fmt.update({c: st.column_config.NumberColumn(format="%d") for c in table.columns
                if c.startswith(("Missed", "False"))})
    st.dataframe(table, hide_index=True, width="stretch", column_config=fmt)
    models = list(summary["model"])
    c1, c2 = st.columns(2)
    model = c1.selectbox("Model", models, format_func=label, key="cmp_cal_model")
    split = c2.radio("Data", ["test", "validation"], horizontal=True, key="cmp_cal_split",
                     help="'validation' is the data the correction was learned on (in-sample).")
    st.plotly_chart(reliability_figure(rel, model, split), width="stretch")
    st.caption("Points on the dashed line are perfectly calibrated; below it the model is over-confident, above it "
               "under-confident. Calibration changes what threshold 0.5 means, so missed attacks and false alarms "
               "move too (see the columns at 0.5 above).")


def _details_section(base: Path) -> None:
    per_class = _read_csv(base / "isolation_forest_per_class.csv")
    curve = _read_csv(base / "mlp_training_curve.csv")
    if per_class is None and curve is None:
        return
    with st.expander("Details: Isolation Forest per class and MLP training curve"):
        if per_class is not None:
            st.plotly_chart(detection_rate_figure(per_class), width="stretch")
        if curve is not None:
            st.plotly_chart(training_curve_figure(curve), width="stretch")
            st.caption("If the validation loss is still falling at the last epoch, the network had not finished "
                       "learning: give it more epochs (`--max-epochs`).")
