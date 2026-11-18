"""Streamlit dashboard for the network intrusion detection API.

Run from the project root (API must be running):
    streamlit run frontend/app.py
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from frontend.api_client import APIClient, APIError
from frontend import analysis, charts, comparison, exploration

DEFAULT_API = os.getenv("IDS_API_URL", "http://127.0.0.1:8000")
DATASET_URL = "https://research.unsw.edu.au/projects/unsw-nb15-dataset"
MAX_TABLE_ROWS = 20000

st.set_page_config(page_title="Network IDS", page_icon="🛡️", layout="wide")


def get_health(client: APIClient) -> tuple[dict | None, str | None]:
    try:
        return client.health(), None
    except APIError as exc:
        return None, exc.message


def get_model_info(client: APIClient) -> dict | None:
    try:
        return client.model_info()
    except APIError:
        return None


def flow_as_dict(source: pd.DataFrame, idx: int) -> dict:
    """One uploaded row as a JSON-safe dict (NaN -> null, numpy -> python)."""
    return json.loads(source.iloc[[idx]].to_json(orient="records"))[0]


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def sidebar() -> tuple[APIClient, dict | None, float]:
    st.sidebar.header("Settings")
    api_url = st.sidebar.text_input("API address", value=DEFAULT_API)
    client = APIClient(api_url)
    health, err = get_health(client)
    if health is None:
        st.sidebar.error(err)
    elif not health["model_loaded"]:
        st.sidebar.error(health.get("detail") or "The API has no trained model.")
    else:
        st.sidebar.success(f"API online · {health['model']}")
        st.sidebar.caption(f"Trained on: {health.get('trained_on')}")

    info = get_model_info(client) if health and health["model_loaded"] else None
    default_t = float(info["default_threshold"]) if info else 0.5
    threshold = st.sidebar.slider(
        "Detection threshold",
        0.05,
        0.95,
        default_t,
        0.05,
        help="A flow is flagged as an attack when its attack probability is at least this value. "
        "Lower = fewer missed attacks (false negatives) but more false alarms (false positives). "
        "Higher = the opposite. Changing it updates all results instantly.",
    )
    st.sidebar.caption("Lower threshold: fewer missed attacks, more false alarms.")
    return client, info, threshold


def run_analysis(client: APIClient, uploaded, threshold: float) -> None:
    content = uploaded.getvalue()
    try:
        source = pd.read_csv(io.BytesIO(content), low_memory=False)
    except Exception as exc:
        st.error(f"This file could not be read as CSV: {exc}")
        return
    with st.spinner(f"Analysing {len(source):,} flows..."):
        try:
            response = client.predict_csv(
                content, uploaded.name, threshold=threshold, explain_limit=25
            )
        except APIError as exc:
            st.session_state.pop("analysis", None)
            st.error(exc.message)
            d = exc.details if isinstance(exc.details, dict) else {}
            if d.get("missing_columns"):
                with st.expander("Columns the model expects"):
                    st.code(", ".join(d["expected_columns"]))
            if d.get("invalid_numeric_columns"):
                st.json(d["invalid_numeric_columns"])
            return
    st.session_state["analysis"] = {
        "name": uploaded.name,
        "key": hashlib.md5(content).hexdigest()[:10],
        "source": source,
        "response": response,
    }
    st.session_state.pop("explanations", None)


def kpi_row(frame: pd.DataFrame, response: dict) -> None:
    n = len(frame)
    n_att = int((frame["prediction"] == "Attack").sum())
    c = st.columns(5)
    c[0].metric("Flows analysed", f"{n:,}")
    c[1].metric("Normal", f"{n - n_att:,}")
    c[2].metric("Suspicious", f"{n_att:,}")
    c[3].metric("Suspicious share", pct(n_att / n) if n else "-")
    c[4].metric("Mean confidence", pct(float(frame["confidence"].mean())) if n else "-")
    st.caption(
        f"Model inference: {response['inference_ms'] / 1000:.2f}s for {n:,} flows "
        f"(including up to 25 SHAP explanations)."
    )


def ground_truth_section(frame: pd.DataFrame) -> None:
    ev = analysis.evaluate(frame)
    if ev is None:
        return
    st.subheader("Check against the labels in your file")
    st.caption(
        "Your file contains the true labels, so the detector can be scored at the current threshold."
    )
    c = st.columns(6)
    c[0].metric("Accuracy", pct(ev["accuracy"]))
    c[1].metric(
        "Precision",
        pct(ev["precision"]),
        help="Of the flows flagged, how many were real attacks.",
    )
    c[2].metric(
        "Recall", pct(ev["recall"]), help="Of the real attacks, how many were caught."
    )
    c[3].metric("F1-score", pct(ev["f1"]))
    c[4].metric(
        "Missed attacks (FN)",
        f"{ev['fn']:,}",
        help=f"{pct(ev['fnr'])} of real attacks were missed.",
    )
    c[5].metric(
        "False alarms (FP)",
        f"{ev['fp']:,}",
        help=f"{pct(ev['fpr'])} of normal flows were flagged.",
    )
    left, right = st.columns(2)
    left.plotly_chart(
        charts.confusion_matrix_fig(
            ev["binary_matrix"], ["Normal", "Attack"], "Normal vs Attack"
        ),
        width="stretch",
    )
    if ev["multiclass"]:
        mc = ev["multiclass"]
        right.plotly_chart(
            charts.confusion_matrix_fig(
                mc["matrix"], mc["labels"], "By attack category"
            ),
            width="stretch",
        )
        with st.expander("Per-category precision / recall"):
            st.dataframe(
                mc["per_class"],
                hide_index=True,
                width="stretch",
                column_config={
                    k: st.column_config.NumberColumn(format="%.3f")
                    for k in ("precision", "recall", "f1")
                },
            )


def tables_section(frame: pd.DataFrame) -> int | None:
    """Show alert tables; returns the flow index selected in a table, if any."""
    cols = (
        ["flow_index", "prediction", "attack_type", "confidence", "attack_probability"]
        + [c for c in analysis.CONTEXT_COLUMNS if c in frame.columns]
        + [c for c in ("true_label",) if c in frame.columns]
    )
    cfg = {
        "confidence": st.column_config.NumberColumn("Confidence", format="%.3f"),
        "attack_probability": st.column_config.NumberColumn("P(attack)", format="%.3f"),
        "flow_index": st.column_config.NumberColumn("Flow #"),
        "true_label": st.column_config.TextColumn("True label"),
    }
    alerts_tab, all_tab = st.tabs(["Detected attacks", "All flows"])
    selected: int | None = None

    with alerts_tab:
        alerts = frame[frame["prediction"] == "Attack"]
        if alerts.empty:
            st.info(
                "No flow reaches the current threshold. Lower it in the sidebar to see more candidates."
            )
        else:
            f1, f2 = st.columns([2, 1])
            types = sorted(alerts["attack_type"].unique())
            chosen = f1.multiselect("Attack types", types, default=types)
            min_conf = f2.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05)
            view = alerts[
                alerts["attack_type"].isin(chosen) & (alerts["confidence"] >= min_conf)
            ]
            view = view.sort_values("confidence", ascending=False)
            st.caption(
                f"{len(view):,} flow(s). Select a row to explain it below."
                + (
                    f" Showing the top {MAX_TABLE_ROWS:,}."
                    if len(view) > MAX_TABLE_ROWS
                    else ""
                )
            )
            shown = view.head(MAX_TABLE_ROWS)[cols].reset_index(drop=True)
            event = st.dataframe(
                shown,
                hide_index=True,
                width="stretch",
                column_config=cfg,
                on_select="rerun",
                selection_mode="single-row",
                key="alerts_table",
            )
            if event.selection.rows:
                selected = int(shown.iloc[event.selection.rows[0]]["flow_index"])

    with all_tab:
        st.caption("Every analysed flow, most suspicious first.")
        shown_all = frame.sort_values("attack_probability", ascending=False).head(
            MAX_TABLE_ROWS
        )[cols]
        st.dataframe(
            shown_all.reset_index(drop=True),
            hide_index=True,
            width="stretch",
            column_config=cfg,
        )

        if "true_attack" in frame:
            fn = frame[(frame["true_attack"]) & (frame["prediction"] == "Normal")]
            fp = frame[(~frame["true_attack"]) & (frame["prediction"] == "Attack")]
            e1, e2 = st.columns(2)
            e1.markdown(f"**Missed attacks (false negatives): {len(fn):,}**")
            e1.dataframe(
                fn.sort_values("attack_probability", ascending=False)[cols]
                .head(500)
                .reset_index(drop=True),
                hide_index=True,
                width="stretch",
                column_config=cfg,
            )
            e2.markdown(f"**False alarms (false positives): {len(fp):,}**")
            e2.dataframe(
                fp.sort_values("attack_probability", ascending=False)[cols]
                .head(500)
                .reset_index(drop=True),
                hide_index=True,
                width="stretch",
                column_config=cfg,
            )
    return selected


def explanation_section(
    client: APIClient,
    a: dict,
    frame: pd.DataFrame,
    selected: int | None,
    threshold: float,
) -> None:
    st.subheader("Why was this flow classified this way?")
    n = len(frame)
    if selected is None:
        flagged = frame[frame["prediction"] == "Attack"].sort_values(
            "confidence", ascending=False
        )
        default = int(flagged["flow_index"].iloc[0]) if len(flagged) else 0
        st.caption(
            "Select a row in the **Detected attacks** table, or type any flow number "
            "(for example a missed attack from the error tables)."
        )
        idx = int(
            st.number_input(
                "Flow #", min_value=0, max_value=n - 1, value=default, step=1
            )
        )
    else:
        idx = selected
        st.caption(
            f"Showing the row selected in the table (flow #{idx}). Clear the selection to type a number."
        )

    row = frame.loc[frame["flow_index"] == idx].iloc[0]
    cache = st.session_state.setdefault("explanations", {})
    ckey = (a["key"], idx)
    if ckey not in cache:
        with st.spinner("Computing explanation..."):
            try:
                cache[ckey] = client.explain(
                    flow_as_dict(a["source"], idx), threshold=threshold
                )
            except APIError as exc:
                st.error(exc.message)
                return
    res = cache[ckey]["result"]

    c = st.columns(4)
    c[0].metric("Decision", row["prediction"])
    c[1].metric("Attack type", row["attack_type"] or "-")
    c[2].metric("Attack probability", pct(float(row["attack_probability"])))
    c[3].metric("Confidence", pct(float(row["confidence"])))
    if "true_label" in row.index:
        ok = (row["prediction"] == "Attack") == bool(row["true_attack"])
        (st.success if ok else st.error)(
            f"True label in your file: **{row['true_label']}** - the decision is "
            f"{'correct' if ok else 'WRONG (' + ('missed attack' if row['true_attack'] else 'false alarm') + ')'}."
        )
    st.info(res["explanation"])
    st.plotly_chart(
        charts.contributions_fig(res["top_features"], res["explained_class"]),
        width="stretch",
    )
    st.caption(
        "Explanation computed at the API default threshold; the decision shown above follows your slider."
    )


def analysis_tab(client: APIClient, info: dict | None, threshold: float) -> None:
    if info and info["metadata"].get("is_synthetic"):
        st.warning(
            "This model was trained on **SYNTHETIC** data, not real network traffic. "
            "Use it only to check that the application runs; results mean nothing. "
            "Train on the real UNSW-NB15 files (see README)."
        )

    st.markdown("Upload a CSV with one network flow per row (UNSW-NB15 format).")
    uploaded = st.file_uploader(
        "Flow file (CSV)", type=["csv"], label_visibility="collapsed"
    )
    if uploaded is not None:
        st.caption(f"{uploaded.name} · {uploaded.size / 1024:.0f} KB")
    if st.button("Analyze", type="primary", disabled=uploaded is None):
        run_analysis(client, uploaded, threshold)

    a = st.session_state.get("analysis")
    if not a:
        st.info(
            "Choose a file and click **Analyze**. A ready-made demo file can be created with "
            "`python scripts/make_demo_file.py` (see README)."
        )
        return

    st.divider()
    st.subheader(f"Results · {a['name']}")
    for w in a["response"]["warnings"]:
        st.warning(w)
    frame = analysis.build_frame(a["response"], a["source"], threshold)
    kpi_row(frame, a["response"])
    ground_truth_section(frame)

    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(charts.decision_split(frame), width="stretch")
    c2.plotly_chart(charts.attack_distribution(frame), width="stretch")
    c3.plotly_chart(charts.confidence_histogram(frame), width="stretch")

    selected = tables_section(frame)
    explanation_section(client, a, frame, selected, threshold)

    st.subheader("Download")
    export = analysis.export_frame(frame, a["source"], threshold)
    d1, d2 = st.columns(2)
    d1.download_button(
        "Download all results (CSV)",
        export.to_csv(index=False).encode(),
        file_name=f"ids_results_{Path(a['name']).stem}.csv",
        mime="text/csv",
    )
    alerts = export[export["ids_prediction"] == "Attack"]
    d2.download_button(
        "Download detected attacks only (CSV)",
        alerts.to_csv(index=False).encode(),
        file_name=f"ids_attacks_{Path(a['name']).stem}.csv",
        mime="text/csv",
        disabled=alerts.empty,
    )


def model_tab(info: dict | None, threshold: float) -> None:
    if not info:
        st.info("Start the API with a trained model to see its evaluation.")
        return
    md, metrics = info["metadata"], info.get("metrics")
    c = st.columns(4)
    c[0].metric("Deployed model", info["model"])
    c[1].metric("Training rows", f"{md.get('train_rows', 0):,}")
    c[2].metric("Test rows", f"{md.get('test_rows', 0):,}")
    c[3].metric("Dataset", str(md.get("dataset_name", "?")))
    if md.get("is_synthetic"):
        st.warning(
            "These figures come from SYNTHETIC data and have no meaning for intrusion detection."
        )
    if not metrics:
        st.info(
            "No metrics.json found next to the model. Re-run `python -m training.train`."
        )
        return

    st.caption(metrics["protocol"])
    models = metrics["models"]
    rows = []
    for name, r in models.items():
        b, mc = r["test"]["binary"], r["test"]["multiclass"]
        rows.append(
            {
                "Model": name.replace("_", " ") + f" ({r['role']})",
                "Macro-F1": mc["macro_f1"],
                "Accuracy": b["accuracy"],
                "Precision": b["precision"],
                "Recall": b["recall"],
                "F1": b["f1"],
                "FPR": b["fpr"],
                "Missed attacks (FN)": b["fn"],
                "False alarms (FP)": b["fp"],
                "PR-AUC": b["pr_auc"],
                "ms / 1000 flows": r["latency_ms_per_1000_flows"],
            }
        )
    st.subheader("Model comparison on the official test set")
    st.caption(
        "Binary columns treat Normal vs Attack at threshold 0.5; Macro-F1 is over the 10 classes."
    )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            k: st.column_config.NumberColumn(format="%.3f")
            for k in (
                "Macro-F1",
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "FPR",
                "PR-AUC",
                "ms / 1000 flows",
            )
        },
    )

    dep = models[metrics["deployed_model"]]
    left, right = st.columns(2)
    cm = dep["test"]["multiclass"]["confusion_matrix"]
    left.plotly_chart(
        charts.confusion_matrix_fig(
            cm["matrix"], cm["labels"], "Deployed model: confusion matrix (test)"
        ),
        width="stretch",
    )
    right.plotly_chart(
        charts.threshold_sweep_fig(metrics["threshold_sweep_validation"], threshold),
        width="stretch",
    )
    st.subheader("Per-category results of the deployed model (test)")
    pc = pd.DataFrame(dep["test"]["multiclass"]["per_class"]).T.reset_index(
        names="class"
    )
    st.dataframe(
        pc,
        hide_index=True,
        width="stretch",
        column_config={
            k: st.column_config.NumberColumn(format="%.3f")
            for k in ("precision", "recall", "f1")
        },
    )

    st.subheader("Data audit")
    au = metrics["audit"]
    a1, a2, a3, a4 = st.columns(4)
    a1.metric(
        "Duplicate training rows removed", f"{au.get('train_duplicates_removed', 0):,}"
    )
    a2.metric(
        "Test rows identical to a training row",
        f"{au['test_rows_with_features_also_in_train']:,}",
        help="Such rows can make test scores look better than they are.",
    )
    a3.metric(
        "Conflicting-label feature vectors",
        f"{au['feature_vectors_with_conflicting_labels_in_train']:,}",
    )
    a4.metric("Missing values (train)", f"{au['missing_values_train']:,}")
    unseen = dep.get("test_excluding_rows_seen_in_train")
    if unseen:
        st.caption(
            f"On the {dep['test_excluding_rows_seen_in_train_n']:,} test rows not seen in training: "
            f"recall {pct(unseen['binary']['recall'])}, false-alarm rate {pct(unseen['binary']['fpr'])}."
        )
    st.subheader("Limitations")
    for line in metrics["limitations"]:
        st.markdown(f"- {line}")


def help_tab(info: dict | None) -> None:
    st.markdown(f"""
**What this app does.** It sends your network-flow CSV to a FastAPI service. A Random Forest trained on
UNSW-NB15 classifies each flow as *Normal* or *Attack*, names the most likely attack category, gives a
confidence, and explains the decision with SHAP values.

**Input format.** One flow per row with the UNSW-NB15 feature columns. Extra columns (`id`, `attack_cat`,
`label`) are ignored by the model; if `attack_cat` or `label` is present the dashboard also scores the
detector against them.

**Dataset.** [UNSW-NB15 (official page)]({DATASET_URL}) - free for academic use, cite the authors.

**Reading the results.** *Missed attacks (false negatives)* are the dangerous errors in security;
*false alarms (false positives)* waste analyst time. The threshold slider trades one for the other.
""")
    if info:
        f = info["features"]
        with st.expander("Columns the model expects"):
            st.markdown("**Numeric:** " + ", ".join(f["numeric"]))
            st.markdown("**Categorical:** " + ", ".join(f["categorical"]))


def main() -> None:
    st.title("Network Intrusion Detection")
    st.caption(
        "Upload network flows, get AI-powered attack detection with explanations. "
        "Defensive, offline analysis of dataset files only."
    )
    client, info, threshold = sidebar()
    t1, t2, t3, t4 = st.tabs(
        [
            "Analysis",
            "Model & evaluation",
            "Explore the data",
            "Help",
        ]
    )
    with t1:
        analysis_tab(client, info, threshold)
    with t2:
        model_tab(info, threshold)
        comparison.render_comparison()
    with t3:
        exploration.render_exploration()
    with t4:
        help_tab(info)


main()
