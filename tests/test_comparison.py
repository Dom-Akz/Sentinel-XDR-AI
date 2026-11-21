"""Comparison + calibration sections of the dashboard. SYNTHETIC data: checks the plumbing, not real results."""
import shutil

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from frontend import comparison as C

COLUMNS = ["model", "role", "macro_f1", "weighted_f1", "accuracy", "binary_precision", "binary_recall",
           "binary_f1", "binary_fpr", "binary_fnr", "false_negatives", "false_positives", "pr_auc",
           "recall_on_unseen_rows", "fpr_on_unseen_rows", "latency_ms_per_1000", "fit_seconds"]


def row(model, role, macro=0.5, recall=0.9, fpr=0.2, pr=0.95):
    return {"model": model, "role": role, "macro_f1": macro, "weighted_f1": macro, "accuracy": 0.8,
            "binary_precision": 0.8, "binary_recall": recall, "binary_f1": 0.85, "binary_fpr": fpr,
            "binary_fnr": 1 - recall, "false_negatives": 100, "false_positives": 200, "pr_auc": pr,
            "recall_on_unseen_rows": recall, "fpr_on_unseen_rows": fpr, "latency_ms_per_1000": 12.0,
            "fit_seconds": 3.0}


def write_reports(path, *, supervised=True, iforest=True, mlp=True):
    path.mkdir(parents=True, exist_ok=True)
    if supervised:
        pd.DataFrame([row("logistic_regression", "baseline"), row("random_forest", "deployed"),
                      row("hist_gradient_boosting", "alternative")], columns=COLUMNS
                     ).to_csv(path / "model_comparison.csv", index=False)
    if iforest:
        r = row("isolation_forest", "anomaly detector", macro=None, recall=0.6, fpr=0.12, pr=0.78)
        pd.DataFrame([r], columns=COLUMNS).to_csv(path / "isolation_forest_comparison_row.csv", index=False)
    if mlp:
        pd.DataFrame([row("mlp_pytorch", "deep learning")], columns=COLUMNS
                     ).to_csv(path / "mlp_comparison_row.csv", index=False)
    return path


# ----------------------------------------------------------------------------- loading
def test_all_files_are_merged_in_a_fixed_order(tmp_path):
    df, missing = C.load_comparison(write_reports(tmp_path))
    assert missing == []
    assert list(df["model"]) == C.ORDER


def test_missing_files_are_reported_by_name(tmp_path):
    df, missing = C.load_comparison(write_reports(tmp_path, iforest=False, mlp=False))
    assert list(df["model"]) == ["logistic_regression", "random_forest", "hist_gradient_boosting"]
    assert missing == ["isolation_forest_comparison_row.csv", "mlp_comparison_row.csv"]


def test_nothing_found_returns_none(tmp_path):
    df, missing = C.load_comparison(tmp_path)
    assert df is None and len(missing) == 3


def test_empty_or_corrupt_file_is_treated_as_missing(tmp_path):
    write_reports(tmp_path, mlp=False)
    (tmp_path / "mlp_comparison_row.csv").write_text("")
    (tmp_path / "isolation_forest_comparison_row.csv").write_text("model,role\n")   # header only
    df, missing = C.load_comparison(tmp_path)
    assert "mlp_comparison_row.csv" in missing and "isolation_forest_comparison_row.csv" in missing
    assert len(df) == 3


def test_a_model_present_twice_keeps_the_latest(tmp_path):
    write_reports(tmp_path)
    pd.DataFrame([row("mlp_pytorch", "deep learning", recall=0.5)], columns=COLUMNS
                 ).to_csv(tmp_path / "mlp_comparison_row.csv", index=False)
    pd.DataFrame([row("mlp_pytorch", "deep learning", recall=0.7)], columns=COLUMNS
                 ).to_csv(tmp_path / "model_comparison.csv", mode="a", header=False, index=False)
    df, _ = C.load_comparison(tmp_path)
    assert (df["model"] == "mlp_pytorch").sum() == 1
    assert df.loc[df["model"] == "mlp_pytorch", "binary_recall"].iloc[0] == pytest.approx(0.5)


def test_synthetic_flag_is_read_from_result_files(tmp_path):
    assert C.any_synthetic(tmp_path) is False
    (tmp_path / "mlp_metrics.json").write_text('{"is_synthetic": false}')
    assert C.any_synthetic(tmp_path) is False
    (tmp_path / "calibration_metrics.json").write_text('{"is_synthetic": true}')
    assert C.any_synthetic(tmp_path) is True
    (tmp_path / "calibration_metrics.json").write_text("{broken")
    assert C.any_synthetic(tmp_path) is False


# ----------------------------------------------------------------------------- tables, text, figures
def test_display_table_labels_and_blank_macro_f1_for_the_anomaly_detector(tmp_path):
    df, _ = C.load_comparison(write_reports(tmp_path))
    t = C.display_table(df)
    assert t.loc[3, "Model"] == "Isolation Forest (anomaly detector)"
    assert t.loc[3, "Macro-F1"] == "-" and t.loc[1, "Macro-F1"] == "0.500"
    assert {"Missed attacks (FN)", "False alarms (FP)", "PR-AUC", "Fit time (s)"} <= set(t.columns)


def test_accuracy_column_is_ten_class_and_blank_for_the_anomaly_detector(tmp_path):
    df, _ = C.load_comparison(write_reports(tmp_path))
    df.loc[df["model"] == "isolation_forest", "accuracy"] = 0.72      # an older CSV stored the BINARY accuracy here
    t = C.display_table(df)
    assert "Accuracy" not in t.columns and "Accuracy (10 classes)" in t.columns
    assert t.loc[3, "Accuracy (10 classes)"] == "-"                   # never shown next to 10-class numbers
    assert t.loc[1, "Accuracy (10 classes)"] == "0.800"


def test_calibration_verdicts_say_better_worse_and_none():
    s = pd.DataFrame([
        {"model": "random_forest", "method": "isotonic", "brier_before": 0.10, "brier_after": 0.08,
         "ece_before": 0.05, "ece_after": 0.02},
        {"model": "mlp_pytorch", "method": "sigmoid", "brier_before": 0.10, "brier_after": 0.12,
         "ece_before": 0.05, "ece_after": 0.09},
        {"model": "hist_gradient_boosting", "method": "none", "brier_before": 0.1, "brier_after": 0.1,
         "ece_before": 0.0, "ece_after": 0.0},
    ])
    kinds = dict(zip(s["model"], C.calibration_verdicts(s)))
    assert kinds["random_forest"][0] == "good" and "better" in kinds["random_forest"][1]
    assert kinds["mlp_pytorch"][0] == "bad" and "WORSE" in kinds["mlp_pytorch"][1]
    assert kinds["hist_gradient_boosting"][0] == "neutral" and "no correction" in kinds["hist_gradient_boosting"][1]


def test_calibration_table_has_readable_columns():
    s = pd.DataFrame([{
        "model": "random_forest", "method": "isotonic", "brier_before": 0.1, "brier_after": 0.09,
        "ece_before": 0.05, "ece_after": 0.01, "log_loss_before": 0.3, "log_loss_after": 0.28,
        "missed_attacks_at_0.5_before": 10, "missed_attacks_at_0.5_after": 12,
        "false_alarms_at_0.5_before": 20, "false_alarms_at_0.5_after": 15}])
    t = C.calibration_table(s)
    assert t.loc[0, "Model"] == "Random Forest" and t.loc[0, "Correction"] == "isotonic"
    assert {"Brier before", "Brier after", "ECE before", "ECE after", "Missed attacks at 0.5, after",
            "False alarms at 0.5, before"} <= set(t.columns)
    assert not any("log_loss" in c for c in t.columns)


def test_figures_build(tmp_path):
    df, _ = C.load_comparison(write_reports(tmp_path))
    ops = C.operating_points_figure(df)
    assert len(ops.data) == 5 and ops.layout.showlegend is False
    assert [d.textposition for d in ops.data[:3]] == ["top center", "bottom center", "top center"]
    assert [d.text[0] for d in ops.data] == ["LogReg", "RF", "HGB", "IsoForest", "MLP"]
    cost = C.cost_figure(df)
    assert len(cost.data) == 2 and cost.layout.yaxis.type == "log"

    rel = pd.DataFrame({
        "model": "random_forest", "split": "test", "stage": ["before"] * 3 + ["after"] * 3,
        "mean_predicted": [0.1, 0.5, 0.9] * 2, "observed_attack_share": [0.2, 0.6, 0.8, 0.1, 0.5, 0.9],
        "n": [10, 0, 30, 10, 20, 30]})
    fig = C.reliability_figure(rel, "random_forest", "test")
    assert len(fig.data) == 3                               # diagonal + before + after
    assert len(fig.data[1].x) == 2                          # the empty bin (n = 0) is dropped
    assert len(C.reliability_figure(rel, "random_forest", "validation").data[1].x) == 0   # no rows: no crash

    pc = pd.DataFrame({"class": ["Normal", "DoS"], "support": [10, 5], "flagged_as_attack": [1, 4],
                       "rate": [0.1, 0.8], "meaning": ["", ""]})
    assert C.detection_rate_figure(pc).data
    curve = pd.DataFrame({"epoch": [1, 2], "train_loss": [1.0, 0.5], "val_loss": [1.1, 0.7]})
    assert len(C.training_curve_figure(curve).data) == 2
    assert len(C.training_curve_figure(curve[["epoch", "train_loss"]]).data) == 1


def test_operating_points_handles_a_single_model():
    one = pd.DataFrame([row("random_forest", "deployed", fpr=0.0)], columns=COLUMNS)
    assert len(C.operating_points_figure(one).data) == 1


# ----------------------------------------------------------------------------- the dashboard sections
def _page(reports_dir):
    from frontend import comparison
    comparison.render_comparison(reports_dir)


def test_section_with_only_the_supervised_models_says_what_is_missing(tmp_path):
    write_reports(tmp_path, iforest=False, mlp=False)
    at = AppTest.from_function(_page, kwargs={"reports_dir": str(tmp_path)}, default_timeout=60).run()
    assert not at.exception
    infos = " ".join(i.value for i in at.info)
    assert "python -m training.isolation_forest" in infos and "python -m training.mlp" in infos
    assert "python -m training.calibration" in infos
    assert len(at.dataframe) >= 1


def test_section_with_nothing_explains_the_first_step(tmp_path):
    at = AppTest.from_function(_page, kwargs={"reports_dir": str(tmp_path)}, default_timeout=60).run()
    assert not at.exception
    assert any("python -m training.train" in i.value for i in at.info)


@pytest.fixture(scope="module")
def full_reports(workspace, tmp_path_factory):
    """Real outputs of every script, from SYNTHETIC data, in one folder."""
    from training.calibration import main as cal_main
    from training.isolation_forest import main as if_main

    out = tmp_path_factory.mktemp("cmp_reports")
    shutil.copy(workspace["reports_dir"] / "model_comparison.csv", out / "model_comparison.csv")
    common = ["--train", str(workspace["train"]), "--test", str(workspace["test"]),
              "--model-dir", str(out / "models"), "--reports-dir", str(out)]
    if_main(common + ["--quick"])
    cal_main(common + ["--models", "random_forest", "--quick"])
    try:
        import torch  # noqa: F401
        from training.mlp import main as mlp_main
        mlp_main(common + ["--quick"])
    except ModuleNotFoundError:
        pass
    return out


def test_full_page_with_real_script_outputs(full_reports):
    df, missing = C.load_comparison(full_reports)
    assert "model_comparison.csv" not in missing and "isolation_forest_comparison_row.csv" not in missing
    at = AppTest.from_function(_page, kwargs={"reports_dir": str(full_reports)}, default_timeout=90).run()
    assert not at.exception
    assert any("SYNTHETIC" in w.value for w in at.warning)
    # calibration widgets work: switch the data split and the model
    at.radio(key="cmp_cal_split").set_value("validation").run()
    assert not at.exception
    at.selectbox(key="cmp_cal_model").select_index(0).run()
    assert not at.exception
    assert not any("python -m training.calibration" in i.value for i in at.info)
