"""Isolation Forest tests. They run on SYNTHETIC data: they check the plumbing, not the detector quality."""
import json

import numpy as np
import pandas as pd
import pytest

from training import isolation_forest as IF
from training.isolation_forest import main as if_main


@pytest.fixture(scope="module")
def run(workspace, tmp_path_factory):
    out = tmp_path_factory.mktemp("if_out")
    results = if_main([
        "--train", str(workspace["train"]), "--test", str(workspace["test"]),
        "--model-dir", str(out / "models"), "--reports-dir", str(out / "reports"), "--quick",
    ])
    return {"results": results, "out": out}


def test_percentile_mapping_is_monotone_and_bounded():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    table = IF.percentile_table(ref)
    probe = np.array([-10.0, -1.0, 0.0, 1.0, 10.0])
    p = IF.to_probability(probe, table)
    assert np.all((p >= 0) & (p <= 1))
    assert np.all(np.diff(p) >= 0)
    assert p[0] == 0.0 and p[-1] == 1.0
    assert IF.to_probability(np.array([0.0]), table)[0] == pytest.approx(0.5, abs=0.03)  # median of reference


def test_choose_threshold_target_fpr_and_max_f1():
    y = np.array(["Normal"] * 50 + ["DoS"] * 50)
    p = np.concatenate([np.linspace(0.0, 0.6, 50), np.linspace(0.4, 1.0, 50)])
    t, how = IF.choose_threshold(y, p, target_fpr=0.05)
    assert t == pytest.approx(0.95) and "0.050" in how
    t2, how2 = IF.choose_threshold(y, p, target_fpr=None)
    assert 0.0 < t2 < 1.0 and "F1" in how2


def test_outputs_are_written_and_app_files_untouched(run):
    out = run["out"]
    assert (out / "models" / "isolation_forest.joblib").exists()
    for name in ("isolation_forest_metrics.json", "isolation_forest_per_class.csv",
                 "isolation_forest_threshold_sweep.csv", "isolation_forest_comparison_row.csv"):
        assert (out / "reports" / name).exists(), name
    # the supervised app's files must not be created or changed by this script
    assert not (out / "models" / "ids_model.joblib").exists()
    assert not (out / "models" / "metrics.json").exists()


def test_results_are_consistent(run):
    r = run["results"]
    t = r["test"]
    assert 0.0 < r["threshold"] < 1.0
    assert t["tp"] + t["fn"] + t["fp"] + t["tn"] == t["n"]
    assert 0.0 <= t["pr_auc"] <= 1.0 and 0.0 <= t["roc_auc"] <= 1.0
    assert t["roc_auc"] > 0.5  # synthetic attacks are shifted: the detector must beat chance
    classes = r["per_class_detection_test"]
    assert "Normal" in classes and len(classes) > 2
    assert sum(c["support"] for c in classes.values()) == t["n"]
    row = pd.read_csv(run["out"] / "reports" / "isolation_forest_comparison_row.csv")
    assert row.loc[0, "model"] == "isolation_forest"


def test_comparison_row_has_same_columns_as_supervised_report(run, workspace):
    row = pd.read_csv(run["out"] / "reports" / "isolation_forest_comparison_row.csv")
    ref = pd.read_csv(workspace["reports_dir"] / "model_comparison.csv")
    assert list(row.columns) == list(ref.columns)


def test_saved_model_reloads_and_scores_raw_flows(run, test_df):
    import joblib

    artifact = joblib.load(run["out"] / "models" / "isolation_forest.joblib")
    out = IF.score_flows(artifact, test_df.head(200))
    assert list(out.columns) == ["anomaly_score", "attack_probability", "prediction"]
    assert len(out) == 200
    assert out["attack_probability"].between(0, 1).all()
    assert set(out["prediction"]) <= {"Attack", "Normal"}
    # a stricter threshold can only flag fewer flows
    strict = IF.score_flows(artifact, test_df.head(200), threshold=0.99)
    assert (strict["prediction"] == "Attack").sum() <= (out["prediction"] == "Attack").sum()


def test_metrics_json_is_valid(run):
    data = json.loads((run["out"] / "reports" / "isolation_forest_metrics.json").read_text())
    assert data["model"] == "isolation_forest" and data["is_synthetic"] is True
    assert "macro_f1" not in data["test"]


def test_default_rule_is_a_false_alarm_budget(run):
    r = run["results"]
    assert r["threshold"] == pytest.approx(0.95)
    assert "target false-alarm rate" in r["threshold_rule"]
    # on validation the share of normal flows that alert is close to the budget
    assert r["validation"]["fpr"] == pytest.approx(0.05, abs=0.03)
