import json

import numpy as np
import pandas as pd
import pytest

from backend.preprocessing import build_schema
from training import data as D
from training import metrics as M


def test_binary_metrics_hand_computed():
    y = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]               # 4 attacks, 6 normal
    p = [.9, .8, .4, .2, .1, .6, .3, .2, .1, .05]   # 2 attacks caught, 2 missed, 1 false alarm
    m = M.binary_metrics(y, p, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 2, 1, 5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["fpr"] == pytest.approx(1 / 6)
    assert m["fnr"] == pytest.approx(0.5)
    assert m["accuracy"] == pytest.approx(0.7)
    assert m["confusion_matrix"] == [[5, 1], [2, 2]]


def test_threshold_trades_misses_for_false_alarms():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    rows = M.threshold_sweep(y, p)
    fn = [r["fn"] for r in rows]
    fp = [r["fp"] for r in rows]
    assert fn == sorted(fn)                 # raising the threshold never reduces missed attacks
    assert fp == sorted(fp, reverse=True)   # ...and never increases false alarms


def test_multiclass_metrics_and_evaluate():
    classes = ["Normal", "DoS", "Worms"]
    y = np.array(["Normal", "Normal", "DoS", "DoS", "Worms"])
    proba = np.array([[.8, .1, .1], [.3, .6, .1], [.1, .8, .1], [.2, .7, .1], [.7, .2, .1]])
    r = M.evaluate(classes, y, proba)
    mc = r["multiclass"]
    assert mc["per_class"]["DoS"]["recall"] == 1.0
    assert mc["per_class"]["Worms"]["recall"] == 0.0
    assert mc["per_class"]["Normal"]["support"] == 2
    assert r["binary"]["fn"] == 1   # the Worms flow scored P(attack)=0.3 -> missed
    assert r["binary"]["fp"] == 1   # the second Normal flow scored P(attack)=0.7 -> false alarm


def test_audit_finds_planted_duplicates_and_overlap(workspace):
    train, test = D.load_table(workspace["train"]), D.load_table(workspace["test"])
    schema = build_schema(train)
    report, in_train = D.audit(train, test, schema)
    assert report["duplicate_rows_train_features"] >= 25
    assert report["test_rows_with_features_also_in_train"] >= 30
    assert in_train.sum() == report["test_rows_with_features_also_in_train"]
    clean, removed = D.drop_duplicates(train, schema)
    assert removed >= 25 and len(clean) == len(train) - removed


def test_load_table_missing_file_message_points_to_official_source(tmp_path):
    with pytest.raises(FileNotFoundError) as e:
        D.load_table(tmp_path / "nope.csv")
    assert "research.unsw.edu.au" in str(e.value)


def test_training_outputs(workspace):
    m = json.loads((workspace["model_dir"] / "metrics.json").read_text())
    assert m["is_synthetic"] is True
    assert set(m["models"]) == {"logistic_regression", "random_forest", "hist_gradient_boosting"}
    assert m["models"]["logistic_regression"]["role"] == "baseline"
    for r in m["models"].values():
        b = r["test"]["binary"]
        assert b["tp"] + b["tn"] + b["fp"] + b["fn"] == b["n"]
        assert 0.0 <= b["recall"] <= 1.0
    assert (workspace["reports_dir"] / "model_comparison.csv").exists()
    cmp = pd.read_csv(workspace["reports_dir"] / "model_comparison.csv")
    assert {"binary_recall", "false_negatives", "false_positives", "macro_f1"} <= set(cmp.columns)


def test_test_file_is_never_used_for_fitting(workspace):
    """Metadata records training rows; they must come from the training file only."""
    m = json.loads((workspace["model_dir"] / "metrics.json").read_text())
    train_rows_after_dedup = m["audit"]["train_rows_after_dedup"]
    import joblib
    art = joblib.load(workspace["model_dir"] / "ids_model.joblib")
    assert art["metadata"]["train_rows"] == train_rows_after_dedup
    assert art["metadata"]["test_rows"] == m["audit"]["test_rows"]
    assert art["classifier"].n_features_in_ == len(art["feature_names"])
