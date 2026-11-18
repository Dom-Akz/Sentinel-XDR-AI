"""PyTorch MLP tests. They run on SYNTHETIC data: they check the plumbing, not the model quality."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from backend.preprocessing import build_schema, validate_and_prepare
from training import data as D
from training import mlp as ML
from training.mlp import main as mlp_main


@pytest.fixture(scope="module")
def run(workspace, tmp_path_factory):
    out = tmp_path_factory.mktemp("mlp_out")
    results = mlp_main([
        "--train", str(workspace["train"]), "--test", str(workspace["test"]),
        "--model-dir", str(out / "models"), "--reports-dir", str(out / "reports"), "--quick",
    ])
    return {"results": results, "out": out}


def test_outputs_are_written_and_app_files_untouched(run):
    out = run["out"]
    assert (out / "models" / "mlp.joblib").exists()
    for name in ("mlp_metrics.json", "mlp_per_class.csv", "mlp_confusion_matrix.csv",
                 "mlp_training_curve.csv", "mlp_threshold_sweep.csv", "mlp_comparison_row.csv"):
        assert (out / "reports" / name).exists(), name
    assert not (out / "models" / "ids_model.joblib").exists()
    assert not (out / "models" / "metrics.json").exists()


def test_comparison_row_has_same_columns_as_supervised_report(run, workspace):
    row = pd.read_csv(run["out"] / "reports" / "mlp_comparison_row.csv")
    ref = pd.read_csv(workspace["reports_dir"] / "model_comparison.csv")
    assert list(row.columns) == list(ref.columns)
    assert row.loc[0, "model"] == "mlp_pytorch"


def test_results_are_consistent_and_learned_something(run):
    r = run["results"]
    b = r["test"]["binary"]
    assert b["tp"] + b["fn"] + b["fp"] + b["tn"] == b["n"]
    assert r["test"]["multiclass"]["macro_f1"] > 0.1          # better than predicting one class
    assert r["best_epoch"] >= 1 and r["n_parameters"] > 0
    curve = pd.read_csv(run["out"] / "reports" / "mlp_training_curve.csv")
    assert {"epoch", "train_loss", "val_loss", "val_macro_f1"} <= set(curve.columns)
    assert curve["train_loss"].iloc[-1] < curve["train_loss"].iloc[0]   # training reduces the loss


def test_saved_model_reloads_and_matches(run, workspace, test_df):
    artifact = joblib.load(run["out"] / "models" / "mlp.joblib")
    out = ML.predict_flows(artifact, test_df.head(200))
    assert list(out.columns) == ["prediction", "attack_type", "confidence", "attack_probability"]
    assert len(out) == 200
    assert out["attack_probability"].between(0, 1).all()
    assert out["confidence"].between(0, 1).all()
    assert set(out["prediction"]) <= {"Attack", "Normal"}
    # a Normal verdict never names an attack; an Attack verdict never says Normal
    assert (out.loc[out["prediction"] == "Normal", "attack_type"] == "Normal").all()
    assert (out.loc[out["prediction"] == "Attack", "attack_type"] != "Normal").all()
    # stricter threshold can only flag fewer flows
    strict = ML.predict_flows(artifact, test_df.head(200), threshold=0.99)
    assert (strict["prediction"] == "Attack").sum() <= (out["prediction"] == "Attack").sum()


def test_probabilities_sum_to_one_and_same_seed_is_reproducible(workspace):
    train = D.load_table(workspace["train"]).head(1500)
    schema = build_schema(train)
    X, _ = validate_and_prepare(train, schema)
    y = train["attack_cat"].to_numpy().astype(str)

    def fit():
        return ML.TorchMLP(schema, [16], 0.1, 1e-3, 1e-4, 256, 2, 2, "none", seed=7).fit(
            X, y, fixed_epochs=2)

    a, b = fit(), fit()
    pa, pb = a.predict_proba(X.head(50)), b.predict_proba(X.head(50))
    assert np.allclose(pa.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(pa, pb, atol=1e-5)
    assert list(a.classes_) == sorted(set(y))


def test_metrics_json_is_valid(run):
    data = json.loads((run["out"] / "reports" / "mlp_metrics.json").read_text())
    assert data["model"] == "mlp_pytorch" and data["is_synthetic"] is True
    assert "torch" in data["metadata"]["versions"]
