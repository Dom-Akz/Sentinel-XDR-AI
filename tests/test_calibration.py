"""Calibration tests. End-to-end runs use SYNTHETIC data: they check the plumbing, not real-world quality."""
import json

import numpy as np
import pandas as pd
import pytest

from training import calibration as C
from training.calibration import main as cal_main


def test_ece_and_brier_hand_computed():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.1, 0.9, 0.9])
    assert C.brier(y, p) == pytest.approx(0.01)
    assert C.expected_calibration_error(y, p) == pytest.approx(0.1)   # |0-0.1|*0.5 + |1-0.9|*0.5
    t = C.reliability_table(y, p)
    assert t["n"].sum() == 4 and t.loc[1, "n"] == 2 and t.loc[9, "n"] == 2
    assert C.expected_calibration_error(np.array([0, 1]), np.array([0.0, 1.0])) == pytest.approx(0.0)


def test_calibrator_fixes_a_miscalibrated_score_on_held_out_data():
    rng = np.random.default_rng(0)
    q = rng.random(8000)
    y = (rng.random(8000) < q).astype(int)       # true attack chance = q
    p = q ** 3                                    # an over-cautious score: far too low
    cal, cv = C.fit_binary_calibrator(y[:4000], p[:4000], seed=1)
    assert cal["method"] in ("sigmoid", "isotonic")
    after = C.apply_calibration(cal, p[4000:])
    assert C.brier(y[4000:], after) < C.brier(y[4000:], p[4000:])
    assert C.expected_calibration_error(y[4000:], after) < C.expected_calibration_error(y[4000:], p[4000:])
    assert after.min() >= 0 and after.max() <= 1
    grid = C.apply_calibration(cal, np.linspace(0, 1, 101))
    assert np.all(np.diff(grid) >= -1e-9)         # a calibrator never reverses the ranking


def test_already_calibrated_score_is_not_made_worse():
    rng = np.random.default_rng(1)
    q = rng.random(8000)
    y = (rng.random(8000) < q).astype(int)
    cal, _ = C.fit_binary_calibrator(y[:4000], q[:4000], seed=1)
    after = C.apply_calibration(cal, q[4000:])
    assert C.brier(y[4000:], after) <= C.brier(y[4000:], q[4000:]) + 0.003


def test_needs_both_classes():
    with pytest.raises(ValueError, match="both Normal and Attack"):
        C.fit_binary_calibrator(np.zeros(50, dtype=int), np.linspace(0, 1, 50))


@pytest.fixture(scope="module")
def run(workspace, tmp_path_factory):
    out = tmp_path_factory.mktemp("cal_out")
    results = cal_main([
        "--train", str(workspace["train"]), "--test", str(workspace["test"]),
        "--model-dir", str(out / "models"), "--reports-dir", str(out / "reports"),
        "--models", "random_forest", "--quick",
    ])
    return {"results": results, "out": out}


def test_outputs_are_written_and_app_files_untouched(run):
    out = run["out"]
    assert (out / "models" / "calibration_random_forest.json").exists()
    for name in ("calibration_metrics.json", "calibration_summary.csv", "calibration_reliability.csv"):
        assert (out / "reports" / name).exists(), name
    assert not (out / "models" / "ids_model.joblib").exists()
    assert not (out / "models" / "metrics.json").exists()


def test_saved_calibrator_reloads_from_plain_json_and_matches(run):
    cal = json.loads((run["out"] / "models" / "calibration_random_forest.json").read_text())
    assert cal["method"] in C.METHODS and cal["target"].startswith("P(attack)")
    p = np.linspace(0, 1, 21)
    out = C.apply_calibration(cal, p)
    assert out.shape == p.shape and np.all((out >= 0) & (out <= 1))


def test_results_report_before_and_after_on_test(run):
    r = run["results"]["models"]["random_forest"]
    for stage in ("before", "after"):
        s = r["test"][stage]
        assert 0 <= s["brier"] <= 1 and 0 <= s["ece"] <= 1 and s["log_loss"] >= 0
    b0, b1 = r["test"]["binary_at_0.5_before"], r["test"]["binary_at_0.5_after"]
    assert b0["tp"] + b0["fn"] == b1["tp"] + b1["fn"]          # same flows, different decisions
    rel = pd.read_csv(run["out"] / "reports" / "calibration_reliability.csv")
    assert set(rel["split"]) == {"validation", "test"} and set(rel["stage"]) == {"before", "after"}
    summ = pd.read_csv(run["out"] / "reports" / "calibration_summary.csv")
    assert summ.loc[0, "model"] == "random_forest"


def test_unknown_model_gives_a_clear_error(workspace, tmp_path):
    with pytest.raises(SystemExit, match="Unknown model"):
        cal_main(["--train", str(workspace["train"]), "--test", str(workspace["test"]),
                  "--model-dir", str(tmp_path / "m"), "--reports-dir", str(tmp_path / "r"),
                  "--models", "not_a_model", "--quick"])


def test_mlp_path_runs_when_torch_is_installed(workspace, tmp_path):
    pytest.importorskip("torch")
    res = cal_main(["--train", str(workspace["train"]), "--test", str(workspace["test"]),
                    "--model-dir", str(tmp_path / "m"), "--reports-dir", str(tmp_path / "r"),
                    "--models", "mlp_pytorch", "--quick"])
    assert "mlp_pytorch" in res["models"]
    assert (tmp_path / "m" / "calibration_mlp_pytorch.json").exists()
