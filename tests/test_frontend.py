"""Tests for the dashboard's pure logic and its API client error handling."""
import pandas as pd
import pytest

from frontend import analysis
from frontend.api_client import APIClient, APIError


def fake_response(p_attack, best):
    return {"results": [
        {"index": i, "attack_probability": p, "most_likely_attack": b, "type_probability": 0.5}
        for i, (p, b) in enumerate(zip(p_attack, best))]}


@pytest.fixture()
def source():
    return pd.DataFrame({
        "id": [1, 2, 3, 4], "proto": ["tcp"] * 4, "dur": [1.0, 2.0, 3.0, 4.0],
        "attack_cat": ["Normal", "DoS", "Backdoors", "Normal"], "label": [0, 1, 1, 0],
    })


def test_threshold_changes_decisions_without_new_api_call(source):
    resp = fake_response([0.1, 0.9, 0.4, 0.6], ["DoS", "DoS", "Backdoor", "Exploits"])
    hi = analysis.build_frame(resp, source, 0.5)
    lo = analysis.build_frame(resp, source, 0.3)
    assert hi["prediction"].tolist() == ["Normal", "Attack", "Normal", "Attack"]
    assert lo["prediction"].tolist() == ["Normal", "Attack", "Attack", "Attack"]
    assert lo.loc[2, "attack_type"] == "Backdoor"
    assert hi.loc[0, "attack_type"] == ""
    assert hi.loc[1, "confidence"] == pytest.approx(0.9)
    assert hi.loc[0, "confidence"] == pytest.approx(0.9)  # 1 - 0.1


def test_evaluate_counts_missed_attacks_and_false_alarms(source):
    resp = fake_response([0.1, 0.9, 0.4, 0.6], ["DoS", "DoS", "Backdoor", "Exploits"])
    ev = analysis.evaluate(analysis.build_frame(resp, source, 0.5))
    # flow 2 (Backdoor) missed; flow 3 (Normal) false alarm
    assert (ev["tp"], ev["fn"], ev["fp"], ev["tn"]) == (1, 1, 1, 1)
    assert ev["recall"] == pytest.approx(0.5) and ev["fpr"] == pytest.approx(0.5)
    assert ev["binary_matrix"] == [[1, 1], [1, 1]]
    assert "Backdoor" in ev["multiclass"]["labels"]  # 'Backdoors' normalised


def test_label_only_file_gives_binary_but_no_multiclass_evaluation(source):
    src = source.drop(columns=["attack_cat"])
    resp = fake_response([0.1, 0.9, 0.4, 0.6], ["DoS"] * 4)
    ev = analysis.evaluate(analysis.build_frame(resp, src, 0.5))
    assert ev is not None and ev["multiclass"] is None


def test_no_labels_means_no_evaluation(source):
    src = source.drop(columns=["attack_cat", "label"])
    frame = analysis.build_frame(fake_response([0.1] * 4, ["DoS"] * 4), src, 0.5)
    assert analysis.evaluate(frame) is None


def test_export_keeps_original_columns_and_appends_results(source):
    frame = analysis.build_frame(fake_response([0.1, 0.9, 0.4, 0.6], ["DoS"] * 4), source, 0.5)
    out = analysis.export_frame(frame, source, 0.5)
    assert list(source.columns) == [c for c in out.columns if c in source.columns]
    assert {"ids_prediction", "ids_attack_type", "ids_confidence", "ids_attack_probability", "ids_threshold"} <= set(out.columns)
    assert len(out) == len(source)


def test_client_reports_unreachable_api_in_plain_words():
    with pytest.raises(APIError) as e:
        APIClient("http://127.0.0.1:9", timeout=2).health()
    assert "Cannot reach the API" in e.value.message and "uvicorn" in e.value.message
