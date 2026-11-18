import numpy as np
import pytest

from conftest import to_csv_bytes

LABEL_COLS = ["id", "attack_cat", "label"]


def records(df, n=10):
    return df.head(n).drop(columns=LABEL_COLS).to_dict(orient="records")


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["synthetic_data"] is True  # tests train on synthetic data and must say so


def test_model_info(client):
    body = client.get("/model/info").json()
    assert "Normal" in body["classes"] and len(body["classes"]) == 10
    assert body["metrics"]["deployed_model"] == "random_forest"
    assert body["features"]["categorical"] == ["proto", "service", "state"]


def test_predict_json_shape_and_consistency(client, test_df):
    r = client.post("/predict", json={"flows": records(test_df, 30), "explain_limit": 5})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["n_flows"] == 30 == len(body["results"])
    assert body["n_attacks"] + body["n_normal"] == 30
    assert sum(body["attack_distribution"].values()) == 30
    for res in body["results"]:
        assert res["prediction"] in ("Normal", "Attack")
        assert 0.0 <= res["confidence"] <= 1.0
        assert 0.0 <= res["attack_probability"] <= 1.0
        if res["prediction"] == "Attack":
            assert res["attack_type"] == res["most_likely_attack"]
            assert res["attack_probability"] >= body["threshold"]
            assert res["confidence"] == pytest.approx(res["attack_probability"])
        else:
            assert res["attack_type"] is None
            assert res["confidence"] == pytest.approx(1 - res["attack_probability"])


def test_explanations_are_attached_to_flagged_flows_only_and_respect_limit(client, test_df):
    body = client.post("/predict", json={"flows": records(test_df, 200), "explain_limit": 4}).json()
    explained = [r for r in body["results"] if r["explanation"]]
    assert 0 < len(explained) <= 4
    for r in explained:
        assert r["prediction"] == "Attack"
        assert r["top_features"] and len(r["top_features"]) <= 6
        assert r["explained_class"] == r["attack_type"]
        assert "SHAP" in r["explanation"]
    assert body["n_attacks"] > 4  # so the limit really was the binding constraint


def test_threshold_controls_alerts_monotonically(client, test_df):
    flows = records(test_df, 300)
    counts = []
    for t in (0.1, 0.5, 0.9):
        b = client.post("/predict", json={"flows": flows, "threshold": t, "explain_limit": 0}).json()
        counts.append(b["n_attacks"])
    assert counts[0] >= counts[1] >= counts[2]
    assert counts[0] > counts[2]


def test_predict_csv_matches_json(client, test_df):
    sub = test_df.head(40)
    csv_resp = client.post("/predict/csv", files={"file": ("f.csv", to_csv_bytes(sub), "text/csv")},
                           params={"explain_limit": 0})
    json_resp = client.post("/predict", json={"flows": records(test_df, 40), "explain_limit": 0})
    assert csv_resp.status_code == 200, csv_resp.text
    a = [r["attack_probability"] for r in csv_resp.json()["results"]]
    b = [r["attack_probability"] for r in json_resp.json()["results"]]
    assert np.allclose(a, b)


def test_explain_endpoint(client, test_df):
    flow = records(test_df, 1)[0]
    r = client.post("/explain", json={"flow": flow, "top_k": 5})
    assert r.status_code == 200, r.text
    res = r.json()["result"]
    assert len(res["top_features"]) == 5
    assert res["explanation"]
    # contributions sorted by magnitude
    mags = [abs(f["contribution"]) for f in res["top_features"]]
    assert mags == sorted(mags, reverse=True)
    # explaining a chosen class works too
    r2 = client.post("/explain", json={"flow": flow, "target_class": "DoS"})
    assert r2.status_code == 200 and r2.json()["result"]["explained_class"] == "DoS"


def test_explain_unknown_class_is_a_422(client, test_df):
    r = client.post("/explain", json={"flow": records(test_df, 1)[0], "target_class": "Nope"})
    assert r.status_code == 422
    assert "valid_classes" in r.json()["detail"]


# ------------------------------------------------------------------ bad input
def test_missing_columns_give_422_with_names(client, test_df):
    flows = [{k: v for k, v in f.items() if k not in ("dur", "proto")} for f in records(test_df, 3)]
    r = client.post("/predict", json={"flows": flows})
    assert r.status_code == 422
    d = r.json()["detail"]
    assert set(d["missing_columns"]) == {"dur", "proto"}


def test_non_numeric_value_gives_422(client, test_df):
    flows = records(test_df, 3)
    flows[1]["sbytes"] = "lots"
    r = client.post("/predict", json={"flows": flows})
    assert r.status_code == 422
    assert "sbytes" in r.json()["detail"]["invalid_numeric_columns"]


def test_partially_missing_values_work_and_warn(client, test_df):
    flows = records(test_df, 3)
    flows[0]["sbytes"] = None
    r = client.post("/predict", json={"flows": flows, "explain_limit": 0})
    assert r.status_code == 200
    assert any("replaced by the training median" in w for w in r.json()["warnings"])


@pytest.mark.parametrize("payload", [
    {"flows": []},
    {},
    {"flows": "not a list"},
    {"flows": [{"a": 1}], "threshold": 1.5},
    {"flows": [{"a": 1}], "explain_limit": -1},
])
def test_malformed_requests_are_rejected_with_422(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_empty_csv_is_400(client):
    r = client.post("/predict/csv", files={"file": ("e.csv", b"", "text/csv")})
    assert r.status_code == 400


def test_header_only_csv_is_422(client, test_df):
    header = ",".join(test_df.columns).encode() + b"\n"
    r = client.post("/predict/csv", files={"file": ("h.csv", header, "text/csv")})
    assert r.status_code == 422


def test_garbage_file_is_a_clean_client_error(client):
    r = client.post("/predict/csv", files={"file": ("x.csv", b"\x89PNG\r\n\x1a\n\x00\x00garbage", "text/csv")})
    assert r.status_code in (400, 422)
    assert "detail" in r.json()


def test_csv_with_wrong_columns_is_422(client):
    r = client.post("/predict/csv", files={"file": ("w.csv", b"a,b,c\n1,2,3\n", "text/csv")})
    assert r.status_code == 422
    assert "missing_columns" in r.json()["detail"]


def test_csv_with_no_file_is_422(client):
    assert client.post("/predict/csv").status_code == 422


def test_without_model_health_is_degraded_and_predict_is_503(empty_model_client, test_df):
    h = empty_model_client.get("/health").json()
    assert h["status"] == "degraded" and h["model_loaded"] is False
    assert "training.train" in h["detail"]
    r = empty_model_client.post("/predict", json={"flows": records(test_df, 2)})
    assert r.status_code == 503
    assert "training.train" in r.json()["detail"]["message"]
