"""Exploration statistics + the dashboard tab. SYNTHETIC data: checks the plumbing, not real-data findings."""
import json

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from frontend import exploration as E
from training import data as D
from training import explore as X
from training.explore import main as explore_main


@pytest.fixture(scope="module")
def run(workspace, tmp_path_factory):
    out = tmp_path_factory.mktemp("explore_out")
    result = explore_main(["--train", str(workspace["train"]), "--reports-dir", str(out)])
    return {"result": result, "out": out}


def test_written_json_matches_the_training_file(run, workspace):
    train = D.load_table(workspace["train"])
    r = json.loads((run["out"] / "exploration.json").read_text())
    o = r["overview"]
    assert o["rows"] == len(train)
    assert o["normal_rows"] + o["attack_rows"] == len(train)
    assert o["attack_share"] == pytest.approx((train["attack_cat"] != "Normal").mean())
    assert sum(r["class_counts"]["raw"].values()) == len(train)
    assert sum(r["class_counts"]["after_dedup"].values()) == o["rows_after_dedup"]
    assert o["rows_after_dedup"] == len(train) - o["duplicate_rows_features_and_class"]
    assert o["duplicate_rows_features_and_class"] >= 25            # planted by the synthetic generator
    assert set(r["histograms"]) == {s["feature"] for s in r["numeric_summary"]}


def test_histogram_counts_add_up_to_every_row(run, workspace):
    train = D.load_table(workspace["train"])
    r = run["result"]
    for feature, h in r["histograms"].items():
        assert sum(h["normal"]) + sum(h["attack"]) == len(train), feature
        assert len(h["edges"]) == len(h["normal"]) + 1 or h["constant"]
        assert all(b >= a for a, b in zip(h["edges"], h["edges"][1:]))


def test_test_file_is_never_read(workspace, tmp_path):
    # run with a train path only: the function takes no test path at all, and the scope says so
    r = X.explore(D.load_table(workspace["train"]))
    assert "TRAINING file only" in r["scope"]


def test_feature_ranking_is_sorted_and_bounded(run):
    rank = run["result"]["feature_ranking"]
    sep = [x["separation"] for x in rank]
    assert sep == sorted(sep, reverse=True)
    assert all(0.5 <= s <= 1.0 for s in sep)
    assert {x["higher_means"] for x in rank} <= {"attack", "normal"}


def test_a_planted_signal_is_found():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.random(n) < 0.5
    df = pd.DataFrame({
        "id": range(n), "signal": np.where(y, rng.normal(5, 1, n), rng.normal(0, 1, n)),
        "noise": rng.normal(size=n), "proto": rng.choice(["tcp", "udp"], n),
        "attack_cat": np.where(y, "DoS", "Normal"), "label": y.astype(int),
    })
    r = X.explore(df)
    assert r["feature_ranking"][0]["feature"] == "signal"
    assert r["feature_ranking"][0]["separation"] > 0.95
    noise = next(x for x in r["feature_ranking"] if x["feature"] == "noise")
    assert noise["separation"] < 0.55
    assert r["categorical"]["proto"]["n_unique"] == 2


def test_correlated_pair_is_reported():
    rng = np.random.default_rng(1)
    a = rng.exponential(size=2000)
    df = pd.DataFrame({"id": range(2000), "a": a, "b": a * 3 + 0.001, "c": rng.normal(size=2000),
                       "attack_cat": rng.choice(["Normal", "DoS"], 2000)})
    df["label"] = (df["attack_cat"] != "Normal").astype(int)
    pairs = X.explore(df)["high_correlations"]
    assert any({p["a"], p["b"]} == {"a", "b"} for p in pairs)
    assert not any("c" in {p["a"], p["b"]} for p in pairs)


def test_figures_build_without_error(run):
    r = run["result"]
    feature = r["feature_ranking"][0]["feature"]
    assert E.histogram_figure(feature, r["histograms"][feature]).data
    assert E.histogram_figure(feature, r["histograms"][feature], log_counts=True).layout.yaxis.type == "log"
    assert E.ranking_figure(r["feature_ranking"]).data
    assert E.class_balance_figure(r["class_counts"], after_dedup=True).data
    cat = next(iter(r["categorical"]))
    assert E.categorical_figure(cat, r["categorical"][cat]["top"]).data


def _tab(reports_dir):
    from frontend import exploration
    exploration.render_exploration(reports_dir)


def test_tab_renders_with_data_and_all_widgets_work(run):
    at = AppTest.from_function(_tab, kwargs={"reports_dir": str(run["out"])}, default_timeout=60).run()
    assert not at.exception
    assert any("SYNTHETIC" in w.value for w in at.warning)            # synthetic data is flagged
    labels = [m.label for m in at.metric]
    assert "Training flows" in labels and "Attack share" in labels
    # change the feature, toggle options: still no error
    at.selectbox(key="explore_feature").select_index(2).run()
    assert not at.exception
    at.toggle(key="explore_dedup").set_value(True).run()
    at.toggle(key="explore_logy").set_value(True).run()
    assert not at.exception


def test_tab_explains_how_to_create_the_data_when_missing(tmp_path):
    at = AppTest.from_function(_tab, kwargs={"reports_dir": str(tmp_path)}, default_timeout=30).run()
    assert not at.exception
    assert any("python -m training.explore" in i.value for i in at.info)
    assert E.load_exploration(tmp_path) is None


def test_corrupt_file_is_treated_as_missing(tmp_path):
    (tmp_path / "exploration.json").write_text("{not json")
    assert E.load_exploration(tmp_path) is None
