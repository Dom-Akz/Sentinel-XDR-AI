import numpy as np
import pandas as pd
import pytest

from backend.preprocessing import (
    InputValidationError,
    build_schema,
    normalize_attack_labels,
    validate_and_prepare,
)


@pytest.fixture()
def schema(workspace):
    df = pd.read_csv(workspace["train"])
    return build_schema(df)


@pytest.fixture()
def flows(test_df):
    return test_df.head(20).copy()


def test_schema_excludes_label_columns(schema):
    feats = set(schema.features)
    assert not feats & {"id", "attack_cat", "label"}
    assert set(schema.categorical_features) == {"proto", "service", "state"}
    assert len(schema.features) == 42


def test_extra_columns_are_ignored_and_order_is_fixed(schema, flows):
    shuffled = flows[list(reversed(flows.columns))]
    out, warnings = validate_and_prepare(shuffled, schema)
    assert list(out.columns) == schema.features
    assert warnings == []
    assert len(out) == len(flows)


def test_missing_columns_raise_with_details(schema, flows):
    with pytest.raises(InputValidationError) as e:
        validate_and_prepare(flows.drop(columns=["dur", "sbytes"]), schema)
    assert set(e.value.details["missing_columns"]) == {"dur", "sbytes"}


def test_non_numeric_text_in_numeric_column_is_rejected(schema, flows):
    flows = flows.astype({"dur": object})
    flows.loc[flows.index[3], "dur"] = "abc"
    with pytest.raises(InputValidationError) as e:
        validate_and_prepare(flows, schema)
    assert "dur" in e.value.details["invalid_numeric_columns"]
    assert e.value.details["invalid_numeric_columns"]["dur"]["first_rows"] == [3]


def test_missing_and_infinite_values_are_imputed_with_warning(schema, flows):
    flows = flows.astype({"sbytes": float, "dbytes": float})  # ints cannot hold NaN/inf
    flows.loc[flows.index[0], "sbytes"] = np.nan
    flows.loc[flows.index[1], "dbytes"] = np.inf
    out, warnings = validate_and_prepare(flows, schema)
    assert out["sbytes"].iloc[0] == schema.numeric_medians["sbytes"]
    assert np.isfinite(out[schema.numeric_features].to_numpy()).all()
    assert len(warnings) == 1 and "replaced by the training median" in warnings[0]


def test_unseen_category_gives_warning_not_error(schema, flows):
    flows.loc[flows.index[0], "proto"] = "quic-v9"
    out, warnings = validate_and_prepare(flows, schema)
    assert any("proto" in w and "not seen" in w for w in warnings)
    assert len(out) == len(flows)


def test_column_names_are_matched_case_insensitively(schema, flows):
    flows = flows.rename(columns={"dur": "DUR", "proto": " Proto "})
    out, _ = validate_and_prepare(flows, schema)
    assert "dur" in out.columns and "proto" in out.columns


def test_empty_input_rejected(schema, flows):
    with pytest.raises(InputValidationError):
        validate_and_prepare(flows.iloc[0:0], schema)


def test_label_normalisation():
    s = pd.Series(["Normal", " backdoors ", "DoS", None, "", "Exploits", "weird"])
    out = normalize_attack_labels(s).tolist()
    assert out == ["Normal", "Backdoor", "DoS", "Normal", "Normal", "Exploits", "weird"]
