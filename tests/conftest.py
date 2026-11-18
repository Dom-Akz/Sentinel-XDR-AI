"""Shared fixtures.

The tests train a small model on SYNTHETIC data (generated on the fly) so they run
offline and fast. They verify that the code works, NOT how good the detector is.
"""
from __future__ import annotations

import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from training.make_synthetic import write_synthetic
from training.train import main as train_main


@pytest.fixture(scope="session")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("ids")
    train_csv, test_csv = write_synthetic(root / "data", n_train=3000, n_test=1200, seed=11)
    model_dir, reports_dir = root / "models", root / "reports"
    train_main([
        "--train", str(train_csv), "--test", str(test_csv),
        "--model-dir", str(model_dir), "--reports-dir", str(reports_dir), "--quick",
    ])
    return {"root": root, "train": train_csv, "test": test_csv,
            "model_dir": model_dir, "reports_dir": reports_dir}


@pytest.fixture(scope="session")
def test_df(workspace) -> pd.DataFrame:
    return pd.read_csv(workspace["test"])


@pytest.fixture(scope="session")
def client(workspace):
    mp = pytest.MonkeyPatch()
    mp.setenv("IDS_MODEL_DIR", str(workspace["model_dir"]))
    from backend.main import create_app

    with TestClient(create_app()) as c:
        yield c
    mp.undo()


@pytest.fixture()
def empty_model_client(tmp_path):
    """An API started without any trained model."""
    mp = pytest.MonkeyPatch()
    mp.setenv("IDS_MODEL_DIR", str(tmp_path))
    from backend.main import create_app

    with TestClient(create_app()) as c:
        yield c
    mp.undo()


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode()
