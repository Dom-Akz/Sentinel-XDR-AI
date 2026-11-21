"""Isolation Forest anomaly detector (unsupervised / semi-supervised), standalone.

    python -m training.isolation_forest                 # official UNSW-NB15 files in data/raw/
    python -m training.isolation_forest --quick         # fewer trees (smoke test)
    python -m training.isolation_forest --target-fpr 0.10   # allow 10% of normal flows to alert (default 5%)
    python -m training.isolation_forest --threshold-rule f1 # maximise validation F1 instead (see warning below)

What it is
    An Isolation Forest does not learn attack classes. It learns what ordinary traffic looks like
    (fitted on Normal flows only, by default) and scores how unusual a flow is. It answers
    "attack or not?" only, so there is no macro-F1 here; instead the report gives the detection rate
    (recall) of every attack class at the chosen threshold, plus PR-AUC / ROC-AUC.

Score
    raw = -IsolationForest.score_samples(x)         higher = more unusual
    p   = share of reference Normal flows whose raw score is <= raw(x)      in [0, 1]
    A flow is an alert when p >= threshold. Because p is a percentile of normal traffic,
    threshold 0.95 means "roughly 5% of normal flows raise an alert" (target false-alarm rate).

Protocol (same split and rules as training/train.py, so numbers are comparable)
    1. Official training file -> drop exact duplicates -> 80/20 fit/validation split (same seed).
    2. Fit on the Normal flows of 'fit'. The threshold is chosen on 'validation' only:
       threshold = 1 - --target-fpr (default 0.05, i.e. about 5% of normal flows may alert).
       --threshold-rule f1 maximises validation F1 instead, but attacks are the majority class in
       UNSW-NB15, so that rule tends to flag almost every flow (very high false-alarm rate).
    3. Refit on the full de-duplicated training set (Normal flows) and score the official test file ONCE
       with that threshold. Nothing is tuned on the test file.

Reference scores are computed on the training Normal flows themselves. This is only slightly
optimistic here because each tree sees at most --max-samples rows (256 by default), so a given flow
is inside very few trees' training samples.

Nothing here modifies models/ids_model.joblib or models/metrics.json. Outputs:
    models/isolation_forest.joblib
    reports/isolation_forest_metrics.json            full results
    reports/isolation_forest_per_class.csv           detection rate per attack class (+ FPR on Normal)
    reports/isolation_forest_threshold_sweep.csv     validation trade-off (missed attacks vs false alarms)
    reports/isolation_forest_comparison_row.csv      one row, same columns as reports/model_comparison.csv
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from backend.preprocessing import NORMAL_LABEL, Schema, build_schema, validate_and_prepare
from training import data as D
from training import metrics as M
from training.train import linear_preprocessor, tree_preprocessor

MODEL_NAME = "isolation_forest"
ARTIFACT_FILE = "isolation_forest.joblib"
METRICS_JSON = "isolation_forest_metrics.json"
REFERENCE_POINTS = 1001  # size of the stored percentile table


# --------------------------------------------------------------------------- scoring

def raw_anomaly_score(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Higher = more unusual. Uses the fitted preprocessor then the Isolation Forest."""
    Z = pipe.named_steps["prep"].transform(X)
    return -pipe.named_steps["iforest"].score_samples(Z)


def percentile_table(reference_scores: np.ndarray, points: int = REFERENCE_POINTS) -> dict:
    """Compact empirical CDF of the reference (Normal) scores."""
    probs = np.linspace(0.0, 1.0, points)
    return {"values": np.quantile(reference_scores, probs).tolist(), "probs": probs.tolist()}


def to_probability(raw: np.ndarray, table: dict) -> np.ndarray:
    """Map raw scores to [0, 1] with the reference percentile table."""
    return np.interp(raw, np.asarray(table["values"]), np.asarray(table["probs"]))


def score_flows(artifact: dict, df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    """Score raw flows with a saved artifact (validation + imputation shared with the API)."""
    schema = Schema.from_dict(artifact["schema"])
    X, warnings_ = validate_and_prepare(df, schema)
    raw = raw_anomaly_score(artifact["pipeline"], X)
    p = to_probability(raw, artifact["reference"])
    t = artifact["threshold"] if threshold is None else threshold
    out = pd.DataFrame({
        "anomaly_score": raw,
        "attack_probability": p,
        "prediction": np.where(p >= t, "Attack", "Normal"),
    }, index=df.index)
    out.attrs["warnings"] = warnings_
    return out


# --------------------------------------------------------------------------- fitting

def build_pipeline(schema: Schema, n_estimators: int, max_samples: int | str, seed: int,
                   preprocess: str) -> Pipeline:
    prep = linear_preprocessor(schema) if preprocess == "log" else tree_preprocessor(schema)
    return Pipeline([
        ("prep", prep),
        ("iforest", IsolationForest(
            n_estimators=n_estimators, max_samples=max_samples, contamination="auto",
            n_jobs=-1, random_state=seed)),
    ])


def fit_detector(schema: Schema, X: pd.DataFrame, y: np.ndarray, *, fit_on: str, n_estimators: int,
                 max_samples: int | str, seed: int, preprocess: str):
    """Fit on Normal flows (or everything) and build the Normal reference table."""
    is_normal = y == NORMAL_LABEL
    if not is_normal.any():
        raise ValueError("No Normal flows in the training data: the Isolation Forest needs a reference.")
    X_fit = X[is_normal] if fit_on == "normal" else X
    pipe = build_pipeline(schema, n_estimators, max_samples, seed, preprocess)
    pipe.fit(X_fit)
    reference = raw_anomaly_score(pipe, X[is_normal])
    return pipe, percentile_table(reference)


def choose_threshold(y_val: np.ndarray, p_val: np.ndarray, target_fpr: float | None) -> tuple[float, str]:
    """Pick the decision threshold on VALIDATION data only."""
    if target_fpr is not None:
        return float(np.clip(1.0 - target_fpr, 0.0, 1.0)), f"target false-alarm rate {target_fpr:.3f}"
    attack = y_val != NORMAL_LABEL
    best_t, best_f1 = 0.5, -1.0
    for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
        f1 = M.binary_metrics(attack, p_val, float(t))["f1"]
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, f"max validation F1 ({best_f1:.3f})"


# --------------------------------------------------------------------------- evaluation

def per_class_detection(y: np.ndarray, p: np.ndarray, threshold: float) -> pd.DataFrame:
    """Share of each class flagged as an attack. Attack classes: recall. Normal: false-alarm rate."""
    rows = []
    for cls in sorted(set(y), key=lambda c: (c != NORMAL_LABEL, c)):
        m = y == cls
        flagged = int((p[m] >= threshold).sum())
        rows.append({
            "class": cls, "support": int(m.sum()), "flagged_as_attack": flagged,
            "rate": flagged / m.sum() if m.sum() else 0.0,
            "meaning": "false-alarm rate (lower is better)" if cls == NORMAL_LABEL
            else "detection rate = recall (higher is better)",
        })
    return pd.DataFrame(rows)


def _latency_ms_per_1000(pipe: Pipeline, X: pd.DataFrame) -> float:
    batch = X.iloc[: min(len(X), 1000)]
    best = float("inf")
    for _ in range(3):
        t = time.perf_counter()
        raw_anomaly_score(pipe, batch)
        best = min(best, time.perf_counter() - t)
    return float(best / len(batch) * 1000 * 1000)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Not serialisable: {type(o)}")


# --------------------------------------------------------------------------- main

def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=D.DEFAULT_TRAIN)
    ap.add_argument("--test", default=D.DEFAULT_TEST)
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--reports-dir", default="reports")
    ap.add_argument("--seed", type=int, default=42, help="keep equal to train.py for the same split")
    ap.add_argument("--val-size", type=float, default=0.2)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--max-samples", type=int, default=256, help="rows per tree (default 256)")
    ap.add_argument("--fit-on", choices=["normal", "all"], default="normal",
                    help="'normal': semi-supervised (default). 'all': fully unsupervised on every flow")
    ap.add_argument("--preprocess", choices=["log", "tree"], default="log",
                    help="'log': signed log1p + standardise + one-hot (default). 'tree': raw numbers + ordinal codes")
    ap.add_argument("--threshold-rule", choices=["fpr", "f1"], default="fpr",
                    help="'fpr': fixed false-alarm budget (default). 'f1': maximise validation F1 "
                         "(tends to flag nearly everything on this attack-heavy dataset)")
    ap.add_argument("--target-fpr", type=float, default=0.05,
                    help="share of Normal flows allowed to raise an alert (default 0.05); used with --threshold-rule fpr")
    ap.add_argument("--max-train-rows", type=int, default=None, help="subsample the training set (speed)")
    ap.add_argument("--quick", action="store_true", help="fewer trees for a fast smoke test")
    args = ap.parse_args(argv)
    if not 0.0 < args.target_fpr < 1.0:
        ap.error("--target-fpr must be between 0 and 1 (e.g. 0.05)")
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    n_estimators = min(args.n_estimators, 50) if args.quick else args.n_estimators
    t_start = time.perf_counter()

    is_synthetic = (Path(args.train).parent / "SYNTHETIC.txt").exists()
    if is_synthetic:
        print("!! SYNTHETIC data detected: results are for plumbing tests only. !!")

    print("[1/5] Loading and cleaning data")
    train_raw, test_raw = D.load_table(args.train), D.load_table(args.test)
    schema = build_schema(train_raw)
    audit, test_in_train = D.audit(train_raw, test_raw, schema)
    train_clean, n_dropped = D.drop_duplicates(train_raw, schema)
    if args.max_train_rows and len(train_clean) > args.max_train_rows:
        train_clean = train_clean.sample(args.max_train_rows, random_state=args.seed).reset_index(drop=True)
    X_train, _ = validate_and_prepare(train_clean, schema)
    y_train = train_clean["attack_cat"].to_numpy()
    X_test, _ = validate_and_prepare(test_raw, schema)
    y_test = test_raw["attack_cat"].to_numpy().astype(str)
    print(f"      train {len(train_clean)} rows after removing {n_dropped} duplicates "
          f"({int((y_train == NORMAL_LABEL).sum())} Normal), test {len(test_raw)} rows")

    stratify = y_train if pd.Series(y_train).value_counts().min() >= 2 else None
    idx_fit, idx_val = train_test_split(
        np.arange(len(X_train)), test_size=args.val_size, stratify=stratify, random_state=args.seed)
    X_fit, y_fit = X_train.iloc[idx_fit], y_train[idx_fit]
    X_val, y_val = X_train.iloc[idx_val], y_train[idx_val].astype(str)

    print(f"[2/5] Fitting on '{args.fit_on}' flows of the fit split ({n_estimators} trees) and choosing the threshold")
    pipe_fit, ref_fit = fit_detector(
        schema, X_fit, y_fit, fit_on=args.fit_on, n_estimators=n_estimators,
        max_samples=args.max_samples, seed=args.seed, preprocess=args.preprocess)
    p_val = to_probability(raw_anomaly_score(pipe_fit, X_val), ref_fit)
    threshold, how = choose_threshold(y_val, p_val, args.target_fpr if args.threshold_rule == "fpr" else None)
    val_binary = M.binary_metrics(y_val != NORMAL_LABEL, p_val, threshold)
    sweep = M.threshold_sweep(y_val != NORMAL_LABEL, p_val, np.round(np.arange(0.05, 1.0, 0.05), 2))
    print(f"      threshold {threshold:.2f} ({how}) | validation recall {val_binary['recall']:.3f} "
          f"FPR {val_binary['fpr']:.3f} PR-AUC {val_binary['pr_auc']:.3f}")

    print("[3/5] Refitting on the full de-duplicated training set and scoring the official test file once")
    t0 = time.perf_counter()
    pipe, reference = fit_detector(
        schema, X_train, y_train, fit_on=args.fit_on, n_estimators=n_estimators,
        max_samples=args.max_samples, seed=args.seed, preprocess=args.preprocess)
    fit_seconds = time.perf_counter() - t0
    p_test = to_probability(raw_anomaly_score(pipe, X_test), reference)
    attack_test = y_test != NORMAL_LABEL
    test_binary = M.binary_metrics(attack_test, p_test, threshold)
    unseen = ~test_in_train
    unseen_binary = (M.binary_metrics(attack_test[unseen], p_test[unseen], threshold)
                     if unseen.any() and 0 < attack_test[unseen].sum() < unseen.sum() else None)
    per_class = per_class_detection(y_test, p_test, threshold)
    latency = _latency_ms_per_1000(pipe, X_test)
    print(f"      test: recall {test_binary['recall']:.3f} precision {test_binary['precision']:.3f} "
          f"FPR {test_binary['fpr']:.3f} FN {test_binary['fn']} FP {test_binary['fp']} "
          f"PR-AUC {test_binary['pr_auc']:.3f} ROC-AUC {test_binary['roc_auc']:.3f} | fit {fit_seconds:.1f}s")

    print("[4/5] Saving the model and reports (the supervised app model and metrics.json are not touched)")
    model_dir, reports_dir = Path(args.model_dir), Path(args.reports_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model_name": "Isolation Forest",
        "approach": f"anomaly detection, fitted on {args.fit_on} flows",
        "dataset_name": "UNSW-NB15" + (" (SYNTHETIC test data)" if is_synthetic else ""),
        "dataset_url": D.DATASET_URL,
        "is_synthetic": is_synthetic,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_rows": int(len(train_clean)),
        "test_rows": int(len(test_raw)),
        "seed": args.seed,
        "threshold_rule": how,
        "preprocess": args.preprocess,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "hyperparameters": pipe.named_steps["iforest"].get_params(),
    }
    artifact = {
        "pipeline": pipe, "reference": reference, "threshold": threshold,
        "schema": schema.to_dict(), "metadata": metadata,
    }
    model_path = model_dir / ARTIFACT_FILE
    joblib.dump(artifact, model_path, compress=3)

    results = {
        "created_at": metadata["trained_at"],
        "is_synthetic": is_synthetic,
        "model": MODEL_NAME,
        "role": "anomaly detector",
        "threshold": threshold,
        "threshold_rule": how,
        "fit_on": args.fit_on,
        "protocol": (
            "Official train file -> de-duplicated -> 80/20 fit/validation split (same seed as train.py). "
            "Threshold chosen on validation only; model refitted on the full de-duplicated training set and "
            "scored once on the official test file. Binary (Normal vs Attack) only: an anomaly detector has no "
            "attack-class output, so no macro-F1. Per-class numbers are detection rates at the chosen threshold."
        ),
        "validation": val_binary,
        "test": test_binary,
        "test_excluding_rows_seen_in_train": unseen_binary,
        "test_excluding_rows_seen_in_train_n": int(unseen.sum()),
        "per_class_detection_test": per_class.set_index("class").to_dict(orient="index"),
        "threshold_sweep_validation": sweep,
        "fit_seconds": fit_seconds,
        "latency_ms_per_1000_flows": latency,
        "model_size_mb": model_path.stat().st_size / 1024 / 1024,
        "metadata": metadata,
        "limitations": [
            "UNSW-NB15 is lab-generated 2015 traffic with synthetic attacks; scores do not predict real-world performance.",
            "An Isolation Forest only says 'unusual'; it cannot name the attack type.",
            "Attacks that look like ordinary traffic (e.g. Analysis, Backdoor, Fuzzers) are expected to be detected poorly.",
            "Reference scores come from the training Normal flows themselves (slightly optimistic).",
        ],
    }
    (reports_dir / METRICS_JSON).write_text(json.dumps(results, indent=2, default=_json_default))
    per_class.to_csv(reports_dir / "isolation_forest_per_class.csv", index=False)
    pd.DataFrame(sweep).to_csv(reports_dir / "isolation_forest_threshold_sweep.csv", index=False)
    pd.DataFrame([{
        "model": MODEL_NAME, "role": "anomaly detector",
        "macro_f1": None, "weighted_f1": None, "accuracy": None,   # 10-class accuracy does not exist here (binary accuracy is in the JSON)
        "binary_precision": test_binary["precision"], "binary_recall": test_binary["recall"],
        "binary_f1": test_binary["f1"], "binary_fpr": test_binary["fpr"], "binary_fnr": test_binary["fnr"],
        "false_negatives": test_binary["fn"], "false_positives": test_binary["fp"],
        "pr_auc": test_binary["pr_auc"],
        "recall_on_unseen_rows": unseen_binary["recall"] if unseen_binary else None,
        "fpr_on_unseen_rows": unseen_binary["fpr"] if unseen_binary else None,
        "latency_ms_per_1000": latency, "fit_seconds": fit_seconds,
    }]).to_csv(reports_dir / "isolation_forest_comparison_row.csv", index=False)

    print("[5/5] Detection rate per class on the official test set (threshold "
          f"{threshold:.2f}; Normal row = false-alarm rate)")
    print(per_class[["class", "support", "flagged_as_attack", "rate"]].to_string(
        index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Done in {time.perf_counter() - t_start:.1f}s. Model: {model_path}  Reports: {reports_dir}/isolation_forest_*")
    return results


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
