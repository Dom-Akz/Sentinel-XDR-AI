"""Probability calibration of P(attack), standalone.

    python -m training.calibration                              # Random Forest (the deployed model)
    python -m training.calibration --models random_forest,mlp_pytorch,hist_gradient_boosting
    python -m training.calibration --quick                      # small models (smoke test)

Why
    The app flags a flow when P(attack) >= threshold, and shows P(attack) to the analyst. A probability is
    only trustworthy if it is calibrated: among flows scored 0.8, about 80% should really be attacks.
    Random Forests and neural networks are usually not calibrated out of the box. This script measures that
    and, if it helps, learns a monotone correction.

What is calibrated
    p = P(attack) = 1 - P(Normal), the score the app thresholds on. (The "confidence" of the predicted
    attack TYPE is not calibrated here.)

Protocol (same split and seed as training/train.py)
    1. Official training file -> drop exact duplicates -> 80/20 fit/validation split.
    2. Fit the model on 'fit' and score 'validation'.
    3. The calibrator is fitted on the VALIDATION scores only. Candidates: none (keep raw), sigmoid (Platt),
       isotonic. The winner is chosen by 5-fold cross-validated Brier score inside the validation set.
    4. The model is refitted on the full de-duplicated training set and scored ONCE on the official test file;
       the calibrator learned in step 3 is applied and the test file measures the result.
       The test file is never used to fit or choose anything.

Honest limits
    * The calibrator is learned on the 'fit'-split model and applied to the refitted model (the usual
      approximation; the two are very close).
    * UNSW-NB15's test traffic differs from its training traffic (see the false-alarm rates in the README).
      A calibrator learned on validation can therefore improve validation but help less, or even hurt, on test.
      The numbers below report whatever happens; do not hide a result that got worse.
    * A calibrated probability changes what threshold 0.5 means: false alarms and missed attacks at 0.5 change.

Nothing here modifies models/ids_model.joblib or models/metrics.json. Outputs:
    models/calibration_<model>.json              the calibrator (plain numbers, no pickle)
    reports/calibration_metrics.json             full results
    reports/calibration_summary.csv              one row per model: Brier / ECE / log-loss before and after
    reports/calibration_reliability.csv          reliability-diagram data (before and after, validation and test)
    reports/calibration_reliability.png          the diagram (only if matplotlib is installed)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

from backend.preprocessing import NORMAL_LABEL, build_schema, validate_and_prepare
from training import data as D
from training import metrics as M
from training.train import candidates

EPS = 1e-6
N_BINS = 10
METHODS = ("none", "sigmoid", "isotonic")


# --------------------------------------------------------------------------- metrics

def brier(y, p) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def log_loss_binary(y, p) -> float:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_table(y, p, n_bins: int = N_BINS) -> pd.DataFrame:
    """Equal-width bins on [0, 1]: how many flows, mean predicted P(attack), observed attack share."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append({
            "bin": b, "bin_low": b / n_bins, "bin_high": (b + 1) / n_bins, "n": int(m.sum()),
            "mean_predicted": float(p[m].mean()) if m.any() else np.nan,
            "observed_attack_share": float(y[m].mean()) if m.any() else np.nan,
        })
    return pd.DataFrame(rows)


def expected_calibration_error(y, p, n_bins: int = N_BINS) -> float:
    """Average gap between predicted probability and observed attack share, weighted by bin size."""
    t = reliability_table(y, p, n_bins)
    t = t[t["n"] > 0]
    return float((t["n"] * (t["observed_attack_share"] - t["mean_predicted"]).abs()).sum() / t["n"].sum())


# --------------------------------------------------------------------------- calibrators (plain numbers)

def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def apply_calibration(cal: dict, p) -> np.ndarray:
    """Apply a calibrator dict (as saved in models/calibration_<model>.json) to raw P(attack)."""
    p = np.asarray(p, dtype=float)
    method = cal["method"]
    if method == "none":
        return np.clip(p, 0.0, 1.0)
    if method == "sigmoid":
        z = cal["a"] * _logit(p) + cal["b"]
        return 1.0 / (1.0 + np.exp(-z))
    if method == "isotonic":
        return np.clip(np.interp(p, np.asarray(cal["x"]), np.asarray(cal["y"])), 0.0, 1.0)
    raise ValueError(f"Unknown calibration method: {method!r}")


def _fit_method(method: str, y, p) -> dict:
    y = np.asarray(y).astype(int)
    if method == "none":
        return {"method": "none"}
    if method == "sigmoid":
        lr = LogisticRegression(C=1e4, max_iter=1000).fit(_logit(p).reshape(-1, 1), y)
        return {"method": "sigmoid", "a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}
    if method == "isotonic":
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(np.asarray(p, dtype=float), y)
        return {"method": "isotonic", "x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
    raise ValueError(method)


def fit_binary_calibrator(y_attack, p_raw, seed: int = 42, n_splits: int = 5) -> tuple[dict, dict]:
    """Pick the best of none / sigmoid / isotonic by cross-validated Brier score, then fit it on all of (y, p).

    Returns (calibrator, {method: cross-validated Brier}). Uses only the data it is given (validation scores).
    """
    y, p = np.asarray(y_attack).astype(int), np.asarray(p_raw, dtype=float)
    if len(np.unique(y)) < 2:
        raise ValueError("Calibration needs both Normal and Attack flows in the validation set.")
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = {m: np.zeros(len(y)) for m in METHODS}
    for tr, te in folds.split(p.reshape(-1, 1), y):
        for m in METHODS:
            oof[m][te] = apply_calibration(_fit_method(m, y[tr], p[tr]), p[te])
    cv_brier = {m: brier(y, oof[m]) for m in METHODS}
    # "none" wins ties: a correction must earn its place
    best = min(METHODS, key=lambda m: (round(cv_brier[m], 6), METHODS.index(m)))
    return _fit_method(best, y, p), cv_brier


# --------------------------------------------------------------------------- model fitting

def fit_predict_attack_proba(name: str, schema, X_train, y_train, X_eval_list, args):
    """Fit `name` on (X_train, y_train); return P(attack) for each frame in X_eval_list."""
    if name == "mlp_pytorch":
        try:
            from training.mlp import TorchMLP
        except ModuleNotFoundError as e:  # torch not installed
            raise SystemExit(f"mlp_pytorch needs PyTorch: pip install torch  ({e})")
        epochs = 3 if args.quick else args.mlp_epochs
        hidden = [64, 32] if args.quick else [256, 128, 64]
        model = TorchMLP(schema, hidden, 0.2, 1e-3, 1e-4, 512, epochs, epochs, "none", args.seed)
        model.fit(X_train, y_train, fixed_epochs=epochs)
    else:
        specs = candidates(schema, args.seed, args.quick, args.n_estimators, args.max_depth, "none")
        if name not in specs:
            raise SystemExit(f"Unknown model '{name}'. Choose from: {', '.join(list(specs) + ['mlp_pytorch'])}")
        model = specs[name][1]()
        model.fit(X_train, y_train)
    classes = [str(c) for c in model.classes_]
    normal_idx = classes.index(NORMAL_LABEL)
    return [np.clip(1.0 - model.predict_proba(X)[:, normal_idx], 0.0, 1.0) for X in X_eval_list]


def _summ(y, p) -> dict:
    return {"brier": brier(y, p), "ece": expected_calibration_error(y, p), "log_loss": log_loss_binary(y, p),
            "mean_predicted": float(np.mean(p)), "observed_attack_share": float(np.mean(y))}


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Not serialisable: {type(o)}")


def _plot(reliability: pd.DataFrame, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return False
    models = list(reliability["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.6), squeeze=False)
    for ax, name in zip(axes[0], models):
        ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
        for stage, color in (("before", "#D55E00"), ("after", "#0072B2")):
            d = reliability[(reliability["model"] == name) & (reliability["split"] == "test")
                            & (reliability["stage"] == stage) & (reliability["n"] > 0)]
            ax.plot(d["mean_predicted"], d["observed_attack_share"], "o-", color=color, label=f"{stage} (test)")
        ax.set_title(name)
        ax.set_xlabel("Predicted P(attack)")
        ax.set_ylabel("Observed share of attacks")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- main

def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=D.DEFAULT_TRAIN)
    ap.add_argument("--test", default=D.DEFAULT_TEST)
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--reports-dir", default="reports")
    ap.add_argument("--models", default="random_forest",
                    help="comma-separated: random_forest, hist_gradient_boosting, logistic_regression, mlp_pytorch")
    ap.add_argument("--seed", type=int, default=42, help="keep equal to train.py for the same split")
    ap.add_argument("--val-size", type=float, default=0.2)
    ap.add_argument("--n-estimators", type=int, default=100)
    ap.add_argument("--max-depth", type=int, default=18)
    ap.add_argument("--mlp-epochs", type=int, default=40, help="fixed number of epochs for mlp_pytorch")
    ap.add_argument("--max-train-rows", type=int, default=None, help="subsample the training set (speed)")
    ap.add_argument("--quick", action="store_true", help="smaller models for a fast smoke test")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    names = [n.strip() for n in args.models.split(",") if n.strip()]
    t_start = time.perf_counter()

    is_synthetic = (Path(args.train).parent / "SYNTHETIC.txt").exists()
    if is_synthetic:
        print("!! SYNTHETIC data detected: results are for plumbing tests only. !!")

    print("[1/4] Loading and cleaning data")
    train_raw, test_raw = D.load_table(args.train), D.load_table(args.test)
    schema = build_schema(train_raw)
    train_clean, n_dropped = D.drop_duplicates(train_raw, schema)
    if args.max_train_rows and len(train_clean) > args.max_train_rows:
        train_clean = train_clean.sample(args.max_train_rows, random_state=args.seed).reset_index(drop=True)
    X_train, _ = validate_and_prepare(train_clean, schema)
    y_train = train_clean["attack_cat"].to_numpy().astype(str)
    X_test, _ = validate_and_prepare(test_raw, schema)
    attack_test = (test_raw["attack_cat"].to_numpy().astype(str) != NORMAL_LABEL)
    stratify = y_train if pd.Series(y_train).value_counts().min() >= 2 else None
    idx_fit, idx_val = train_test_split(
        np.arange(len(X_train)), test_size=args.val_size, stratify=stratify, random_state=args.seed)
    X_fit, y_fit = X_train.iloc[idx_fit], y_train[idx_fit]
    X_val, y_val = X_train.iloc[idx_val], y_train[idx_val]
    attack_val = y_val != NORMAL_LABEL
    print(f"      train {len(train_clean)} rows ({n_dropped} duplicates removed), validation {len(X_val)}, "
          f"test {len(X_test)}")

    model_dir, reports_dir = Path(args.model_dir), Path(args.reports_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    summary_rows, reliability_rows = [], []
    for name in names:
        print(f"[2/4] {name}: fit on the fit split, learn the calibrator on validation")
        (p_val_raw,) = fit_predict_attack_proba(name, schema, X_fit, y_fit, [X_val], args)
        calibrator, cv_brier = fit_binary_calibrator(attack_val, p_val_raw, seed=args.seed)
        print(f"      cross-validated Brier on validation: "
              + ", ".join(f"{m} {v:.4f}" for m, v in cv_brier.items()) + f"  -> chosen: {calibrator['method']}")

        print(f"[3/4] {name}: refit on the full training set, score the official test file once")
        (p_test_raw,) = fit_predict_attack_proba(name, schema, X_train, y_train, [X_test], args)
        p_test_cal = apply_calibration(calibrator, p_test_raw)
        p_val_cal = apply_calibration(calibrator, p_val_raw)  # in-sample for the calibrator: shown for reference only

        before, after = _summ(attack_test, p_test_raw), _summ(attack_test, p_test_cal)
        bin_before = M.binary_metrics(attack_test, p_test_raw, 0.5)
        bin_after = M.binary_metrics(attack_test, p_test_cal, 0.5)
        print(f"      test Brier {before['brier']:.4f} -> {after['brier']:.4f} | "
              f"ECE {before['ece']:.4f} -> {after['ece']:.4f} | log-loss {before['log_loss']:.4f} -> {after['log_loss']:.4f}")
        print(f"      at threshold 0.5: missed attacks {bin_before['fn']} -> {bin_after['fn']}, "
              f"false alarms {bin_before['fp']} -> {bin_after['fp']}")

        (model_dir / f"calibration_{name}.json").write_text(json.dumps(
            {"model": name, "target": "P(attack) = 1 - P(Normal)", "is_synthetic": is_synthetic,
             "fitted_on": "validation split of the official training file", **calibrator}, indent=2))
        results[name] = {
            "chosen_method": calibrator["method"],
            "cv_brier_on_validation": cv_brier,
            "validation_in_sample": {"before": _summ(attack_val, p_val_raw), "after": _summ(attack_val, p_val_cal)},
            "test": {"before": before, "after": after,
                     "binary_at_0.5_before": bin_before, "binary_at_0.5_after": bin_after},
            "brier_improved_on_test": bool(after["brier"] < before["brier"]),
        }
        summary_rows.append({
            "model": name, "method": calibrator["method"],
            "brier_before": before["brier"], "brier_after": after["brier"],
            "ece_before": before["ece"], "ece_after": after["ece"],
            "log_loss_before": before["log_loss"], "log_loss_after": after["log_loss"],
            "missed_attacks_at_0.5_before": bin_before["fn"], "missed_attacks_at_0.5_after": bin_after["fn"],
            "false_alarms_at_0.5_before": bin_before["fp"], "false_alarms_at_0.5_after": bin_after["fp"],
        })
        for split, y, raw, cal in (("validation", attack_val, p_val_raw, p_val_cal),
                                   ("test", attack_test, p_test_raw, p_test_cal)):
            for stage, p in (("before", raw), ("after", cal)):
                t = reliability_table(y, p)
                t.insert(0, "stage", stage)
                t.insert(0, "split", split)
                t.insert(0, "model", name)
                reliability_rows.append(t)

    print("[4/4] Writing reports")
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(reports_dir / "calibration_summary.csv", index=False)
    reliability = pd.concat(reliability_rows, ignore_index=True)
    reliability.to_csv(reports_dir / "calibration_reliability.csv", index=False)
    plotted = _plot(reliability, reports_dir / "calibration_reliability.png")
    out = {
        "is_synthetic": is_synthetic,
        "target": "P(attack) = 1 - P(Normal)",
        "protocol": (
            "Calibrator fitted on the validation split only (method chosen by 5-fold cross-validated Brier among "
            "none/sigmoid/isotonic); model refitted on the full de-duplicated training set and scored once on the "
            "official test file with the calibrator applied. The test file is never used to fit or choose anything."
        ),
        "models": results,
        "limitations": [
            "The calibrator is learned on the fit-split model and applied to the refitted model (approximation).",
            "UNSW-NB15 test traffic differs from training traffic: a calibrator learned on validation may help less on test.",
            "Only P(attack) is calibrated, not the confidence of the predicted attack type.",
        ],
    }
    (reports_dir / "calibration_metrics.json").write_text(json.dumps(out, indent=2, default=_json_default))
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Done in {time.perf_counter() - t_start:.1f}s. Calibrators: {model_dir}/calibration_*.json  "
          f"Reports: {reports_dir}/calibration_*" + ("" if plotted else "  (no PNG: matplotlib not installed)"))
    return out


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
