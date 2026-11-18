"""PyTorch MLP on tabular flow features (the deep-learning model of the comparison), standalone.

    python -m training.mlp                      # official UNSW-NB15 files in data/raw/
    python -m training.mlp --quick              # tiny network, 3 epochs (smoke test)
    python -m training.mlp --hidden 512,256,128 --dropout 0.3 --max-epochs 60

Model
    flow features -> signed log1p + standardise (numbers) / one-hot (categories)
    -> [Linear -> BatchNorm -> ReLU -> Dropout] x N -> Linear(10 classes) -> softmax
    Trained with AdamW and cross-entropy. P(attack) = 1 - P(Normal), exactly like the Random Forest in the
    app, so every metric is computed by the same code (training/metrics.py) and the results are comparable.

Protocol (same split, seed and rules as training/train.py)
    1. Official training file -> drop exact duplicates -> 80/20 fit/validation split.
    2. Fit on 'fit'. After every epoch the validation loss is measured; training stops when it has not
       improved for --patience epochs and the best epoch is restored (early stopping uses validation only).
    3. Refit from scratch on the full de-duplicated training set for the SAME number of epochs as the best
       one, then score the official test file ONCE. Nothing is tuned on the test file.
    Class weighting is off by default (as for the other models; it inflates false alarms).

Nothing here modifies models/ids_model.joblib or models/metrics.json. Outputs:
    models/mlp.joblib                       preprocessor + weights (as plain numpy arrays) + metadata
    reports/mlp_metrics.json                full results
    reports/mlp_per_class.csv               per-class precision / recall / F1 / support
    reports/mlp_confusion_matrix.csv
    reports/mlp_training_curve.csv          loss per epoch (fit model)
    reports/mlp_threshold_sweep.csv         validation trade-off (missed attacks vs false alarms)
    reports/mlp_comparison_row.csv          one row, same columns as reports/model_comparison.csv
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn

from backend.preprocessing import NORMAL_LABEL, Schema, build_schema, validate_and_prepare
from training import data as D
from training import metrics as M
from training.train import linear_preprocessor

MODEL_NAME = "mlp_pytorch"
ARTIFACT_FILE = "mlp.joblib"
METRICS_JSON = "mlp_metrics.json"
DEFAULT_THRESHOLD = 0.5


# --------------------------------------------------------------------------- network

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_network(n_inputs: int, n_classes: int, hidden: list[int], dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = n_inputs
    for h in hidden:
        layers += [nn.Linear(width, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
        width = h
    layers.append(nn.Linear(width, n_classes))
    return nn.Sequential(*layers)


class TorchMLP:
    """Small sklearn-like wrapper: fit(X_df, y), predict_proba(X_df), classes_.

    X is the prepared feature DataFrame (output of validate_and_prepare); the preprocessor is part of the model.
    """

    def __init__(self, schema: Schema, hidden: list[int], dropout: float, lr: float, weight_decay: float,
                 batch_size: int, max_epochs: int, patience: int, class_weight: str, seed: int):
        self.schema, self.hidden, self.dropout = schema, list(hidden), dropout
        self.lr, self.weight_decay, self.batch_size = lr, weight_decay, batch_size
        self.max_epochs, self.patience, self.class_weight, self.seed = max_epochs, patience, class_weight, seed
        self.prep = None
        self.net: nn.Sequential | None = None
        self.classes_: np.ndarray | None = None
        self.curve: list[dict] = []
        self.best_epoch: int = 0

    # -- data
    def _tensor(self, X: pd.DataFrame) -> torch.Tensor:
        return torch.from_numpy(np.asarray(self.prep.transform(X), dtype=np.float32))

    def _encode(self, y: np.ndarray) -> torch.Tensor:
        index = {c: i for i, c in enumerate(self.classes_)}
        return torch.tensor([index[v] for v in y], dtype=torch.long)

    def _loss_fn(self, y_idx: torch.Tensor) -> nn.CrossEntropyLoss:
        if self.class_weight == "none":
            return nn.CrossEntropyLoss()
        counts = torch.bincount(y_idx, minlength=len(self.classes_)).clamp(min=1).float()
        w = counts.sum() / (len(counts) * counts)
        return nn.CrossEntropyLoss(weight=w)

    # -- training
    def fit(self, X: pd.DataFrame, y: np.ndarray, X_val: pd.DataFrame | None = None,
            y_val: np.ndarray | None = None, fixed_epochs: int | None = None) -> "TorchMLP":
        """With validation data: early stopping, restores the best epoch. With fixed_epochs: plain training."""
        set_seed(self.seed)
        self.classes_ = np.array(sorted(set(y)))
        self.prep = linear_preprocessor(self.schema)
        Xt, yt = self._tensor_fit(X), self._encode(y)
        self.net = build_network(Xt.shape[1], len(self.classes_), self.hidden, self.dropout)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = self._loss_fn(yt)
        use_val = X_val is not None and fixed_epochs is None
        if use_val:
            Xv, yv = self._tensor(X_val), self._encode(y_val)
        epochs = fixed_epochs if fixed_epochs is not None else self.max_epochs
        gen = torch.Generator().manual_seed(self.seed)
        best_loss, best_state, bad = float("inf"), None, 0
        self.curve, self.best_epoch = [], epochs

        for epoch in range(1, epochs + 1):
            self.net.train()
            perm = torch.randperm(len(Xt), generator=gen)
            running, seen = 0.0, 0
            for i in range(0, len(perm), self.batch_size):
                idx = perm[i:i + self.batch_size]
                if len(idx) < 2:  # BatchNorm needs more than one row
                    continue
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                running += loss.item() * len(idx)
                seen += len(idx)
            row = {"epoch": epoch, "train_loss": running / max(seen, 1)}
            if use_val:
                self.net.eval()
                with torch.no_grad():
                    logits = self.net(Xv)
                    row["val_loss"] = float(nn.functional.cross_entropy(logits, yv).item())
                    row["val_macro_f1"] = float(f1_score(
                        yv.numpy(), logits.argmax(1).numpy(), average="macro", zero_division=0))
                if row["val_loss"] < best_loss - 1e-5:
                    best_loss, bad, self.best_epoch = row["val_loss"], 0, epoch
                    best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                else:
                    bad += 1
            self.curve.append(row)
            if use_val and bad >= self.patience:
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def _tensor_fit(self, X: pd.DataFrame) -> torch.Tensor:
        return torch.from_numpy(np.asarray(self.prep.fit_transform(X), dtype=np.float32))

    # -- inference
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            return torch.softmax(self.net(self._tensor(X)), dim=1).numpy().astype(np.float64)

    # -- (de)serialisation: weights are stored as plain numpy arrays, not as torch objects
    def to_artifact(self) -> dict:
        return {
            "preprocessor": self.prep,
            "weights": {k: v.numpy().copy() for k, v in self.net.state_dict().items()},
            "n_inputs": int(next(iter(self.net.parameters())).shape[1]),
            "hidden": self.hidden, "dropout": self.dropout,
            "classes": [str(c) for c in self.classes_],
        }

    @classmethod
    def from_artifact(cls, art: dict) -> "TorchMLP":
        obj = cls.__new__(cls)
        obj.prep = art["preprocessor"]
        obj.classes_ = np.array(art["classes"])
        obj.hidden, obj.dropout = list(art["hidden"]), art["dropout"]
        obj.net = build_network(art["n_inputs"], len(obj.classes_), obj.hidden, obj.dropout)
        obj.net.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in art["weights"].items()})
        obj.net.eval()
        return obj


def predict_flows(artifact: dict, df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    """Score raw flows with a saved artifact (validation + imputation shared with the API)."""
    schema = Schema.from_dict(artifact["schema"])
    X, warnings_ = validate_and_prepare(df, schema)
    model = TorchMLP.from_artifact(artifact["model"])
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    p_attack = np.clip(1.0 - proba[:, classes.index(NORMAL_LABEL)], 0.0, 1.0)
    t = artifact["default_threshold"] if threshold is None else threshold
    top = proba.argmax(1)
    attack_proba = proba.copy()
    attack_proba[:, classes.index(NORMAL_LABEL)] = -1.0
    most_likely_attack = np.asarray(classes, dtype=object)[attack_proba.argmax(1)]
    out = pd.DataFrame({
        "prediction": np.where(p_attack >= t, "Attack", "Normal"),
        "attack_type": np.where(p_attack >= t, most_likely_attack, NORMAL_LABEL),
        "confidence": proba[np.arange(len(proba)), top],
        "attack_probability": p_attack,
    }, index=df.index)
    out.attrs["warnings"] = warnings_
    return out


# --------------------------------------------------------------------------- helpers

def _latency_ms_per_1000(model: TorchMLP, X: pd.DataFrame) -> float:
    batch = X.iloc[: min(len(X), 1000)]
    best = float("inf")
    for _ in range(3):
        t = time.perf_counter()
        model.predict_proba(batch)
        best = min(best, time.perf_counter() - t)
    return float(best / len(batch) * 1000 * 1000)


def _safe_eval(classes, y, proba, mask):
    y, proba = y[mask], proba[mask]
    yb = y != NORMAL_LABEL
    if len(y) == 0 or yb.all() or (~yb).all():
        return None
    return M.evaluate(classes, y, proba, threshold=DEFAULT_THRESHOLD)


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
    ap.add_argument("--hidden", default="256,128,64", help="comma-separated hidden layer sizes")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5, help="early-stopping patience (epochs)")
    ap.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for PyTorch (default: torch's choice)")
    ap.add_argument("--max-train-rows", type=int, default=None, help="subsample the training set (speed)")
    ap.add_argument("--quick", action="store_true", help="tiny network, 3 epochs: smoke test")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    if args.threads:
        torch.set_num_threads(args.threads)
    hidden = [int(h) for h in args.hidden.split(",") if h.strip()]
    max_epochs, patience = args.max_epochs, args.patience
    if args.quick:
        hidden, max_epochs, patience = [64, 32], min(max_epochs, 3), min(patience, 2)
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
    y_train = train_clean["attack_cat"].to_numpy().astype(str)
    X_test, _ = validate_and_prepare(test_raw, schema)
    y_test = test_raw["attack_cat"].to_numpy().astype(str)
    print(f"      train {len(train_clean)} rows after removing {n_dropped} duplicates, test {len(test_raw)} rows")

    stratify = y_train if pd.Series(y_train).value_counts().min() >= 2 else None
    idx_fit, idx_val = train_test_split(
        np.arange(len(X_train)), test_size=args.val_size, stratify=stratify, random_state=args.seed)
    X_fit, y_fit = X_train.iloc[idx_fit], y_train[idx_fit]
    X_val, y_val = X_train.iloc[idx_val], y_train[idx_val]

    def new_model() -> TorchMLP:
        return TorchMLP(schema, hidden, args.dropout, args.lr, args.weight_decay, args.batch_size,
                        max_epochs, patience, args.class_weight, args.seed)

    print(f"[2/5] Fitting on the fit split with early stopping (hidden {hidden}, up to {max_epochs} epochs)")
    t0 = time.perf_counter()
    model_fit = new_model().fit(X_fit, y_fit, X_val, y_val)
    print(f"      stopped after {len(model_fit.curve)} epochs, best epoch {model_fit.best_epoch} "
          f"({time.perf_counter() - t0:.1f}s)")
    val_proba = model_fit.predict_proba(X_val)
    val_eval = M.evaluate(model_fit.classes_, y_val, val_proba, threshold=DEFAULT_THRESHOLD)
    p_val = 1.0 - val_proba[:, list(model_fit.classes_).index(NORMAL_LABEL)]
    sweep = M.threshold_sweep(y_val != NORMAL_LABEL, p_val)
    print(f"      validation: macro-F1 {val_eval['multiclass']['macro_f1']:.3f} | "
          f"recall {val_eval['binary']['recall']:.3f} FPR {val_eval['binary']['fpr']:.3f}")

    print(f"[3/5] Refitting on the full de-duplicated training set for {model_fit.best_epoch} epochs; "
          "scoring the official test file once")
    t0 = time.perf_counter()
    model = new_model().fit(X_train, y_train, fixed_epochs=model_fit.best_epoch)
    fit_seconds = time.perf_counter() - t0
    proba = model.predict_proba(X_test)
    test_eval = M.evaluate(model.classes_, y_test, proba, threshold=DEFAULT_THRESHOLD)
    unseen_eval = _safe_eval(model.classes_, y_test, proba, ~test_in_train)
    latency = _latency_ms_per_1000(model, X_test)
    b, mc = test_eval["binary"], test_eval["multiclass"]
    print(f"      test: macro-F1 {mc['macro_f1']:.3f} | recall {b['recall']:.3f} precision {b['precision']:.3f} "
          f"FPR {b['fpr']:.3f} FN {b['fn']} FP {b['fp']} PR-AUC {b['pr_auc']:.3f} | fit {fit_seconds:.1f}s")

    print("[4/5] Saving the model and reports (the supervised app model and metrics.json are not touched)")
    model_dir, reports_dir = Path(args.model_dir), Path(args.reports_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model_name": "MLP (PyTorch)",
        "dataset_name": "UNSW-NB15" + (" (SYNTHETIC test data)" if is_synthetic else ""),
        "dataset_url": D.DATASET_URL,
        "is_synthetic": is_synthetic,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_rows": int(len(train_clean)),
        "test_rows": int(len(test_raw)),
        "seed": args.seed,
        "class_weight": args.class_weight,
        "hidden_layers": hidden,
        "dropout": args.dropout, "lr": args.lr, "weight_decay": args.weight_decay,
        "batch_size": args.batch_size, "epochs_used": model_fit.best_epoch,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    artifact = {
        "model": model.to_artifact(), "schema": schema.to_dict(),
        "default_threshold": DEFAULT_THRESHOLD, "metadata": metadata,
    }
    model_path = model_dir / ARTIFACT_FILE
    joblib.dump(artifact, model_path, compress=3)

    n_params = int(sum(p.numel() for p in model.net.parameters()))
    results = {
        "created_at": metadata["trained_at"],
        "is_synthetic": is_synthetic,
        "model": MODEL_NAME,
        "role": "deep learning",
        "decision_threshold": DEFAULT_THRESHOLD,
        "protocol": (
            "Official train file -> de-duplicated -> 80/20 fit/validation split (same seed as train.py). Early "
            "stopping on validation loss; then refitted from scratch on the full de-duplicated training set for the "
            "same number of epochs and scored once on the official test file. Multi-class metrics use the arg-max "
            "class; binary metrics (Normal vs Attack) use P(attack) = 1 - P(Normal) >= threshold. "
            "Nothing is tuned on the test file."
        ),
        "n_parameters": n_params,
        "epochs_run_fit_model": len(model_fit.curve),
        "best_epoch": model_fit.best_epoch,
        "validation": val_eval,
        "test": test_eval,
        "test_excluding_rows_seen_in_train": unseen_eval,
        "test_excluding_rows_seen_in_train_n": int((~test_in_train).sum()),
        "threshold_sweep_validation": sweep,
        "fit_seconds": fit_seconds,
        "latency_ms_per_1000_flows": latency,
        "model_size_mb": model_path.stat().st_size / 1024 / 1024,
        "metadata": metadata,
        "limitations": [
            "UNSW-NB15 is lab-generated 2015 traffic with synthetic attacks; scores do not predict real-world performance.",
            "Rare classes (e.g. Worms, Shellcode) have very few examples: their per-class scores are unstable.",
            "Neural-network results vary with the random seed; report several seeds before claiming a difference.",
            "No SHAP explanation is provided for this model (the Random Forest is the explained model in the app).",
        ],
    }
    (reports_dir / METRICS_JSON).write_text(json.dumps(results, indent=2, default=_json_default))
    pd.DataFrame(model_fit.curve).to_csv(reports_dir / "mlp_training_curve.csv", index=False)
    pd.DataFrame(sweep).to_csv(reports_dir / "mlp_threshold_sweep.csv", index=False)
    pd.DataFrame(mc["per_class"]).T.to_csv(reports_dir / "mlp_per_class.csv", index_label="class")
    cm = mc["confusion_matrix"]
    pd.DataFrame(cm["matrix"], index=[f"true_{lab}" for lab in cm["labels"]],
                 columns=[f"pred_{lab}" for lab in cm["labels"]]).to_csv(reports_dir / "mlp_confusion_matrix.csv")
    pd.DataFrame([{
        "model": MODEL_NAME, "role": "deep learning",
        "macro_f1": mc["macro_f1"], "weighted_f1": mc["weighted_f1"], "accuracy": mc["accuracy"],
        "binary_precision": b["precision"], "binary_recall": b["recall"], "binary_f1": b["f1"],
        "binary_fpr": b["fpr"], "binary_fnr": b["fnr"], "false_negatives": b["fn"], "false_positives": b["fp"],
        "pr_auc": b["pr_auc"],
        "recall_on_unseen_rows": unseen_eval["binary"]["recall"] if unseen_eval else None,
        "fpr_on_unseen_rows": unseen_eval["binary"]["fpr"] if unseen_eval else None,
        "latency_ms_per_1000": latency, "fit_seconds": fit_seconds,
    }]).to_csv(reports_dir / "mlp_comparison_row.csv", index=False)

    print("[5/5] Per-class results on the official test set")
    per_class = pd.DataFrame(mc["per_class"]).T[["precision", "recall", "f1", "support"]]
    print(per_class.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"Done in {time.perf_counter() - t_start:.1f}s ({n_params} parameters). "
          f"Model: {model_path}  Reports: {reports_dir}/mlp_*")
    return results


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
