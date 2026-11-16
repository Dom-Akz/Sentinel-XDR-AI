"""Pure data-wrangling helpers for the dashboard (no Streamlit, easy to test).

The API returns, for every flow, P(attack) and the most likely attack class. The Normal/Attack
decision is re-derived here from the threshold chosen in the sidebar, so moving the slider
updates every number instantly without calling the API again.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

NORMAL = "Normal"
ATTACK = "Attack"
CONTEXT_COLUMNS = ["id", "proto", "service", "state", "dur", "spkts", "dpkts", "sbytes", "dbytes", "sttl"]
LABEL_COLUMNS = ["attack_cat", "label"]
EXPORT_PREFIX = "ids_"

_CANONICAL = {
    "normal": "Normal", "generic": "Generic", "exploits": "Exploits", "fuzzers": "Fuzzers", "dos": "DoS",
    "reconnaissance": "Reconnaissance", "analysis": "Analysis", "backdoor": "Backdoor",
    "backdoors": "Backdoor", "shellcode": "Shellcode", "worms": "Worms",
}


def normalize_labels(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip()
    mapped = s.str.lower().map(_CANONICAL)
    return mapped.where(mapped.notna(), s).fillna(NORMAL).replace("", NORMAL).astype(object)


def apply_threshold(frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Add prediction / attack_type / predicted_label / confidence for a given threshold."""
    out = frame.copy()
    is_attack = out["attack_probability"].to_numpy() >= threshold
    out["prediction"] = np.where(is_attack, ATTACK, NORMAL)
    out["attack_type"] = np.where(is_attack, out["most_likely_attack"], "")
    out["predicted_label"] = np.where(is_attack, out["most_likely_attack"], NORMAL)
    p = out["attack_probability"].to_numpy()
    out["confidence"] = np.where(is_attack, p, 1.0 - p)
    return out


def ground_truth(source: pd.DataFrame) -> pd.DataFrame | None:
    """True labels found in the uploaded file, if any: true_label (type) and/or true_attack (bool)."""
    cols = {c.lower(): c for c in source.columns}
    gt = pd.DataFrame(index=range(len(source)))
    if "attack_cat" in cols:
        lab = normalize_labels(source[cols["attack_cat"]].reset_index(drop=True))
        gt["true_label"] = lab
        gt["true_attack"] = lab != NORMAL
    elif "label" in cols:
        num = pd.to_numeric(source[cols["label"]].reset_index(drop=True), errors="coerce")
        if num.notna().all():
            gt["true_attack"] = num != 0
    return gt if "true_attack" in gt else None


def build_frame(response: dict[str, Any], source: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """One row per flow: API scores + decision at `threshold` + context columns + ground truth."""
    res = pd.DataFrame(response["results"])
    frame = pd.DataFrame({
        "flow_index": res["index"].astype(int),
        "attack_probability": res["attack_probability"].astype(float),
        "most_likely_attack": res["most_likely_attack"].astype(str),
        "type_probability": res["type_probability"].astype(float),
    })
    src = source.reset_index(drop=True)
    for c in CONTEXT_COLUMNS:
        if c in src.columns:
            frame[c] = src[c].to_numpy()
    gt = ground_truth(src)
    if gt is not None:
        for c in gt.columns:
            frame[c] = gt[c].to_numpy()
    return apply_threshold(frame, threshold)


def _rates(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    def d(a, b):
        return float(a / b) if b else 0.0
    return {
        "accuracy": d(tp + tn, tp + fp + fn + tn),
        "precision": d(tp, tp + fp),
        "recall": d(tp, tp + fn),
        "f1": d(2 * tp, 2 * tp + fp + fn),
        "fpr": d(fp, fp + tn),
        "fnr": d(fn, fn + tp),
    }


def evaluate(frame: pd.DataFrame) -> dict[str, Any] | None:
    """Compare predictions with the labels contained in the uploaded file (None if there are none)."""
    if "true_attack" not in frame:
        return None
    y = frame["true_attack"].to_numpy(bool)
    pred = (frame["prediction"] == ATTACK).to_numpy()
    tp, tn = int((y & pred).sum()), int((~y & ~pred).sum())
    fp, fn = int((~y & pred).sum()), int((y & ~pred).sum())
    out: dict[str, Any] = {"n": int(len(y)), "tp": tp, "tn": tn, "fp": fp, "fn": fn, **_rates(tp, fp, fn, tn),
                           "binary_matrix": [[tn, fp], [fn, tp]], "multiclass": None}
    if "true_label" in frame:
        true, pr = frame["true_label"].astype(str), frame["predicted_label"].astype(str)
        labels = sorted(set(true) | set(pr), key=lambda c: (c != NORMAL, c))
        p, r, f, s = precision_recall_fscore_support(true, pr, labels=labels, zero_division=0)
        out["multiclass"] = {
            "labels": labels,
            "matrix": confusion_matrix(true, pr, labels=labels).tolist(),
            "per_class": pd.DataFrame({"class": labels, "precision": p, "recall": r, "f1": f, "support": s}),
            "accuracy": float((true == pr).mean()),
        }
    return out


def export_frame(frame: pd.DataFrame, source: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """The uploaded table plus the IDS columns, ready to download as CSV."""
    out = source.reset_index(drop=True).copy()
    out.insert(0, "flow_index", frame["flow_index"].to_numpy())
    out[EXPORT_PREFIX + "prediction"] = frame["prediction"].to_numpy()
    out[EXPORT_PREFIX + "attack_type"] = frame["attack_type"].to_numpy()
    out[EXPORT_PREFIX + "confidence"] = frame["confidence"].round(4).to_numpy()
    out[EXPORT_PREFIX + "attack_probability"] = frame["attack_probability"].round(4).to_numpy()
    out[EXPORT_PREFIX + "threshold"] = threshold
    return out
