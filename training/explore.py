"""Exploratory statistics of the TRAINING file, for the dashboard's "Explore the data" tab.

    python -m training.explore                      # official training file in data/raw/
    python -m training.explore --train path/to/file.csv --reports-dir reports

Only the official TRAINING file is read: the test file is not touched, so these statistics cannot leak
anything about the test set. The result is one JSON file (reports/exploration.json) that the tab
(frontend/exploration.py) displays; the dashboard never has to load the 175k-row CSV itself.

What is computed
    overview            rows, features, missing values, duplicates, conflicting labels, attack share
    class_counts        per class, before and after removing duplicates (the imbalance)
    categorical         proto / service / state: most frequent values and their attack share
    numeric_summary     mean, spread, percentiles, share of zeros, skew, Normal-vs-Attack medians
    histograms          per numeric feature, Normal vs Attack, on a signed-log scale (heavy tails)
    feature_ranking     single-feature ROC-AUC for "attack or not" (how informative each feature is alone)
    high_correlations   feature pairs that carry almost the same information
    class_profile       median of every feature per attack class

A feature that ranks high is informative on its own, not necessarily causal. This is a description of
a lab dataset, not of real traffic.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from backend.preprocessing import NORMAL_LABEL, build_schema
from training import data as D

EXPLORATION_FILE = "exploration.json"
N_BINS = 30
TOP_VALUES = 15
CORR_THRESHOLD = 0.9


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def _inverse_signed_log1p(t):
    return np.sign(t) * np.expm1(np.abs(t))


def _histogram(values: pd.Series, is_attack: np.ndarray) -> dict:
    """Normal-vs-Attack counts on a signed-log scale; the extreme 0.5% on each side are folded into the end bins."""
    t = signed_log1p(values.to_numpy(dtype=float))
    lo, hi = np.quantile(t, [0.005, 0.995])
    if not hi > lo:
        lo, hi = float(t.min()), float(t.max())
    if not hi > lo:
        return {"edges": [float(_inverse_signed_log1p(lo))] * 2, "normal": [int((~is_attack).sum())],
                "attack": [int(is_attack.sum())], "folded_low": 0, "folded_high": 0, "constant": True}
    edges_t = np.linspace(lo, hi, N_BINS + 1)
    clipped = np.clip(t, lo, hi)
    normal, _ = np.histogram(clipped[~is_attack], bins=edges_t)
    attack, _ = np.histogram(clipped[is_attack], bins=edges_t)
    return {
        "edges": _inverse_signed_log1p(edges_t).tolist(),
        "normal": normal.tolist(), "attack": attack.tolist(),
        "folded_low": int((t < lo).sum()), "folded_high": int((t > hi).sum()), "constant": False,
    }


def explore(train: pd.DataFrame, source: str = "") -> dict:
    schema = build_schema(train)
    feats, numeric, categorical = schema.features, schema.numeric_features, schema.categorical_features
    is_attack = (train["attack_cat"] != NORMAL_LABEL).to_numpy()
    _, n_dropped = D.drop_duplicates(train, schema)

    feat_hash = D.feature_hash(train, feats)
    conflicts = int((pd.DataFrame({"h": feat_hash, "y": train["attack_cat"]}).groupby("h")["y"].nunique() > 1).sum())

    overview = {
        "rows": int(len(train)), "columns": int(train.shape[1]), "n_features": len(feats),
        "numeric_features": len(numeric), "categorical_features": categorical,
        "normal_rows": int((~is_attack).sum()), "attack_rows": int(is_attack.sum()),
        "attack_share": float(is_attack.mean()),
        "missing_values": int(train[feats].isna().sum().sum()),
        "duplicate_rows_features": int(feat_hash.duplicated().sum()),
        "duplicate_rows_features_and_class": int(n_dropped),
        "rows_after_dedup": int(len(train) - n_dropped),
        "feature_vectors_with_conflicting_labels": conflicts,
    }

    clean, _ = D.drop_duplicates(train, schema)
    class_counts = {
        "raw": train["attack_cat"].value_counts().to_dict(),
        "after_dedup": clean["attack_cat"].value_counts().to_dict(),
    }

    cat_out = {}
    for c in categorical:
        s = train[c].astype("string").fillna("-").str.strip()
        g = pd.DataFrame({"v": s, "a": is_attack}).groupby("v")["a"].agg(["size", "mean"]).sort_values("size", ascending=False)
        cat_out[c] = {
            "n_unique": int(len(g)),
            "top": [{"value": str(v), "flows": int(r["size"]), "attack_share": float(r["mean"])}
                    for v, r in g.head(TOP_VALUES).iterrows()],
        }

    num = train[numeric].astype(float)
    summary = []
    for c in numeric:
        x = num[c]
        q = x.quantile([0.01, 0.5, 0.99])
        summary.append({
            "feature": c, "mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()),
            "p1": float(q.loc[0.01]), "median": float(q.loc[0.5]), "p99": float(q.loc[0.99]), "max": float(x.max()),
            "zero_share": float((x == 0).mean()), "skew": float(x.skew()) if x.nunique() > 1 else 0.0,
            "median_normal": float(x[~is_attack].median()) if (~is_attack).any() else None,
            "median_attack": float(x[is_attack].median()) if is_attack.any() else None,
        })

    histograms = {c: _histogram(num[c], is_attack) for c in numeric}

    ranking = []
    for c in numeric:
        auc = float(roc_auc_score(is_attack, num[c])) if 0 < is_attack.sum() < len(is_attack) else 0.5
        ranking.append({"feature": c, "auc": auc, "separation": max(auc, 1 - auc),
                        "higher_means": "attack" if auc >= 0.5 else "normal"})
    ranking.sort(key=lambda r: r["separation"], reverse=True)

    corr = pd.DataFrame(signed_log1p(num.to_numpy()), columns=numeric).corr().abs()
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iat[i, j]
            if np.isfinite(r) and r >= CORR_THRESHOLD:
                pairs.append({"a": cols[i], "b": cols[j], "abs_pearson": float(r)})
    pairs.sort(key=lambda p: p["abs_pearson"], reverse=True)

    profile = {cls: {c: float(v) for c, v in g[numeric].astype(float).median().items()}
               for cls, g in train.groupby("attack_cat")}

    return {
        "source": source, "scope": "official TRAINING file only (the test file is not read)",
        "overview": overview, "class_counts": class_counts, "categorical": cat_out,
        "numeric_summary": summary, "histograms": histograms,
        "feature_ranking": ranking, "high_correlations": pairs[:40], "class_profile": profile,
        "notes": [
            "Histograms use a signed-log scale because most flow counters are heavy-tailed; the extreme 0.5% on "
            "each side are folded into the first/last bin.",
            "Feature ranking is the ROC-AUC of one feature alone for 'attack or not' (0.5 = useless, 1.0 = perfect "
            "separation in either direction). It shows what the models can exploit, not what causes an attack.",
            "UNSW-NB15 is lab-generated 2015 traffic; patterns here do not describe real networks.",
        ],
    }


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=D.DEFAULT_TRAIN)
    ap.add_argument("--reports-dir", default="reports")
    args = ap.parse_args(argv)
    print(f"Reading {args.train} (training file only)")
    train = D.load_table(args.train)
    result = explore(train, source=str(args.train))
    result["is_synthetic"] = (Path(args.train).parent / "SYNTHETIC.txt").exists()
    out = Path(args.reports_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / EXPLORATION_FILE
    path.write_text(json.dumps(result))
    o = result["overview"]
    print(f"{o['rows']} rows, {o['n_features']} features ({o['numeric_features']} numeric), "
          f"attack share {o['attack_share']:.1%}, {o['duplicate_rows_features_and_class']} duplicate rows, "
          f"{o['feature_vectors_with_conflicting_labels']} conflicting-label vectors")
    print("Most informative single features: "
          + ", ".join(f"{r['feature']} ({r['separation']:.2f})" for r in result["feature_ranking"][:5]))
    print(f"Wrote {path} ({path.stat().st_size / 1024:.0f} KB)")
    return result


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
