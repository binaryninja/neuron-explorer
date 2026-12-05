#!/usr/bin/env python3
"""Fit the Appendix D classifiers from a pinned, labeled checkpoint-feature roster.

Input JSONL: {"id": "checkpoint@revision", "edited": false,
              "features": {"gate_up_alignment": ..., ...}}.
No model or dataset is downloaded. A checkpoint identifier may occur only once.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["gate_up_alignment", "token_alignment", "write_magnitude", "three_projection_sum", "rank_agreement"]


def fit_roster(rows):
    rows = sorted(rows, key=lambda r: r["id"])
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate checkpoint identifiers")
    if any(type(r.get("edited")) is not bool for r in rows):
        raise ValueError("Every checkpoint needs edited: true/false")
    x = np.array([[r["features"][f] for f in FEATURES] for r in rows], dtype=float)
    y = np.array([r["edited"] for r in rows], dtype=int)
    if not np.isfinite(x).all() or min(np.bincount(y, minlength=2)) < 2:
        raise ValueError("Finite features and at least two independent checkpoints per class are required")
    train, test = train_test_split(np.arange(len(rows)), test_size=.3, random_state=0, stratify=y)
    groups = {f: [f] for f in FEATURES}
    groups.update(construction=FEATURES[:3], llm=FEATURES[3:], all=FEATURES)
    scores = {}
    for name, features in groups.items():
        columns = [FEATURES.index(f) for f in features]
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000, random_state=0))
        model.fit(x[train][:, columns], y[train])
        probability = model.predict_proba(x[test][:, columns])[:, 1]
        tn, fp, fn, tp = confusion_matrix(y[test], probability >= .5, labels=[0, 1]).ravel()
        scaler, classifier = model.steps[0][1], model.steps[1][1]
        scores[name] = {"features": features, "auroc": float(roc_auc_score(y[test], probability)),
                        "tpr": float(tp/(tp+fn)), "fpr": float(fp/(fp+tn)),
                        "counts": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
                        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                        "coefficients": classifier.coef_[0].tolist(), "intercept": float(classifier.intercept_[0])}
    return {"train_ids": [rows[i]["id"] for i in train], "test_ids": [rows[i]["id"] for i in test],
            "threshold": .5, "seed": 0, "results": scores}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roster", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.roster.read_text().splitlines() if line.strip()]
    report = fit_roster(rows)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report["results"]["all"], indent=2))


if __name__ == "__main__":
    main()
