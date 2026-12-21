"""Evaluation: ranking, calibration, cost, fairness slices, failure analysis."""
import numpy as np, pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
def metrics(y, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    # Expected calibration error, 10 equal-width bins
    ece = 0.0
    for lo in np.linspace(0, 0.9, 10):
        m = (proba >= lo) & (proba < lo + 0.1)
        if m.sum(): ece += m.mean() * abs(y[m].mean() - proba[m].mean())
    return {"n": int(len(y)), "positives": int(y.sum()), "prevalence": float(y.mean()),
      "pr_auc": float(average_precision_score(y, proba)), "roc_auc": float(roc_auc_score(y, proba)),
      "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred)),
      "f1": float(f1_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
      "brier": float(brier_score_loss(y, proba)), "ece": float(ece),
      "confusion": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}}
def fairness_slices(df, y, proba, threshold):
    pred = (proba >= threshold).astype(int); rows = []
    groups = {"Gender": df["Gender"], "MaritalStatus": df["MaritalStatus"],
              "AgeBand": pd.cut(df["Age"], [0, 29, 39, 49, 120], labels=["<30", "30-39", "40-49", "50+"])}
    for name, series in groups.items():
        for value, idx in pd.Series(series).groupby(series, observed=True).groups.items():
            i = np.array(sorted(idx)); yy, pp = y[i], pred[i]
            rows.append({"attribute": name, "group": str(value), "n": int(len(i)),
              "prevalence": float(yy.mean()), "selection_rate": float(pp.mean()),
              "tpr": float(pp[yy == 1].mean()) if (yy == 1).any() else None,
              "fpr": float(pp[yy == 0].mean()) if (yy == 0).any() else None,
              "precision": float(yy[pp == 1].mean()) if (pp == 1).any() else None})
    return rows
def bootstrap_pr_auc_diff(y, p_a, p_b, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed); diffs = []
    y = np.asarray(y)
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() in (0, len(y)): continue
        diffs.append(average_precision_score(y[i], p_a[i]) - average_precision_score(y[i], p_b[i]))
    return {"mean_diff": float(np.mean(diffs)), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
