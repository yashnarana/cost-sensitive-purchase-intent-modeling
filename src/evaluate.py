from __future__ import annotations

import json
from dataclasses import asdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)

from .config import FIGURES_DIR, RESULTS_DIR

def ensure_dirs():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def compute_metrics(y_true, y_pred, y_proba) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_proba)
    report = classification_report(y_true, y_pred, output_dict=True)
    tn, fp, fn, tp = cm.ravel()
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "roc_auc": float(roc_auc),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "tpr": float(tpr), "fpr": float(fpr),
        "accuracy": float(report["accuracy"]),
        "precision_pos": float(report["1"]["precision"]),
        "recall_pos": float(report["1"]["recall"]),
        "f1_pos": float(report["1"]["f1-score"]),
    }

def plot_roc_curves(roc_items: list[tuple[str, np.ndarray, np.ndarray, float]]):
    plt.figure()
    for name, fpr, tpr, auc in roc_items:
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.grid(True)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_curves.png", dpi=200)
    plt.close()

def save_results(metrics_by_model: dict, confusion_rows: list[dict]):
    ensure_dirs()
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics_by_model, f, indent=2)

    pd.DataFrame(confusion_rows).to_csv(RESULTS_DIR / "confusion_matrices.csv", index=False)