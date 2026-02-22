from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from imblearn.under_sampling import RandomUnderSampler

from .config import RANDOM_SEED, TEST_SIZE
from .data_load import load_data
from .preprocessing import preprocess_fit_transform
from .models import build_knn, build_random_forest, build_decision_tree
from .evaluate import compute_metrics, plot_roc_curves, save_results, ensure_dirs
from .cost_model import sweep_thresholds

def train_and_eval(model_bundle, X_train, y_train, X_test, y_test):
    model = model_bundle.model

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # Some models/pipelines may not support predict_proba; handle gracefully
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        # fallback: use predictions as probabilities (not ideal)
        y_proba = y_pred.astype(float)

    metrics = compute_metrics(y_test, y_pred, y_proba)

    # ROC curve points
    from sklearn.metrics import roc_curve, roc_auc_score
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = metrics["roc_auc"]

    # Threshold sweep for net benefit
    best_th, best_val = sweep_thresholds(y_test.to_numpy(), y_proba, model_bundle.name)
    metrics["best_threshold_by_net_benefit"] = best_th
    metrics["best_net_benefit_at_threshold"] = best_val

    return metrics, (model_bundle.name, fpr, tpr, auc), {
        "model": model_bundle.name,
        "tn": metrics["tn"], "fp": metrics["fp"], "fn": metrics["fn"], "tp": metrics["tp"]
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["knn", "rf", "dt", "all"], default="all")
    args = parser.parse_args()

    ensure_dirs()

    df = load_data()
    X, y, _artifacts = preprocess_fit_transform(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    # Undersample training only (matching your approach)
    rus = RandomUnderSampler(random_state=RANDOM_SEED)
    X_train_res, y_train_res = rus.fit_resample(X_train, y_train)

    bundles = []
    if args.model in ("knn", "all"):
        bundles.append(build_knn(n_neighbors=45, use_pca=True))
    if args.model in ("rf", "all"):
        bundles.append(build_random_forest(n_estimators=600, max_depth=10, max_features=0.5, random_state=RANDOM_SEED))
    if args.model in ("dt", "all"):
        bundles.append(build_decision_tree(max_depth=4, random_state=RANDOM_SEED))

    metrics_by_model = {}
    roc_items = []
    confusion_rows = []

    for bundle in bundles:
        metrics, roc_item, cm_row = train_and_eval(bundle, X_train_res, y_train_res, X_test, y_test)
        metrics_by_model[bundle.name] = metrics
        roc_items.append(roc_item)
        confusion_rows.append(cm_row)

    plot_roc_curves(roc_items)
    save_results(metrics_by_model, confusion_rows)

    # Print short summary
    for name, m in metrics_by_model.items():
        print(f"\n=== {name} ===")
        print(f"ROC AUC: {m['roc_auc']:.4f} | TPR: {m['tpr']:.2f} | FPR: {m['fpr']:.2f}")
        print(f"Best threshold (net benefit): {m['best_threshold_by_net_benefit']:.2f}")
        print(f"Best net benefit (test): {m['best_net_benefit_at_threshold']:.0f}")

if __name__ == "__main__":
    main()