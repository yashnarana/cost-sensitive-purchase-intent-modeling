from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from .config import COST, FIGURES_DIR

def net_benefit_from_confusion(tn: int, fp: int, fn: int, tp: int) -> float:
    """
    Policy: intervene (chat) when predicted NO.
    Positive class = purchase (Revenue=1).

    Confusion matrix mapping (y_true rows, y_pred cols):
      tn: true NO predicted NO -> chat triggers -> expected uplift + cost
      fp: true NO predicted YES -> no chat -> no sale
      fn: true YES predicted NO -> chat triggers unnecessarily but sale still happens
      tp: true YES predicted YES -> no chat, sale happens

    Assumptions:
      - True NO with intervention: expected profit = uplift_prob * sale_profit - intervention_cost
      - True YES with intervention (FN): profit = sale_profit - intervention_cost
      - True YES without intervention (TP): profit = sale_profit
      - True NO without intervention (FP): profit = 0
    """
    profit_tn = COST.uplift_prob * COST.sale_profit - COST.intervention_cost  # e.g., 0.2*1000 - 50 = 150
    profit_fp = 0.0
    profit_fn = COST.sale_profit - COST.intervention_cost                    # 950
    profit_tp = COST.sale_profit                                             # 1000
    return tn * profit_tn + fp * profit_fp + fn * profit_fn + tp * profit_tp

def net_benefit(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return net_benefit_from_confusion(tn, fp, fn, tp)

def sweep_thresholds(y_true: np.ndarray, y_proba: np.ndarray, model_name: str) -> tuple[float, float]:
    """
    Try thresholds 0..1 and choose threshold maximizing net benefit.
    """
    thresholds = np.linspace(0.0, 1.0, 201)
    benefits = []
    for th in thresholds:
        y_pred = (y_proba >= th).astype(int)
        benefits.append(net_benefit(y_true, y_pred))

    benefits = np.array(benefits)
    best_idx = int(np.argmax(benefits))
    best_th = float(thresholds[best_idx])
    best_val = float(benefits[best_idx])

    # Plot
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.plot(thresholds, benefits)
    plt.xlabel("Threshold (predict purchase if proba >= threshold)")
    plt.ylabel("Total Net Benefit (test set)")
    plt.title(f"Threshold vs Net Benefit: {model_name}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"threshold_vs_net_benefit_{model_name}.png", dpi=200)
    plt.close()

    return best_th, best_val