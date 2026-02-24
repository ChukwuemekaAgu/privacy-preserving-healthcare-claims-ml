"""
cost_sensitive_loss.py
Custom cost-sensitive evaluation for healthcare claims.

In healthcare claims:
- False Negative (missed unnecessary claim) = HIGH COST  → we want to minimise these
- False Positive (flagging necessary claim) = MEDIUM COST → some admin overhead
This module computes the business cost of each model's predictions.
"""
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight


COST_MATRIX = {
    "true_positive": 0,       # Correctly flagged unnecessary claim — money saved
    "true_negative": 0,       # Correctly approved valid claim — no cost
    "false_positive": 5_000,  # Wrongly flagged valid claim — admin/appeal cost
    "false_negative": 50_000, # Missed unnecessary claim — full payout cost
}


def compute_business_cost(y_true: np.ndarray, y_pred: np.ndarray, cost_matrix: dict = None) -> float:
    """
    Compute total business cost of predictions using a cost matrix.
    Returns total cost and savings compared to no model.
    """
    if cost_matrix is None:
        cost_matrix = COST_MATRIX

    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    total_cost = (
        tp * cost_matrix["true_positive"] +
        tn * cost_matrix["true_negative"] +
        fp * cost_matrix["false_positive"] +
        fn * cost_matrix["false_negative"]
    )

    # Cost without any model (approve everything → all unnecessary claims paid out)
    baseline_cost = np.sum(y_true == 1) * cost_matrix["false_negative"]
    savings = baseline_cost - total_cost
    savings_pct = (savings / baseline_cost * 100) if baseline_cost > 0 else 0

    print(f"\n{'='*45}")
    print(f"  Cost-Sensitive Analysis")
    print(f"{'='*45}")
    print(f"  TP: {tp}  TN: {tn}  FP: {fp}  FN: {fn}")
    print(f"  Total Model Cost:    {total_cost:,.0f}")
    print(f"  Baseline Cost:       {baseline_cost:,.0f}")
    print(f"  Savings:             {savings:,.0f}")
    print(f"  Cost Reduction:      {savings_pct:.1f}%")
    print(f"{'='*45}\n")

    return {
        "total_cost": total_cost,
        "baseline_cost": baseline_cost,
        "savings": savings,
        "savings_pct": savings_pct,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)
    }


def get_class_weights(y: np.ndarray) -> dict:
    """Compute balanced class weights for imbalanced claims data."""
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    weight_dict = {cls: w for cls, w in zip(classes, weights)}
    print(f"[INFO] Class weights: {weight_dict}")
    return weight_dict


def cost_sensitive_threshold(y_prob: np.ndarray, y_true: np.ndarray, cost_matrix: dict = None) -> float:
    """
    Find the optimal classification threshold that minimises business cost.
    """
    if cost_matrix is None:
        cost_matrix = COST_MATRIX

    thresholds = np.linspace(0.1, 0.9, 81)
    best_thresh = 0.5
    best_cost = float("inf")

    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        result = compute_business_cost(y_true, y_pred, cost_matrix)
        if result["total_cost"] < best_cost:
            best_cost = result["total_cost"]
            best_thresh = thresh

    print(f"[INFO] Optimal threshold: {best_thresh:.2f} → Cost: {best_cost:,.0f}")
    return best_thresh
