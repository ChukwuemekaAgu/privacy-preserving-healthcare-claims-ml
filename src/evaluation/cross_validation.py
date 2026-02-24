"""
cross_validation.py
Stratified K-Fold cross-validation for imbalanced healthcare claims data.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, f1_score, roc_auc_score


def run_cross_validation(model, X: np.ndarray, y: np.ndarray, n_splits: int = 5) -> dict:
    """
    Run stratified k-fold cross-validation.
    Stratified ensures each fold has the same class ratio — critical for imbalanced data.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(f1_score, pos_label=1, zero_division=0),
        "recall": "recall",
        "f1": make_scorer(f1_score, pos_label=1, zero_division=0),
        "roc_auc": "roc_auc",
    }

    results = cross_validate(
        model, X, y,
        cv=skf,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1
    )

    print(f"\n{'='*50}")
    print(f"  Cross-Validation Results ({n_splits}-Fold Stratified)")
    print(f"{'='*50}")
    for metric in ["test_accuracy", "test_f1", "test_roc_auc"]:
        scores = results[metric]
        print(f"  {metric:20s}: {scores.mean():.4f} ± {scores.std():.4f}")

    return results


def compare_cv_results(models: dict, X: np.ndarray, y: np.ndarray, n_splits: int = 5) -> pd.DataFrame:
    """Run CV for all models and return a comparison DataFrame."""
    rows = []
    for name, model in models.items():
        print(f"\n[INFO] Cross-validating: {name}")
        results = run_cross_validation(model, X, y, n_splits)
        rows.append({
            "model": name,
            "cv_accuracy": results["test_accuracy"].mean(),
            "cv_f1": results["test_f1"].mean(),
            "cv_roc_auc": results["test_roc_auc"].mean(),
            "cv_f1_std": results["test_f1"].std(),
        })

    df = pd.DataFrame(rows).sort_values("cv_f1", ascending=False)
    print("\n[INFO] CV Comparison:")
    print(df.to_string(index=False))
    return df
