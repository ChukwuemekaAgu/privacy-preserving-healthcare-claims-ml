"""
metrics.py
Evaluation metrics for healthcare claims — beyond simple accuracy.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)
from pathlib import Path


def full_report(model_name: str, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray = None) -> dict:
    """Print and return a full classification report."""
    results = {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    if y_prob is not None:
        results["roc_auc"] = roc_auc_score(y_true, y_prob)

    print(f"\n{'='*50}")
    print(f"  Model: {model_name}")
    print(f"{'='*50}")
    for k, v in results.items():
        if k != "model":
            print(f"  {k:15s}: {v:.4f}")
    print()
    print(classification_report(y_true, y_pred, target_names=["Necessary", "Unnecessary"]))

    return results


def plot_confusion_matrix(model_name: str, y_true: np.ndarray, y_pred: np.ndarray, save_dir: str = "../../results/figures/") -> None:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Necessary", "Unnecessary"])
    disp.plot(ax=ax, colorbar=False)
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    path = f"{save_dir}/cm_{model_name}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[INFO] Confusion matrix saved → {path}")


def plot_roc_curves(models_results: list, save_dir: str = "../../results/figures/") -> None:
    """
    models_results: list of dicts with keys: name, y_true, y_prob
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))

    for entry in models_results:
        RocCurveDisplay.from_predictions(
            entry["y_true"], entry["y_prob"],
            name=entry["name"], ax=ax
        )

    ax.set_title("ROC Curves — All Models")
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.legend()
    plt.tight_layout()
    path = f"{save_dir}/roc_curves.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[INFO] ROC curves saved → {path}")


def summarise_results(all_results: list, save_dir: str = "../../results/tables/") -> pd.DataFrame:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_results)
    df = df.sort_values("f1", ascending=False).reset_index(drop=True)
    path = f"{save_dir}/model_comparison.csv"
    df.to_csv(path, index=False)
    print(f"\n[INFO] Results table saved → {path}")
    print(df.to_string(index=False))
    return df
