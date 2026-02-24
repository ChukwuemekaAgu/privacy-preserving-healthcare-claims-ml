import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))

from preprocessing.data_cleaning import clean_pipeline
from preprocessing.feature_engineering import feature_pipeline
from models.baseline_models import get_all_models, save_model
from models.neural_network import get_neural_network
from models.cost_sensitive_loss import compute_business_cost, cost_sensitive_threshold
from evaluation.metrics import full_report, plot_confusion_matrix, plot_roc_curves, summarise_results
from evaluation.cross_validation import compare_cv_results

DATA_PATH = Path(__file__).parent.parent / "data" / "synthetic_claims.csv"
RESULTS_DIR = Path(__file__).parent.parent / "results"


def main():
    print("\n" + "="*60)
    print("  Privacy-Preserving Healthcare Claims ML")
    print("  Green Field Health Management Ltd. — Enugu (2023–2024)")
    print("="*60)

    # ── 1. Load & Clean ──────────────────────────────────────────────────────
    print("\n[STEP 1] Loading and cleaning data...")
    df = clean_pipeline(str(DATA_PATH))

    # ── 2. Feature Engineering ───────────────────────────────────────────────
    print("\n[STEP 2] Engineering features...")
    df = feature_pipeline(df)

    TARGET = "unnecessary_claim"
    X = df.drop(columns=[TARGET])
    y = df[TARGET].values

    print(f"[INFO] Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

    # ── 3. Train/Test Split ──────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"[INFO] Train: {len(X_train)} | Test: {len(X_test)}")

    # ── 4. Get Models ────────────────────────────────────────────────────────
    models = get_all_models()
    models["neural_network"] = get_neural_network()

    # ── 5. Cross-Validation ──────────────────────────────────────────────────
    print("\n[STEP 3] Cross-validating all models...")
    cv_df = compare_cv_results(models, X.values, y)

    # ── 6. Train, Evaluate, Save ─────────────────────────────────────────────
    print("\n[STEP 4] Final training and evaluation on held-out test set...")
    all_results = []
    roc_data = []

    for name, model in models.items():
        print(f"\n--- {name} ---")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Probabilities for ROC
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = None

        # Standard metrics
        results = full_report(name, y_test, y_pred, y_prob)
        all_results.append(results)

        # Cost-sensitive analysis (the 15% reduction story)
        compute_business_cost(y_test, y_pred)

        # Optimal threshold
        if y_prob is not None:
            opt_thresh = cost_sensitive_threshold(y_prob, y_test)
            y_pred_opt = (y_prob >= opt_thresh).astype(int)
            print(f"[INFO] Results with optimal threshold ({opt_thresh:.2f}):")
            compute_business_cost(y_test, y_pred_opt)
            roc_data.append({"name": name, "y_true": y_test, "y_prob": y_prob})

        # Plots
        plot_confusion_matrix(name, y_test, y_pred, save_dir=str(RESULTS_DIR / "figures"))

        # Save model
        save_model(model, name, output_dir=str(RESULTS_DIR))

    # ── 7. ROC Curves ────────────────────────────────────────────────────────
    if roc_data:
        plot_roc_curves(roc_data, save_dir=str(RESULTS_DIR / "figures"))

    # ── 8. Summary Table ─────────────────────────────────────────────────────
    print("\n[STEP 5] Saving summary results...")
    summarise_results(all_results, save_dir=str(RESULTS_DIR / "tables"))

    print("\n✅ Training complete. Check results/ for saved models and figures.")


if __name__ == "__main__":
    main()
