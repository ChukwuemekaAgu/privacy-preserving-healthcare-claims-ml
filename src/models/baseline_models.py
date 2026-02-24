"""
baseline_models.py
Logistic Regression, Random Forest, and XGBoost for claims classification.
"""
import pickle
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def get_logistic_regression() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=1.0,
            random_state=42
        ))
    ])


def get_random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )


def get_xgboost() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=10,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42
    )


def get_all_models() -> dict:
    return {
        "logistic_regression": get_logistic_regression(),
        "random_forest": get_random_forest(),
        "xgboost": get_xgboost(),
    }


def save_model(model, name: str, output_dir: str = "../../results/") -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    path = f"{output_dir}/{name}.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"[INFO] Model saved → {path}")


def load_model(name: str, model_dir: str = "../../results/"):
    path = f"{model_dir}/{name}.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)
