"""
feature_engineering.py
Creates domain-relevant features for healthcare claims analysis.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def create_cost_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive cost-related features."""
    df["cost_per_day"] = df["claim_amount"] / (df["hospital_days"] + 1)
    df["cost_per_previous_claim"] = df["claim_amount"] / (df["num_previous_claims"] + 1)
    df["high_cost_flag"] = (df["claim_amount"] > df["claim_amount"].median()).astype(int)
    return df


def create_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive patient risk features."""
    df["age_group"] = pd.cut(
        df["patient_age"],
        bins=[0, 30, 50, 65, 120],
        labels=[0, 1, 2, 3]
    ).astype(int)
    df["frequent_claimer"] = (df["num_previous_claims"] > df["num_previous_claims"].quantile(0.75)).astype(int)
    return df


def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Interaction terms that may capture unnecessary claim patterns."""
    df["age_x_cost"] = df["patient_age"] * df["claim_amount"]
    df["days_x_cost"] = df["hospital_days"] * df["claim_amount"]
    return df


def scale_features(X: pd.DataFrame) -> pd.DataFrame:
    """Standardise numeric columns."""
    scaler = StandardScaler()
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    X[numeric_cols] = scaler.fit_transform(X[numeric_cols])
    return X, scaler


def feature_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    df = create_cost_features(df)
    df = create_risk_features(df)
    df = create_interaction_features(df)
    print(f"[INFO] Features after engineering: {df.shape[1]} columns")
    return df


if __name__ == "__main__":
    import sys
    sys.path.append("../")
    from preprocessing.data_cleaning import clean_pipeline

    df = clean_pipeline("../../data/synthetic_claims.csv")
    df = feature_pipeline(df)
    print(df.columns.tolist())
