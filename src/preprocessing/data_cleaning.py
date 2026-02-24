"""
data_cleaning.py
Handles missing values, duplicates, outliers, and type encoding.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded {len(df)} rows, {df.shape[1]} columns")
    return df


def drop_missing(df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Drop columns where missing values exceed threshold, then drop remaining NaN rows."""
    col_thresh = int(threshold * len(df))
    df = df.dropna(axis=1, thresh=col_thresh)
    df = df.dropna(axis=0)
    print(f"[INFO] After dropping missing: {df.shape}")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    print(f"[INFO] Removed {before - len(df)} duplicate rows")
    return df


def cap_outliers(df: pd.DataFrame, column: str, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.DataFrame:
    """Winsorize a numeric column at given quantiles."""
    lower = df[column].quantile(lower_q)
    upper = df[column].quantile(upper_q)
    df[column] = df[column].clip(lower, upper)
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode all object columns."""
    le = LabelEncoder()
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))
        print(f"[INFO] Encoded column: {col}")
    return df


def clean_pipeline(filepath: str) -> pd.DataFrame:
    df = load_data(filepath)
    df = drop_missing(df)
    df = remove_duplicates(df)
    df = cap_outliers(df, "claim_amount")
    df = encode_categoricals(df)
    return df


if __name__ == "__main__":
    df = clean_pipeline("../../data/synthetic_claims.csv")
    print(df.head())
    print(df.dtypes)
