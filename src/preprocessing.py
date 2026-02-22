from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from .config import MONTH_ORDER, TARGET_COL, LOG_TRANSFORM_FEATURES, Z_SCORE_CUTOFF
from .features import add_total_features

@dataclass
class PreprocessArtifacts:
    month_encoder: OrdinalEncoder
    scaler: MinMaxScaler
    feature_columns: list[str]

def _log1p_columns(df: pd.DataFrame, cols: list[str], suffix="_log") -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[f"{c}{suffix}"] = np.log1p(df[c])
    return df

def _zscore_filter(df: pd.DataFrame, cols: list[str], cutoff: float = 3.0) -> pd.DataFrame:
    """
    Remove rows where any specified column has |z| > cutoff.
    """
    df = df.copy()
    z = (df[cols] - df[cols].mean()) / df[cols].std(ddof=0)
    mask = (z.abs() <= cutoff).all(axis=1)
    return df.loc[mask].copy()

def preprocess_fit_transform(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, PreprocessArtifacts]:
    """
    Produces model-ready X (numeric + one-hot) and y, and returns fitted artifacts.
    """
    df = df_raw.copy()

    # Add engineered totals
    df = add_total_features(df)

    # Log-transform selected raw numeric columns
    df = _log1p_columns(df, LOG_TRANSFORM_FEATURES, suffix="_log")

    # Outlier removal using z-score on the log-transformed versions
    z_cols = [f"{c}_log" for c in LOG_TRANSFORM_FEATURES if f"{c}_log" in df.columns]
    df = _zscore_filter(df, z_cols, cutoff=Z_SCORE_CUTOFF)

    # Optional: drop columns you decided were not useful
    for drop_col in ["Region", "SpecialDay"]:
        if drop_col in df.columns:
            df = df.drop(columns=drop_col)

    # Encode Month as ordinal (then scale)
    month_encoder = OrdinalEncoder(
        categories=[MONTH_ORDER],
        dtype=float,
        handle_unknown="use_encoded_value",
        unknown_value=np.nan
    )
    if "Month" in df.columns:
        df[["Month"]] = month_encoder.fit_transform(df[["Month"]])

    # One-hot encode nominal columns
    # We’ll use pandas.get_dummies for simplicity + readability
    nominal_cols = [c for c in ["VisitorType", "OperatingSystems", "TrafficType", "Browser"] if c in df.columns]
    df = pd.get_dummies(df, columns=nominal_cols, dtype=float, drop_first=False)

    # Select final numeric features
    # Keep key log features + engineered log totals + month + weekend + one-hot columns
    keep_numeric = []
    for col in ["ExitRates_log", "BounceRates_log", "PageValues_log", "Total_Duration_log", "Total_Pages_log", "Month"]:
        if col in df.columns:
            keep_numeric.append(col)

    keep_bool = []
    if "Weekend" in df.columns:
        keep_bool.append("Weekend")

    # Convert Weekend bool to float for modeling
    for b in keep_bool:
        df[b] = df[b].astype(float)

    # Drop raw original numeric columns to avoid duplicates (optional, but keeps dataset tidy)
    raw_to_drop = [
        "Administrative", "Administrative_Duration",
        "Informational", "Informational_Duration",
        "ProductRelated", "ProductRelated_Duration",
        "BounceRates", "ExitRates", "PageValues",
        "Total_Duration", "Total_Pages",
    ]
    for c in raw_to_drop:
        if c in df.columns:
            df = df.drop(columns=c)

    # Build X/y
    y = df[TARGET_COL].astype(int) if df[TARGET_COL].dtype != int else df[TARGET_COL]
    X = df.drop(columns=[TARGET_COL])

    # MinMax scale numeric columns (including Month + engineered logs)
    scaler = MinMaxScaler()
    numeric_cols = [c for c in keep_numeric if c in X.columns]
    X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

    artifacts = PreprocessArtifacts(
        month_encoder=month_encoder,
        scaler=scaler,
        feature_columns=list(X.columns),
    )
    return X, y, artifacts