"""Preprocessing and feature engineering utilities (Rol 2 — Fase 3 CRISP-DM).

All stateful transformations (imputation, scaling, PCA, feature selection) MUST be
fit strictly on the training split to prevent data leakage (Requisito 4.6).
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import NON_PREDICTIVE_COLS, TARGET_COL, TARGET_RAW_COL


def add_ai_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific engineered features (Requisito 3.4).

    Rol 2: Implement and validate at least 3 new features designed with AI
    assistance, keeping transformations purely row-wise (no leakage).
    """
    out = df.copy()
    # Placeholder: Rol 2 adds >= 3 engineered features here and validates their impact.
    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return predictive feature columns excluding metadata and targets."""
    excluded = set(NON_PREDICTIVE_COLS + [TARGET_RAW_COL, TARGET_COL])
    return [c for c in df.columns if c not in excluded]


def build_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    """Build a leakage-free scikit-learn preprocessing transformer."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", numeric_pipeline, feature_cols)],
        remainder="drop",
    )
