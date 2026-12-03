"""Reproducible, leakage-safe preprocessing for Rol 2."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import NON_PREDICTIVE_COLS, TARGET_COL, TARGET_RAW_COL
from src.feature_schema import SAFE_ORIGINAL_FEATURES, validate_feature_schema

FEATURE_ENGINEERING_VERSION = "rol2-v1"
AI_FEATURE_INPUTS = ("num_imgs", "num_videos", "num_keywords")
AI_FEATURE_COLUMNS = (
    "total_media_items",
    "video_share_of_media",
    "media_items_per_keyword",
)
AI_FEATURE_DEFINITIONS = (
    {
        "name": "total_media_items",
        "formula": "num_imgs + num_videos",
        "inputs": ["num_imgs", "num_videos"],
        "units": "media items",
        "zero_denominator": None,
    },
    {
        "name": "video_share_of_media",
        "formula": "num_videos / (num_imgs + num_videos)",
        "inputs": ["num_imgs", "num_videos"],
        "units": "proportion in [0, 1]",
        "zero_denominator": "0 when there are no media items",
    },
    {
        "name": "media_items_per_keyword",
        "formula": "(num_imgs + num_videos) / num_keywords",
        "inputs": ["num_imgs", "num_videos", "num_keywords"],
        "units": "media items per keyword",
        "zero_denominator": "0 when num_keywords is zero",
    },
)

_CHANNEL_COLUMNS = tuple(sorted(c for c in SAFE_ORIGINAL_FEATURES if c.startswith("data_channel_is_")))
_DAY_COLUMNS = tuple(sorted(c for c in SAFE_ORIGINAL_FEATURES if c.startswith("weekday_is_")))
_WORKDAY_COLUMNS = tuple(c for c in _DAY_COLUMNS if c not in {"weekday_is_saturday", "weekday_is_sunday"})
_COUNT_COLUMNS = frozenset({
    "n_tokens_title", "n_tokens_content", "num_hrefs", "num_self_hrefs",
    "num_imgs", "num_videos", "num_keywords",
})
_NEGATIVE_POLARITY_COLUMNS = frozenset({
    "avg_negative_polarity", "min_negative_polarity", "max_negative_polarity",
})
_SIGNED_POLARITY_COLUMNS = frozenset({"global_sentiment_polarity", "title_sentiment_polarity"})


def _feature_domain(column: str) -> dict[str, Any]:
    """Valid values by definition of each variable, not learned from the data."""
    if column in _CHANNEL_COLUMNS or column in _DAY_COLUMNS or column == "is_weekend":
        return {"type": "integer", "allowed_values": [0, 1]}
    if column in _COUNT_COLUMNS:
        return {"type": "integer", "minimum": 0}
    if column == "average_token_length":
        return {"type": "number", "minimum": 0}
    if column in _NEGATIVE_POLARITY_COLUMNS:
        return {"type": "number", "minimum": -1, "maximum": 0}
    if column in _SIGNED_POLARITY_COLUMNS:
        return {"type": "number", "minimum": -1, "maximum": 1}
    return {"type": "number", "minimum": 0, "maximum": 1}


def _active_groups(columns: Sequence[str]) -> list[dict[str, Any]]:
    """Indicator combinations that a real article must satisfy."""
    rules = (
        (_CHANNEL_COLUMNS, 0, "Un artículo puede tener como máximo un canal"),
        (_DAY_COLUMNS, 1, "Un artículo debe tener exactamente un día de publicación"),
        (("is_weekend", *_WORKDAY_COLUMNS), 1, "is_weekend no coincide con el día de publicación"),
    )
    return [
        {"columns": list(group), "min_active": low, "max_active": 1, "message": message}
        for group, low, message in rules
        if set(group) <= set(columns)
    ]


def _numeric_inputs(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame) or not df.columns.is_unique:
        raise ValueError("Se requiere un DataFrame con nombres de columna únicos")
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")

    values = df.loc[:, list(columns)].apply(pd.to_numeric, errors="raise")
    for column in columns:
        observed = values[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(observed).all():
            raise ValueError(f"Valores no finitos en {column}")
        if (observed < 0).any():
            raise ValueError(f"Valores negativos no permitidos en {column}")
    return values


def add_ai_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add three deterministic, row-wise media and keyword features.

    A zero denominator produces zero by explicit convention. Missing source
    values remain missing so a downstream imputer can learn from its fit fold.
    """
    values = _numeric_inputs(df, AI_FEATURE_INPUTS)
    images = values["num_imgs"].to_numpy(dtype=float, na_value=np.nan)
    videos = values["num_videos"].to_numpy(dtype=float, na_value=np.nan)
    keywords = values["num_keywords"].to_numpy(dtype=float, na_value=np.nan)

    total_media = images + videos
    video_share = np.divide(
        videos,
        total_media,
        out=np.zeros_like(total_media),
        where=total_media > 0,
    )
    media_per_keyword = np.divide(
        total_media,
        keywords,
        out=np.zeros_like(total_media),
        where=keywords > 0,
    )
    missing_media = np.isnan(images) | np.isnan(videos)
    video_share[missing_media] = np.nan
    media_per_keyword[missing_media | np.isnan(keywords)] = np.nan

    out = df.copy()
    out["total_media_items"] = total_media
    out["video_share_of_media"] = video_share
    out["media_items_per_keyword"] = media_per_keyword
    return out


class RowWiseFeatureEngineer(BaseEstimator, TransformerMixin):
    """Select approved raw inputs and optionally append deterministic features."""

    def __init__(self, feature_cols: Sequence[str], use_new_features: bool = False):
        self.feature_cols = feature_cols
        self.use_new_features = use_new_features

    def fit(self, X: pd.DataFrame, y: Any = None) -> "RowWiseFeatureEngineer":
        self._validate_columns(X)
        self.feature_names_in_ = np.asarray(self.feature_cols, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate_columns(X)
        result = X.loc[:, list(self.feature_cols)].copy()
        if self.use_new_features:
            result = add_ai_features(result)
            result = result.loc[:, [*self.feature_cols, *AI_FEATURE_COLUMNS]]
        return result

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> np.ndarray:
        names = list(input_features) if input_features is not None else list(self.feature_cols)
        if names != list(self.feature_cols):
            raise ValueError("input_features no coincide con feature_cols")
        if self.use_new_features:
            names.extend(AI_FEATURE_COLUMNS)
        return np.asarray(names, dtype=object)

    def _validate_columns(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
            raise ValueError("Se requiere un DataFrame con nombres de columna únicos")
        missing = [column for column in self.feature_cols if column not in X.columns]
        if missing:
            raise ValueError(f"Faltan columnas requeridas: {missing}")
        if self.use_new_features:
            missing_inputs = [
                column for column in AI_FEATURE_INPUTS if column not in self.feature_cols
            ]
            if missing_inputs:
                raise ValueError(
                    "La ingeniería requiere incluir estas entradas en feature_cols: "
                    f"{missing_inputs}"
                )


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return original numeric predictors from the audited allowlist only."""
    excluded = set(NON_PREDICTIVE_COLS + [TARGET_RAW_COL, TARGET_COL])
    columns = [
        column
        for column in df.columns
        if column in SAFE_ORIGINAL_FEATURES and column not in excluded
    ]
    if not columns:
        raise ValueError("No hay atributos originales admitidos en la entrada")
    return columns


def build_preprocessor(
    feature_cols: Sequence[str],
    *,
    use_new_features: bool = False,
    use_pca: bool = False,
    n_components: float = 0.80,
    random_state: int | None = None,
) -> Pipeline:
    """Build an unfitted, cloneable preprocessor for a sklearn Pipeline.

    Imputation, scaling, and optional PCA are fitted only when the returned
    transformer is fitted, so CV callers must keep it inside each fold.
    """
    columns = list(feature_cols)
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("feature_cols debe contener columnas únicas y no estar vacío")
    if any(column not in SAFE_ORIGINAL_FEATURES for column in columns):
        raise ValueError("feature_cols contiene atributos no autorizados")
    if use_new_features and not set(AI_FEATURE_INPUTS).issubset(columns):
        raise ValueError(
            "use_new_features requiere num_imgs, num_videos y num_keywords"
        )
    if not 0 < n_components <= 1:
        raise ValueError("n_components debe estar en el intervalo (0, 1]")

    output_columns = [*columns, *(AI_FEATURE_COLUMNS if use_new_features else ())]
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    steps: list[tuple[str, Any]] = [
        ("features", RowWiseFeatureEngineer(columns, use_new_features)),
        (
            "numeric",
            ColumnTransformer(
                transformers=[("num", numeric_pipeline, output_columns)],
                remainder="drop",
                verbose_feature_names_out=False,
            ),
        ),
    ]
    steps.append(
        (
            "pca",
            PCA(
                n_components=n_components,
                svd_solver="full",
                random_state=random_state,
            )
            if use_pca
            else "passthrough",
        )
    )
    return Pipeline(steps)


def build_feature_schema(
    feature_cols: Sequence[str],
    authorization_references: Mapping[str, str],
    *,
    use_new_features: bool = False,
) -> dict[str, Any]:
    """Build a versioned input schema only when temporal approvals are supplied.

    The references must come from the team's real availability review; this
    helper deliberately has no default approval or fabricated citation.
    """
    columns = list(feature_cols)
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("feature_cols debe contener columnas únicas y no estar vacío")
    if any(column not in SAFE_ORIGINAL_FEATURES for column in columns):
        raise ValueError("feature_cols contiene atributos no autorizados")
    missing_references = []
    for column in columns:
        reference = authorization_references.get(column)
        if not isinstance(reference, str) or not reference.strip():
            missing_references.append(column)
    if missing_references:
        raise ValueError(
            "Falta autorización temporal documentada para: "
            f"{missing_references}"
        )
    if use_new_features and not set(AI_FEATURE_INPUTS).issubset(columns):
        raise ValueError(
            "use_new_features requiere num_imgs, num_videos y num_keywords"
        )

    schema: dict[str, Any] = {
        "version": FEATURE_ENGINEERING_VERSION,
        "features": [
            {
                "name": column,
                **_feature_domain(column),
                "required": True,
                "missing": "impute",
                "temporal_authorized": True,
                "authorization_reference": authorization_references[column].strip(),
            }
            for column in columns
        ],
        "excluded": [
            "shares",
            "is_popular",
            "url",
            "timedelta",
            "source_row_id",
            "kw_*",
            "self_reference_*",
        ],
        "derived_features": list(AI_FEATURE_DEFINITIONS) if use_new_features else [],
        "active_groups": _active_groups(columns),
    }
    validate_feature_schema(schema)
    return schema
