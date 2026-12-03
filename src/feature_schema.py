"""Versioned raw-input schemas for future role-2 integration.

The caller supplies explicit approvals; they are not independent proof of
pre-publication availability. Legacy DEV joblib keeps its original validator.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

_CHANNELS = ("lifestyle", "entertainment", "bus", "socmed", "tech", "world")
_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
SAFE_ORIGINAL_FEATURES = frozenset({
    "n_tokens_title", "n_tokens_content", "n_unique_tokens", "n_non_stop_words",
    "n_non_stop_unique_tokens", "num_hrefs", "num_self_hrefs", "num_imgs",
    "num_videos", "average_token_length", "num_keywords", "is_weekend",
    *["data_channel_is_" + v for v in _CHANNELS],
    *["weekday_is_" + v for v in _DAYS],
    *["LDA_0" + str(v) for v in range(5)],
    "global_subjectivity", "global_sentiment_polarity", "global_rate_positive_words",
    "global_rate_negative_words", "rate_positive_words", "rate_negative_words",
    "avg_positive_polarity", "min_positive_polarity", "max_positive_polarity",
    "avg_negative_polarity", "min_negative_polarity", "max_negative_polarity",
    "title_subjectivity", "title_sentiment_polarity", "abs_title_subjectivity",
    "abs_title_sentiment_polarity",
})
FORBIDDEN = frozenset({"shares", "is_popular", "url", "timedelta", "source_row_id",
                       "row_id", "id", "group_id", "fold", "split", "partition"})


def validate_feature_schema(schema: dict[str, Any]) -> None:
    """Fail closed for unknown, outcome-derived or unapproved raw inputs."""
    if not isinstance(schema, dict) or not isinstance(schema.get("version"), str) or not schema["version"].strip():
        raise ValueError("El esquema requiere versión explícita")
    features = schema.get("features")
    if not isinstance(features, list) or not features:
        raise ValueError("El esquema requiere atributos explícitos")
    if not isinstance(schema.get("excluded"), list) or not isinstance(schema.get("derived_features"), list):
        raise ValueError("El esquema requiere listas de exclusiones y derivados")
    if not {"shares", "is_popular", "url", "timedelta"}.issubset(schema["excluded"]):
        raise ValueError("Faltan exclusiones obligatorias")
    seen: set[str] = set()
    for spec in features:
        if not isinstance(spec, dict):
            raise ValueError("Atributo inválido")
        name = spec.get("name")
        if not isinstance(name, str) or name not in SAFE_ORIGINAL_FEATURES or name in FORBIDDEN or name in schema["excluded"]:
            raise ValueError(f"Atributo prohibido o desconocido: {name}")
        if name in seen:
            raise ValueError(f"Atributo duplicado: {name}")
        seen.add(name)
        if spec.get("type") not in {"number", "integer", "string"} or not isinstance(spec.get("required"), bool):
            raise ValueError(f"Tipo/requisito inválido: {name}")
        if spec.get("missing") not in {"forbid", "impute"}:
            raise ValueError(f"Política de nulos inválida: {name}")
        if not spec["required"] and spec["missing"] != "impute":
            raise ValueError(f"Columna opcional debe permitir imputación: {name}")
        if spec.get("temporal_authorized") is not True or not isinstance(spec.get("authorization_reference"), str) or not spec["authorization_reference"].strip():
            raise ValueError(f"Atributo sin autorización temporal documentada: {name}")
        if "minimum" in spec and "maximum" in spec and spec["minimum"] > spec["maximum"]:
            raise ValueError(f"Dominio inválido: {name}")
    for group in schema.get("active_groups", []):
        if not isinstance(group, dict) or not isinstance(group.get("message"), str) or not group["message"].strip():
            raise ValueError("Grupo de indicadores sin mensaje")
        columns, low, high = group.get("columns"), group.get("min_active"), group.get("max_active")
        if not isinstance(columns, list) or not columns or not set(columns) <= seen:
            raise ValueError("Grupo de indicadores con columnas ajenas al esquema")
        if type(low) is not int or type(high) is not int or not 0 <= low <= high <= len(columns):
            raise ValueError("Grupo de indicadores con límites inválidos")
    for derived in schema["derived_features"]:
        if not isinstance(derived, dict) or not isinstance(derived.get("name"), str) or not derived["name"].strip():
            raise ValueError("Los derivados requieren definición explícita")
        name = derived["name"].lower()
        if name in FORBIDDEN or any(term in name for term in ("shares", "popular", "target", "row_id", "partition", "fold")):
            raise ValueError(f"Derivado prohibido: {name}")


class ConfiguredInputValidator(BaseEstimator, TransformerMixin):
    """Structural, type, domain and missing checks before learned transforms."""
    def __init__(self, schema: dict[str, Any]):
        self.schema = schema

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ConfiguredInputValidator":
        self.transform(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        validate_feature_schema(self.schema)
        if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
            raise ValueError("Se requiere DataFrame con columnas únicas")
        out = pd.DataFrame(index=X.index)
        for spec in self.schema["features"]:
            name = spec["name"]
            if name not in X:
                if spec["required"]:
                    raise ValueError(f"Columna obligatoria ausente: {name}")
                out[name] = np.nan
                continue
            values = X[name]
            if spec["type"] in {"number", "integer"}:
                values = pd.to_numeric(values, errors="raise")
                nonmissing = values.dropna()
                if not np.isfinite(nonmissing.to_numpy(dtype=float)).all():
                    raise ValueError(f"Valor no finito: {name}")
                if spec["type"] == "integer" and (nonmissing % 1 != 0).any():
                    raise ValueError(f"Se requiere entero: {name}")
                if "minimum" in spec and (nonmissing < spec["minimum"]).any():
                    raise ValueError(f"Valor bajo mínimo: {name}")
                if "maximum" in spec and (nonmissing > spec["maximum"]).any():
                    raise ValueError(f"Valor sobre máximo: {name}")
            else:
                if not values.dropna().map(lambda v: isinstance(v, str)).all():
                    raise ValueError(f"Se requiere texto: {name}")
            if spec["missing"] == "forbid" and values.isna().any():
                raise ValueError(f"Valor faltante no permitido: {name}")
            if "allowed_values" in spec and not values.dropna().isin(spec["allowed_values"]).all():
                raise ValueError(f"Valor fuera de dominio: {name}")
            out[name] = values
        for group in self.schema.get("active_groups", []):
            indicators = out[group["columns"]]
            active = indicators.sum(axis=1)
            # A missing indicator could still be the active one, so only complete rows can be "too few".
            too_few = (active < group["min_active"]) & indicators.notna().all(axis=1)
            if ((active > group["max_active"]) | too_few).any():
                raise ValueError(group["message"])
        return out


class ValidateImputedOutput(BaseEstimator, TransformerMixin):
    """Reject missing values left by a preprocessor that cannot impute."""
    def fit(self, X: Any, y: Any = None) -> "ValidateImputedOutput":
        self.transform(X)
        return self

    def transform(self, X: Any) -> Any:
        values = X.data if sparse.issparse(X) else np.asarray(X)
        if np.asarray(pd.isna(values)).any():
            raise ValueError("El preprocesamiento no imputó todos los valores faltantes")
        return X
