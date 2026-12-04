"""Utilidades de predicción para el dashboard (requisitos 9.3 y 9.4).

El pipeline serializado (models/final_pipeline.joblib) ya valida el esquema,
los dominios y las reglas de "artículo posible"; acá se agregan chequeos
previos con mensajes claros para no mostrar un error crudo al usuario.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

INPUT_GROUPS: dict[str, list[str]] = {
    "Multimedia y palabras clave": ["num_imgs", "num_videos", "num_keywords"],
    "Canal editorial (máx. 1)": [
        "data_channel_is_lifestyle",
        "data_channel_is_entertainment",
        "data_channel_is_bus",
        "data_channel_is_socmed",
        "data_channel_is_tech",
        "data_channel_is_world",
    ],
    "Día de publicación (exactamente 1)": [
        "weekday_is_monday",
        "weekday_is_tuesday",
        "weekday_is_wednesday",
        "weekday_is_thursday",
        "weekday_is_friday",
        "weekday_is_saturday",
        "weekday_is_sunday",
        "is_weekend",
    ],
    "Texto y enlaces": [
        "n_tokens_title",
        "n_tokens_content",
        "n_unique_tokens",
        "n_non_stop_words",
        "n_non_stop_unique_tokens",
        "num_hrefs",
        "num_self_hrefs",
        "average_token_length",
    ],
}
ALL_INPUT_COLUMNS: list[str] = [c for cols in INPUT_GROUPS.values() for c in cols]
CHANNEL_COLUMNS: tuple[str, ...] = tuple(INPUT_GROUPS["Canal editorial (máx. 1)"])
DAY_COLUMNS: tuple[str, ...] = tuple(
    c for c in INPUT_GROUPS["Día de publicación (exactamente 1)"] if c.startswith("weekday_is_")
)
WORKDAY_COLUMNS: tuple[str, ...] = tuple(
    c for c in DAY_COLUMNS if c not in {"weekday_is_saturday", "weekday_is_sunday"}
)


def validate_raw_frame(df: pd.DataFrame) -> list[str]:
    """Devuelve la lista de errores de validez; vacía significa registro válido."""
    if not isinstance(df, pd.DataFrame) or not df.columns.is_unique:
        return ["Se requiere un DataFrame con nombres de columna únicos"]
    faltan = [c for c in ALL_INPUT_COLUMNS if c not in df.columns]
    if faltan:
        return ["Faltan columnas obligatorias: " + ", ".join(faltan)]
    errores: list[str] = []
    df = df.loc[:, ALL_INPUT_COLUMNS]
    for col in ALL_INPUT_COLUMNS:
        try:
            missing = (
            df[col].isna()
            | df[col].astype("string").str.strip().eq("").fillna(False)
            )
            if missing.any():
                errores.append(
                    f"La columna {col} tiene celdas vacías. "
                    "Completa ese dato antes de predecir."
            )
            continue
            vals = pd.to_numeric(df[col], errors="raise")
        except (ValueError, TypeError):
            errores.append(f"La columna {col} debe ser numérica")
            continue
        limpio = vals.dropna().to_numpy(dtype=float)
        if not np.isfinite(limpio).all():
            errores.append(f"Valores no finitos en {col}")
        if (limpio < 0).any():
            errores.append(f"Valores negativos no permitidos en {col}")
    canales = df.loc[:, list(CHANNEL_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    if (canales.sum(axis=1) > 1).any():
        errores.append("Un artículo puede tener como máximo un canal editorial")
    dias = df.loc[:, list(DAY_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    if ((dias.sum(axis=1) != 1) & dias.notna().all(axis=1)).any():
        errores.append("Debe indicar exactamente un día de publicación")
    iw = pd.to_numeric(df["is_weekend"], errors="coerce")
    coherente = (iw + dias.loc[:, list(WORKDAY_COLUMNS)].sum(axis=1) == 1)
    if (~coherente & iw.notna() & dias.notna().all(axis=1)).any():
        errores.append("is_weekend no coincide con el día de publicación")
    return errores


def predict_frame(pipeline: Any, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    """Predice clase y probabilidad de popularidad para cada fila del registro."""
    df_in = df.loc[:, ALL_INPUT_COLUMNS]
    preds = pipeline.predict(df_in)
    probas = None
    if hasattr(pipeline, "predict_proba"):
        probas = pipeline.predict_proba(df_in)[:, 1]
    return preds, probas
