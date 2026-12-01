"""Stable IDs, explicit identity groups, fold assignments and prediction evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from src.feature_schema import SAFE_ORIGINAL_FEATURES

_HISTORICAL_FEATURES = {f"kw_{a}_{b}" for a in ("min", "max", "avg") for b in ("min", "max", "avg")} | {
    "self_reference_min_shares", "self_reference_max_shares", "self_reference_avg_sharess"}


def _url_key(value: Any) -> str | None:
    if pd.isna(value) or not str(value).strip():
        return None
    raw = str(value).strip()
    parts = urlsplit(raw)
    if not parts.scheme or not parts.netloc:
        return raw
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, parts.query, ""))


def identity_groups(frame: pd.DataFrame) -> pd.Series:
    """Group equal normalized URLs only; matching coarse features is not identity."""
    if frame.index.name != "source_row_id" or not frame.index.is_unique or frame.index.hasnans:
        raise ValueError("Se requieren IDs originales source_row_id únicos y no nulos")
    urls = frame["url"] if "url" in frame else pd.Series(None, index=frame.index)
    groups = []
    for identifier, value in urls.items():
        key = _url_key(value)
        token = "url:" + key if key is not None else "id:" + str(identifier)
        groups.append(hashlib.sha256(token.encode("utf-8")).hexdigest())
    return pd.Series(groups, index=frame.index, name="group_id")


def create_partition_plan(frame: pd.DataFrame, seed: int, sample_hash: str) -> dict[str, Any]:
    """Allocate holdout and CV without fit, preserving original IDs and groups."""
    if not isinstance(sample_hash, str) or not sample_hash:
        raise ValueError("Se requiere hash de muestra")
    if "shares" not in frame:
        raise ValueError("Se requieren shares para estratificación")
    values = pd.to_numeric(frame["shares"], errors="raise")
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("shares inválido")
    y = (values >= 1400).astype(int)
    if "is_popular" in frame and not np.array_equal(y.to_numpy(), frame["is_popular"].to_numpy()):
        raise ValueError("Objetivo inconsistente")
    groups = identity_groups(frame)
    comparison_cols = [c for c in frame.columns if c in SAFE_ORIGINAL_FEATURES | _HISTORICAL_FEATURES]
    if len(comparison_cols) > 9:
        hashes = pd.util.hash_pandas_object(frame[comparison_cols], index=False)
        potential = {"status": "checked_available_original_attributes", "attributes": comparison_cols,
                     "additional_matching_rows": int(hashes.duplicated().sum()),
                     "interpretation": "Coincidencia de atributos no demuestra identidad; no determina el split"}
    else:
        potential = {"status": "not_checked_insufficient_original_attributes", "attributes": comparison_cols}
    positions = np.arange(len(frame))
    grouped = bool(groups.duplicated().any())
    if grouped:
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        candidates = list(splitter.split(frame, y, groups))
        train, test = min(candidates, key=lambda pair: abs(len(pair[1]) / len(frame) - .30))
        method = "stratified_group_3fold_nearest_30"
    else:
        train, test = train_test_split(positions, test_size=.30, random_state=seed, stratify=y)
        method = "stratified_70_30"
    ids_train, ids_test = frame.index[train].tolist(), frame.index[test].tolist()
    train_groups = groups.iloc[train]
    if set(train_groups) & set(groups.iloc[test]):
        raise ValueError("Grupos compartidos entre entrenamiento y prueba")
    group_cv = bool(train_groups.duplicated().any())
    cv = (StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
          if group_cv else StratifiedKFold(n_splits=5, shuffle=True, random_state=seed))
    train_frame = frame.iloc[train]
    folds = list(cv.split(train_frame, y.iloc[train], train_groups if group_cv else None))
    fold_rows = []
    for i, (fit, valid) in enumerate(folds, 1):
        if set(train_groups.iloc[fit]) & set(train_groups.iloc[valid]):
            raise ValueError("Grupo compartido entre train y validación CV")
        for role, indices in (("train", fit), ("validation", valid)):
            fold_rows.extend({"fold": i, "role": role, "source_row_id": train_frame.index[p],
                              "group_id": train_groups.iloc[p]} for p in indices)
    fold_frame = pd.DataFrame(fold_rows)
    def save(directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        paths = [directory / "partition_assignments.csv", directory / "cv_folds.csv", directory / "partition_metadata.json"]
        if any(p.exists() for p in paths):
            raise FileExistsError("No sobrescribir asignaciones de ejecución existente")
        assignments = pd.DataFrame({"source_row_id": frame.index, "group_id": groups.to_numpy(),
                                    "split": np.where(frame.index.isin(ids_train), "train", "test")})
        assignments.to_csv(paths[0], index=False)
        fold_frame.to_csv(paths[1], index=False)
        paths[2].write_text(json.dumps({"seed": seed, "method": method, "cv_method": "stratified_group_5" if group_cv else "stratified_5",
                                        "group_policy": "normalized_url_or_unique_source_id_v1", "sample_sha256": sample_hash,
                                        "potential_matches": potential,
                                        "test_fraction": len(test) / len(frame)}, indent=2), encoding="utf-8")
    return {"train_ids": ids_train, "test_ids": ids_test, "groups": groups,
            "folds": folds, "method": method, "group_cv": group_cv, "potential_matches": potential, "save": save}


def export_model_predictions(predictions: dict[str, pd.DataFrame], y_true: pd.Series,
                             execution_id: str, path: Path) -> None:
    if not execution_id or not y_true.index.is_unique or y_true.index.hasnans:
        raise ValueError("Ejecución e IDs deben ser válidos")
    if not predictions:
        raise ValueError("No hay predicciones")
    chunks = []
    for model, values in predictions.items():
        if not isinstance(values, pd.DataFrame) or not values.index.equals(y_true.index) or "prediction" not in values:
            raise ValueError("Predicciones no coinciden en IDs y orden")
        probability = values["probability_positive"] if "probability_positive" in values else pd.Series(np.nan, index=y_true.index)
        if not values["prediction"].isin([0, 1]).all() or not y_true.isin([0, 1]).all():
            raise ValueError("Clases inválidas")
        if not probability.dropna().between(0, 1).all():
            raise ValueError("Probabilidad inválida")
        chunks.append(pd.DataFrame({"source_row_id": y_true.index, "y_true": y_true.to_numpy(),
                                    "prediction": values["prediction"].to_numpy(),
                                    "probability_positive": probability.to_numpy(),
                                    "model": model, "execution_id": execution_id}))
    path = Path(path)
    if path.exists():
        raise FileExistsError("No sobrescribir predicciones existentes")
    pd.concat(chunks, ignore_index=True).to_csv(path, index=False)


def metrics_from_prediction_file(path: Path) -> dict[str, dict[str, Any]]:
    data = pd.read_csv(path)
    if data.empty or data["execution_id"].nunique(dropna=False) != 1:
        raise ValueError("Se requiere una sola ejecución no vacía")
    result = {}
    cohort = None
    for model, frame in data.groupby("model", sort=False):
        if frame["source_row_id"].duplicated().any():
            raise ValueError("IDs duplicados en predicciones del modelo")
        current = dict(zip(frame["source_row_id"], frame["y_true"]))
        if cohort is None:
            cohort = current
        elif cohort != current:
            raise ValueError("Los modelos no comparten la misma cohorte y etiquetas")
        y, pred = frame["y_true"], frame["prediction"]
        metrics = {"accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                   "precision_pos": float(precision_score(y, pred, zero_division=0)),
                   "recall_pos": float(recall_score(y, pred, zero_division=0)),
                   "f1_pos": float(f1_score(y, pred, zero_division=0)),
                   "f1_macro": float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
                   "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist()}
        if frame["probability_positive"].notna().all() and y.nunique() == 2:
            metrics["roc_auc"] = float(roc_auc_score(y, frame["probability_positive"]))
        result[str(model)] = metrics
    return result
