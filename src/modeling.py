"""Modeling, validation, and artifact export utilities (Rol 3 — Fases 4 y 5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import FINAL_PIPELINE_PATH, METRICS_JSON_PATH, MODELS_DIR


def evaluate_binary_classifier(y_true, y_pred, y_proba=None) -> dict[str, Any]:
    """Compute standard binary classification metrics for Requisito 5.1 y 5.2."""
    metrics: dict[str, Any] = {
        "precision_pos": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_pos": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_pos": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
    }
    if y_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    return metrics


def save_model_artifacts(
    pipeline: Any,
    metrics: dict[str, Any],
    pipeline_path: Path = FINAL_PIPELINE_PATH,
    metrics_path: Path = METRICS_JSON_PATH,
) -> None:
    """Persist trained pipeline and evaluation metrics for the Streamlit dashboard."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, pipeline_path)
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
