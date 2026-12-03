"""Modeling, validation, and artifact export utilities (Rol 3 — Fases 4 y 5)."""

from __future__ import annotations

import json
import hashlib
import platform
import shutil
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, StratifiedGroupKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from src import config as project_config
from src.feature_schema import ConfiguredInputValidator, ValidateImputedOutput, validate_feature_schema
from src.sampling import verify_sample
from src.modeling_traceability import create_partition_plan, export_model_predictions, metrics_from_prediction_file
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import FINAL_PIPELINE_PATH, METRICS_JSON_PATH, MODELS_DIR, RAW_CSV_PATH, PROCESSED_DATA_DIR, DEV_SEED as SEED, POPULARITY_THRESHOLD

DEV_SAMPLE_PATH = PROCESSED_DATA_DIR / "dev" / "sample_80.csv"

# A deliberately narrow, auditable pre-publication allowlist. Linguistic/LDA
# features need a reproducible extraction procedure before official use.
ALLOWED_FEATURES = ("n_tokens_title", "n_tokens_content", "n_unique_tokens",
                    "num_hrefs", "num_self_hrefs", "num_imgs", "num_videos",
                    "average_token_length", "num_keywords")
FEATURE_DESCRIPTIONS = {
    "n_tokens_title": "Número de tokens del título",
    "n_tokens_content": "Número de tokens del contenido",
    "n_unique_tokens": "Proporción de tokens únicos del contenido",
    "num_hrefs": "Número de enlaces en el contenido",
    "num_self_hrefs": "Número de enlaces al propio medio",
    "num_imgs": "Número de imágenes",
    "num_videos": "Número de videos",
    "average_token_length": "Longitud media de tokens",
    "num_keywords": "Número de palabras clave",
}


def create_target(frame: pd.DataFrame) -> pd.Series:
    """Create the binary target using the agreed inclusive threshold."""
    from src.config import POPULARITY_THRESHOLD, TARGET_RAW_COL

    shares = pd.to_numeric(frame[TARGET_RAW_COL], errors="raise")
    if not np.isfinite(shares.to_numpy(dtype=float)).all() or (shares < 0).any():
        raise ValueError("shares debe ser numérico, finito y no negativo")
    return (shares >= POPULARITY_THRESHOLD).astype(int)


def evaluate_binary_classifier(y_true, y_pred, y_proba=None) -> dict[str, Any]:
    """Compute standard binary classification metrics for Requisito 5.1 y 5.2."""
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_pos": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_pos": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_pos": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1], output_dict=True, zero_division=0
        ),
    }
    if y_proba is not None and len(np.unique(y_true)) == 2:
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


def artifact_path(mode: str) -> Path:
    if mode not in {"DEV", "OFFICIAL"}:
        raise ValueError("mode debe ser DEV u OFFICIAL")
    return MODELS_DIR / "dev" if mode == "DEV" else MODELS_DIR / "official"


def load_ratified_criterion(path: Path) -> dict[str, Any]:
    """Validate a human-recorded decision, not its independent authenticity."""
    criterion = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {"version": "1.0", "target": "is_popular", "source_target": "shares",
                "popularity_threshold": 1400, "positive_rule": "shares >= 1400",
                "recall_pos": 0.70, "f1_macro": 0.65, "selection_metric": "f1_macro"}
    if any(criterion.get(k) != v for k, v in expected.items()):
        raise ValueError("Criterio incompatible con la definición registrada")
    if criterion.get("ratification_status") != "ratificado":
        raise ValueError("Falta ratificación humana del criterio")
    reference = criterion.get("agreement_reference")
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("Falta referencia del acuerdo de ratificación")
    raw_date = criterion.get("agreement_date")
    if not isinstance(raw_date, str):
        raise ValueError("Falta fecha de ratificación")
    try:
        approved_date = date.fromisoformat(raw_date)
    except ValueError as exc:
        raise ValueError("Fecha de ratificación inválida") from exc
    if approved_date > date.today():
        raise ValueError("Fecha de ratificación futura")
    return criterion


def load_variable_approval(path: Path) -> dict[str, Any]:
    """Read the group's approved inputs; fail while the human decision is pending."""
    approval = json.loads(Path(path).read_text(encoding="utf-8"))
    if approval.get("approval_status") != "aprobado":
        raise ValueError("Falta aprobación del grupo para las variables oficiales")
    reference = approval.get("agreement_reference")
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("Falta referencia del acuerdo sobre las variables")
    try:
        approved_date = date.fromisoformat(approval.get("agreement_date"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Fecha de aprobación de variables ausente o inválida") from exc
    if approved_date > date.today():
        raise ValueError("Fecha de aprobación de variables futura")
    references = {column: f"{group['availability']} Acuerdo {approved_date}: {reference.strip()}"
                  for group in approval["groups"] for column in group["columns"]}
    return {"columns": list(references), "references": references,
            "use_new_features": approval["use_new_features"], "use_pca": approval["use_pca"]}


def publish_final_artifacts(run_dir: Path, pipeline_path: Path = FINAL_PIPELINE_PATH,
                            metrics_path: Path = METRICS_JSON_PATH) -> None:
    """Copy one OFFICIAL run to the fixed paths that the dashboard reads."""
    run_dir = Path(run_dir)
    exported = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if exported["mode"] != "OFFICIAL":
        raise ValueError("Solo se publica una ejecución OFFICIAL")
    flat = {"mode": exported["mode"], "execution_id": run_dir.name,
            "selected_model": exported["selected_model"], **exported["test"]}
    pipeline_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(run_dir / "pipeline_final.joblib", pipeline_path)
    metrics_path.write_text(json.dumps(flat, indent=2, ensure_ascii=False), encoding="utf-8")


def validate_mode(mode: str, *, group_number: int | None = None,
                  official_sample: Path | None = None, preprocessor: Any = None,
                  success_criterion: dict | None = None,
                  sample_manifest: Path | None = None,
                  criterion_path: Path | None = None) -> int:
    """Fail closed on sample provenance and a human-recorded criterion."""
    artifact_path(mode)
    if mode == "DEV":
        return getattr(project_config, "DEV_SEED", SEED)
    if (type(group_number) is not int
            or group_number != getattr(project_config, "GROUP_NUMBER", None)
            or getattr(project_config, "GROUP_NUMBER_CONFIRMED", False) is not True
            or official_sample is None or sample_manifest is None or criterion_path is None
            or preprocessor is None or not Path(official_sample).is_file()
            or not Path(sample_manifest).is_file() or not Path(criterion_path).is_file()):
        raise ValueError("OFFICIAL requiere grupo confirmado, muestra, manifiesto, criterio ratificado y Rol 2")
    sample_path = Path(official_sample)
    if sample_path.resolve() == RAW_CSV_PATH.resolve():
        raise ValueError("OFFICIAL no acepta el dataset completo como muestra")
    if DEV_SAMPLE_PATH.exists() and hashlib.sha256(sample_path.read_bytes()).digest() == hashlib.sha256(DEV_SAMPLE_PATH.read_bytes()).digest():
        raise ValueError("OFFICIAL no acepta la muestra DEV ni copias")
    load_ratified_criterion(criterion_path)
    clone(preprocessor)
    verify_sample(RAW_CSV_PATH, sample_path, Path(sample_manifest), expected_mode="OFFICIAL",
                  expected_seed=group_number, expected_group_number=group_number, group_confirmed=True)
    return group_number


def allowed_features(frame: pd.DataFrame) -> list[str]:
    cols = [c for c in ALLOWED_FEATURES if c in frame.columns]
    if not cols:
        raise ValueError("No hay atributos admitidos en la entrada")
    return cols


class InputValidator(BaseEstimator, TransformerMixin):
    """Validate the explicit raw input contract, including during inference."""
    def __init__(self, columns: list[str]):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "InputValidator":
        self.transform(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Se requiere un DataFrame con columnas identificadas")
        missing = set(self.columns) - set(X.columns)
        if missing:
            raise ValueError(f"Columnas obligatorias ausentes: {sorted(missing)}")
        values = X.loc[:, self.columns].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(values.to_numpy(dtype=float)).all() or (values < 0).any().any():
            raise ValueError("Los atributos deben ser numéricos, finitos y no negativos")
        return values


def make_pipeline(columns: list[str], seed: int, estimator: Any = None,
                  preprocessor: Any = None, feature_schema: dict | None = None) -> Pipeline:
    if feature_schema is None and (not columns or len(set(columns)) != len(columns)
                                   or any(col not in ALLOWED_FEATURES for col in columns)):
        raise ValueError("Sin esquema explícito solo se admiten atributos DEV autorizados")
    if feature_schema is not None:
        validate_feature_schema(feature_schema)
        if columns != [entry["name"] for entry in feature_schema["features"]]:
            raise ValueError("Columnas y esquema no coinciden")
    prep = clone(preprocessor) if preprocessor is not None else SimpleImputer(strategy="median")
    engineered = prep.get_params(deep=True).get("features__use_new_features")
    if feature_schema is not None and engineered is not None and engineered != bool(feature_schema["derived_features"]):
        raise ValueError("El esquema y el preprocesador no coinciden en use_new_features")
    random_states = {name: seed for name in prep.get_params(deep=True)
                     if name == "random_state" or name.endswith("__random_state")}
    if random_states:
        prep.set_params(**random_states)
    validator = ConfiguredInputValidator(feature_schema) if feature_schema is not None else InputValidator(columns)
    steps = [("validate", validator), ("preprocess", prep)]
    if feature_schema is not None:
        steps.append(("validate_imputed", ValidateImputedOutput()))
    steps.append(("model", estimator if estimator is not None else DecisionTreeClassifier(
        max_depth=5, min_samples_leaf=10, criterion="gini", random_state=seed)))
    return Pipeline(steps)


def duplicate_groups(frame: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, dict]:
    """Connected components of URL, exact feature, and rounded feature matches.

    Rounding all allowed features to one decimal is a bounded hash-based proxy,
    not an exhaustive search for semantically near-duplicate articles.
    """
    n = len(frame)
    parent = np.arange(n)
    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i
    counts = {}
    keys = {"exact": frame[cols], "near_rounded_1_decimal": frame[cols].round(1)}
    if "url" in frame:
        keys["url"] = frame[["url"]].fillna("")
    for name, values in keys.items():
        hashed = pd.util.hash_pandas_object(values, index=False).to_numpy()
        seen = {}
        matches = 0
        for i, key in enumerate(hashed):
            if name == "url" and not str(values.iloc[i, 0]).strip():
                continue
            if key in seen:
                a, b = root(i), root(seen[key])
                parent[a] = b
                matches += 1
            else:
                seen[key] = i
        counts[name] = matches
    return np.array([root(i) for i in range(n)]), counts


def split_data(frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = create_target(frame) if "shares" in frame else frame["is_popular"]
    groups, _ = duplicate_groups(frame, allowed_features(frame))
    if len(np.unique(groups)) == len(frame):
        train, test = train_test_split(np.arange(len(frame)), test_size=0.30,
                                       random_state=seed, stratify=y)
    else:
        # Three group folds approximate 70/30 without ever splitting a group.
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        train, test = min(splitter.split(frame, y, groups), key=lambda p: abs(len(p[1]) / len(frame) - .30))
    return frame.iloc[train].copy(), frame.iloc[test].copy()


def load_dev_sample(sample_path: Path, raw_path: Path, seed: int) -> pd.DataFrame:
    """Read the single Rol 1 sample; reject stale or altered provenance."""
    meta_path = sample_path.parent / "sample_metadata.json"
    if not sample_path.is_file() or not raw_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError("Falta muestra DEV, metadata o CSV original; ejecutar primero Rol 1")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    if metadata.get("source_sha256") != digest(raw_path) or metadata.get("sample_sha256") != digest(sample_path):
        raise ValueError("El hash de muestra DEV o dataset fuente no coincide con metadata")
    if metadata.get("mode") != "DEV" or metadata.get("seed") != seed:
        raise ValueError("El modo o semilla de la muestra DEV no coincide")
    sample = pd.read_csv(sample_path)
    if "source_row_id" not in sample or sample["source_row_id"].isna().any() or sample["source_row_id"].duplicated().any():
        raise ValueError("Identificadores DEV ausentes o duplicados")
    if metadata.get("rows") != len(sample):
        raise ValueError("Tamaño de muestra DEV no coincide con metadata")
    return sample.set_index("source_row_id")


def run_experiment(mode: str = "DEV", *, group_number: int | None = None,
                   official_sample: Path | None = None, preprocessor: Any = None,
                   success_criterion: dict | None = None, sample_manifest: Path | None = None,
                   criterion_path: Path | None = None, feature_schema: dict | None = None) -> dict[str, Any]:
    """Execute one experiment; selection happens exclusively on training CV."""
    seed = validate_mode(mode, group_number=group_number, official_sample=official_sample,
                         preprocessor=preprocessor, success_criterion=success_criterion,
                         sample_manifest=sample_manifest, criterion_path=criterion_path)
    if mode == "OFFICIAL" and project_config.ROLE2_INTEGRATION_APPROVED is not True:
        raise ValueError("OFFICIAL bloqueado: falta revisión de integración real del Rol 2")
    if mode == "OFFICIAL" and feature_schema is None:
        raise ValueError("OFFICIAL requiere esquema autorizado del Rol 2")
    source = DEV_SAMPLE_PATH if mode == "DEV" else Path(official_sample)
    if not source.is_file():
        raise FileNotFoundError(f"Falta dataset local: {source}. No se realiza descarga automática.")
    data = load_dev_sample(source, RAW_CSV_PATH, seed) if mode == "DEV" else pd.read_csv(source).set_index("source_row_id")
    data.columns = data.columns.str.strip()
    if "shares" not in data:
        raise ValueError("La muestra debe incluir shares para comprobar el objetivo")
    target = create_target(data)
    if "is_popular" in data and not target.equals(data["is_popular"].astype(int)):
        raise ValueError("is_popular no coincide con shares >= 1400")
    data["is_popular"] = target
    sample = data
    if feature_schema is None:
        cols = allowed_features(sample)
    else:
        validate_feature_schema(feature_schema)
        cols = [entry["name"] for entry in feature_schema["features"]]
    sample_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    plan = create_partition_plan(sample, seed, sample_hash)
    train, test = sample.loc[plan["train_ids"]].copy(), sample.loc[plan["test_ids"]].copy()
    group_train = plan["groups"].loc[train.index].to_numpy()
    group_test = plan["groups"].loc[test.index].to_numpy()
    if set(group_train) & set(group_test):
        raise ValueError("La separación de grupos produjo fuga de duplicados")
    present = [col for col in cols if col in sample.columns]
    X_train, y_train = train[present], train["is_popular"]
    X_test, y_test = test[present], test["is_popular"]
    grouped = plan["group_cv"]
    folds = plan["folds"]
    if any(len(np.unique(y_train.iloc[valid])) != 2 for _, valid in folds) or len(np.unique(y_test)) != 2:
        raise ValueError("No se pueden formar cinco folds y prueba con ambas clases")
    models = {
        "Dummy": make_pipeline(cols, seed, DummyClassifier(strategy="most_frequent"), preprocessor, feature_schema),
        "Decision Tree": make_pipeline(cols, seed, preprocessor=preprocessor, feature_schema=feature_schema),
        "Random Forest": make_pipeline(cols, seed, RandomForestClassifier(random_state=seed, n_jobs=1), preprocessor, feature_schema),
    }
    cv_rows, fitted, timings, search_rows = [], {}, {}, []
    for name in ("Dummy", "Decision Tree"):
        started = time.perf_counter()
        cv = cross_validate(models[name], X_train, y_train, cv=folds, scoring="f1_macro", n_jobs=1, error_score="raise")
        fitted[name] = clone(models[name]).fit(X_train, y_train)
        timings[name] = time.perf_counter() - started
        cv_rows.append({"model": name, "mean_f1_macro": cv["test_score"].mean(),
                        "std_f1_macro": cv["test_score"].std()})
    space = {"model__n_estimators": [100, 200] if mode == "OFFICIAL" else [10, 20],
             "model__max_depth": [10, 20, None], "model__min_samples_leaf": [2, 5, 10],
             "model__max_features": ["sqrt", .5], "model__class_weight": [None, "balanced"]}
    search = RandomizedSearchCV(models["Random Forest"], space, n_iter=12 if mode == "OFFICIAL" else 2,
                                scoring="f1_macro", cv=folds, random_state=seed, n_jobs=1,
                                refit=True, error_score="raise", return_train_score=False)
    started = time.perf_counter()
    search.fit(X_train, y_train)
    timings["Random Forest"] = time.perf_counter() - started
    fitted["Random Forest"] = search.best_estimator_
    best_index = search.best_index_
    cv_rows.append({"model": "Random Forest", "mean_f1_macro": search.best_score_,
                    "std_f1_macro": search.cv_results_["std_test_score"][best_index]})
    for i, params in enumerate(search.cv_results_["params"]):
        search_rows.append({"model": "Random Forest", "params": json.dumps(params),
                            "mean_f1_macro": search.cv_results_["mean_test_score"][i],
                            "std_f1_macro": search.cv_results_["std_test_score"][i]})
    cv_table = pd.DataFrame(cv_rows)
    # Fixed tie order: prefer the simplest model, established before test evaluation.
    selected = cv_table.loc[cv_table["mean_f1_macro"].idxmax(), "model"]
    comparison, evaluated, predictions = [], {}, {}
    for name, model in fitted.items():
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
        result = evaluate_binary_classifier(y_test, pred, proba)
        evaluated[name] = result
        predictions[name] = (pred, proba)
        comparison.append({"model": name, **{k: result.get(k) for k in
                           ("accuracy", "balanced_accuracy", "precision_pos", "recall_pos", "f1_pos", "f1_macro", "roc_auc")},
                           "training_seconds_cv_and_refit": timings[name]})
    chosen = evaluated[selected]
    criterion = load_ratified_criterion(criterion_path) if mode == "OFFICIAL" else {"recall_pos": .70, "f1_macro": .65, "confirmed": False}
    chosen["criterion"] = {**criterion, "met": chosen["recall_pos"] >= criterion["recall_pos"] and chosen["f1_macro"] >= criterion["f1_macro"],
                           "official": mode == "OFFICIAL"}
    cm = np.asarray(chosen["confusion_matrix"])
    normalized = np.divide(cm, cm.sum(axis=1, keepdims=True), out=np.zeros_like(cm, dtype=float), where=cm.sum(axis=1, keepdims=True) != 0)
    audit = {"mode": mode, "provisional": mode == "DEV", "excluded": ["shares", "is_popular", "url", "timedelta", "kw_*", "self_reference_*", "identificadores"],
             "allowed": cols, "group_policy": "normalized_url_or_unique_source_id_v1",
             "shared_row_ids": len(set(train.index) & set(test.index)),
             "shared_duplicate_groups": len(set(group_train) & set(group_test)),
             "group_split": plan["method"] != "stratified_70_30", "group_cv": grouped,
             "url_check": "verificada" if "url" in sample.columns else "pendiente: columna ausente",
             "test_fraction": len(test) / len(sample),
             "questions": {"objetivo_o_futuro_en_X": {"respuesta": "No", "evidencia": cols, "accion": "lista permitida"},
                           "preprocesamiento_fuera_de_folds": {"respuesta": "No", "evidencia": "Pipeline se clona y ajusta dentro de cada fold", "accion": "mantener dentro del Pipeline"},
                           "duplicados_verificados_cruzan_train_test": {"respuesta": "No", "evidencia": "grupos por URL normalizada; ID original si no existe URL", "accion": "separación por grupos"},
                           "disponibilidad_temporal_y_reproduccion_confirmada": {"respuesta": "Pendiente", "evidencia": "no se dispone del proceso editorial original", "accion": "confirmar definiciones y extracción antes de uso oficial"}},
             "limitations": ["URLs distintas no prueban textos distintos", "La auditoría no demuestra disponibilidad editorial real"]}
    execution_id = f"{mode.lower()}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    dest = artifact_path(mode) / "runs" / execution_id
    dest.mkdir(parents=True, exist_ok=True)
    plan["save"](dest)
    prediction_frames = {name: pd.DataFrame({"prediction": values[0], "probability_positive": values[1]}, index=y_test.index)
                         for name, values in predictions.items()}
    export_model_predictions(prediction_frames, y_test, execution_id, dest / "predictions_all_models.csv")
    exported_metrics = metrics_from_prediction_file(dest / "predictions_all_models.csv")
    for name, measured in exported_metrics.items():
        for metric in ("accuracy", "balanced_accuracy", "precision_pos", "recall_pos", "f1_pos", "f1_macro", "roc_auc"):
            if not np.isclose(measured[metric], evaluated[name][metric], rtol=0, atol=1e-12):
                raise ValueError(f"Métricas exportadas no coinciden: {name} / {metric}")
    joblib.dump(fitted[selected], dest / "pipeline_final.joblib", compress=3)
    comparison_df = pd.DataFrame(comparison)
    comparison_df.to_csv(dest / "model_comparison.csv", index=False)
    pd.DataFrame(chosen["classification_report"]).T.to_csv(dest / "classification_report.csv")
    pd.concat([cv_table.assign(params="baseline"), pd.DataFrame(search_rows)], ignore_index=True).to_csv(dest / "cv_results.csv", index=False)
    pd.DataFrame({"source_row_id": test.index, "y_true": y_test, "prediction": predictions[selected][0],
                  "probability_positive": predictions[selected][1]}).to_csv(dest / "test_predictions.csv", index=False)
    pd.DataFrame({"source_row_id": train.index}).to_csv(dest / "train_row_ids.csv", index=False)
    from sklearn.inspection import permutation_importance
    # Permuting one indicator alone creates impossible articles (two days, two channels),
    # so inputs are validated once and the permutation applies to the remaining steps.
    validated_test = fitted[selected].named_steps["validate"].transform(X_test)
    importance = permutation_importance(fitted[selected][1:], validated_test, y_test, n_repeats=3,
                                        random_state=seed, scoring="f1_macro", n_jobs=1)
    pd.DataFrame({"feature": validated_test.columns, "importance_mean": importance.importances_mean,
                  "importance_std": importance.importances_std}).sort_values("importance_mean", ascending=False).to_csv(dest / "feature_importance.csv", index=False)
    metadata = {"mode": mode, "execution_id": execution_id, "partition_method": plan["method"],
                "provisional": mode == "DEV", "seed": seed, "selected_model": selected,
                "selected_parameters": fitted[selected].get_params()["model"].get_params(),
                "search_best_parameters": search.best_params_, "cv_selection": cv_rows,
                "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "scikit_learn": sklearn.__version__,
                "sample_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "source_sha256": hashlib.sha256(RAW_CSV_PATH.read_bytes()).hexdigest(), "popularity_threshold": POPULARITY_THRESHOLD,
                "decision_threshold": .5, "train_rows": len(train), "test_rows": len(test),
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
                "schema_version": feature_schema["version"] if feature_schema is not None else "1.0"}
    schema = feature_schema if feature_schema is not None else {"version": "1.0", "mode": mode,
              "original_features": [{"name": c, "description": FEATURE_DESCRIPTIONS[c], "type": "number", "required": True, "minimum": 0} for c in cols],
              "derived_features": [], "classes": {"0": "no popular", "1": "popular"},
              "limitations": "Los rangos máximos y reproducibilidad editorial requieren validación."}
    def write_json(name: str, obj: Any) -> None:
        (dest / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    write_json("metadata.json", metadata)
    write_json("metrics.json", {"mode": mode, "selected_model": selected, "test": chosen})
    write_json("feature_schema.json", schema)
    write_json("leakage_audit.json", audit)
    write_json("confusion_matrix.json", {"absolute": cm.tolist(), "normalized_by_true_class": normalized.tolist()})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import RocCurveDisplay
    fig, ax = plt.subplots()
    comparison_df.set_index("model")[["balanced_accuracy", "recall_pos", "f1_macro"]].plot.bar(ax=ax, ylim=(0, 1), rot=0)
    ax.set_title(f"{mode}: métricas en prueba reservada")
    fig.tight_layout()
    fig.savefig(dest / "metric_comparison.png")
    plt.close(fig)
    fig, ax = plt.subplots()
    RocCurveDisplay.from_predictions(y_test, predictions[selected][1], ax=ax, name=selected)
    ax.set_title(f"{mode}: ROC del modelo seleccionado")
    fig.tight_layout()
    fig.savefig(dest / "roc_curve.png")
    plt.close(fig)
    return {"comparison": comparison_df, "selected": selected, "metrics": chosen, "audit": audit,
            "artifact_dir": str(dest), "figures": [str(dest / "metric_comparison.png"), str(dest / "roc_curve.png")]}
