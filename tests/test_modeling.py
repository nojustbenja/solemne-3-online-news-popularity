"""Pruebas de comportamiento con pequeños datos artificiales solo para tests."""
from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import cross_val_score
from sklearn.decomposition import PCA

from src import modeling


def frame():
    n = 60
    return pd.DataFrame({"shares": [1000, 2000] * (n // 2),
                         "n_tokens_title": np.arange(n) % 15 + 1,
                         "n_tokens_content": np.arange(n) + 100,
                         "num_imgs": np.arange(n) % 3,
                         "url": [f"id-{i}" for i in range(n)],
                         "kw_avg_avg": [1] * n})


def test_target_respects_inclusive_popularity_cutoff():
    assert modeling.create_target(pd.DataFrame({"shares": [1399, 1400, 1401]})).tolist() == [0, 1, 1]


def test_target_rejects_missing_counts():
    with pytest.raises(ValueError):
        modeling.create_target(pd.DataFrame({"shares": [float("nan")]}))


def _with_source_ids(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data.index = pd.Index(data.index, name="source_row_id")
    return data


def test_partition_reproducible_and_disjoint():
    data = _with_source_ids(frame())
    a = modeling.create_partition_plan(data, 7319, "hash")
    b = modeling.create_partition_plan(data, 7319, "hash")
    assert a["train_ids"] == b["train_ids"] and a["test_ids"] == b["test_ids"]
    assert set(a["train_ids"]).isdisjoint(a["test_ids"])
    assert set(a["train_ids"]) | set(a["test_ids"]) == set(data.index)


def test_features_exclude_forbidden():
    cols = modeling.allowed_features(frame())
    assert "n_tokens_title" in cols
    assert not {"shares", "url", "kw_avg_avg", "is_popular"}.intersection(cols)


def test_pipeline_cv_prediction_validation_and_serialization(tmp_path: Path):
    data = frame()
    cols = modeling.allowed_features(data)
    model = modeling.make_pipeline(cols, 7319)
    X, y = data[cols], modeling.create_target(data)
    assert len(cross_val_score(model, X, y, cv=5, scoring="f1_macro")) == 5
    model.fit(X, y)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    loaded = joblib.load(path)
    assert len(loaded.predict(X.iloc[:1])) == 1
    with pytest.raises(ValueError):
        loaded.predict(X.iloc[:1].drop(columns=cols[0]))
    invalid = X.iloc[:1].copy()
    invalid.loc[invalid.index[0], cols[0]] = -2
    with pytest.raises(ValueError):
        loaded.predict(invalid)


def test_role2_transformer_receives_mode_seed():
    pipeline = modeling.make_pipeline(["num_imgs"], 7319, preprocessor=PCA(n_components=1, random_state=123))
    assert pipeline.named_steps["preprocess"].random_state == 7319


def test_metrics_correct():
    values = modeling.evaluate_binary_classifier([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.6, 0.7, 0.8])
    assert values["accuracy"] == 0.75
    assert values["recall_pos"] == 1.0
    assert values["confusion_matrix"] == [[1, 1], [0, 2]]


def test_roc_auc_is_omitted_for_single_true_class():
    values = modeling.evaluate_binary_classifier([0, 0], [0, 0], [0.1, 0.2])
    assert "roc_auc" not in values


def test_duplicated_urls_do_not_cross_test():
    data = _with_source_ids(frame())
    data.loc[1, "url"] = data.loc[0, "url"]
    plan = modeling.create_partition_plan(data, 7319, "hash")
    assert (0 in plan["train_ids"]) == (1 in plan["train_ids"])
    assert (0 in plan["test_ids"]) == (1 in plan["test_ids"])


def test_official_blocked_and_artifact_paths_distinct():
    with pytest.raises(ValueError, match="OFFICIAL"):
        modeling.validate_mode("OFFICIAL")
    assert modeling.artifact_path("DEV") != modeling.artifact_path("OFFICIAL")


def test_official_rejects_raw_dev_sample(tmp_path, monkeypatch):
    raw = tmp_path / "raw.csv"
    frame().to_csv(raw, index=False)
    monkeypatch.setattr(modeling, "RAW_CSV_PATH", raw)
    with pytest.raises(ValueError, match="OFFICIAL"):
        modeling.validate_mode("OFFICIAL", group_number=1, official_sample=raw,
                               preprocessor=modeling.make_pipeline(["num_imgs"], 1),
                               success_criterion={"confirmed": True, "recall_pos": .7, "f1_macro": .65})


def test_load_shared_dev_sample_checks_provenance(tmp_path):
    raw = tmp_path / "raw.csv"
    sample = tmp_path / "sample_80.csv"
    meta = tmp_path / "sample_metadata.json"
    frame().to_csv(raw, index=False)
    selected = frame().iloc[[7, 3]].copy()
    selected.insert(0, "source_row_id", selected.index)
    selected["is_popular"] = modeling.create_target(selected)
    selected.to_csv(sample, index=False)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    meta.write_text(json.dumps({"mode": "DEV", "seed": 7319, "source_sha256": digest(raw), "sample_sha256": digest(sample), "rows": 2}))
    loaded = modeling.load_dev_sample(sample, raw, 7319)
    assert loaded.index.tolist() == [7, 3]
    raw.write_text("tampered")
    with pytest.raises(ValueError, match="hash"):
        modeling.load_dev_sample(sample, raw, 7319)


def test_dev_experiment_exports_isolated_inference_artifact(tmp_path, monkeypatch):
    csv = tmp_path / "source.csv"
    frame().to_csv(csv, index=False)
    sample = tmp_path / "sample_80.csv"
    data = frame().copy()
    data.insert(0, "source_row_id", data.index)
    data["is_popular"] = modeling.create_target(data)
    data.to_csv(sample, index=False)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "sample_metadata.json").write_text(json.dumps({"mode": "DEV", "seed": 7319,
        "source_sha256": digest(csv), "sample_sha256": digest(sample), "rows": len(data)}))
    monkeypatch.setattr(modeling, "RAW_CSV_PATH", csv)
    monkeypatch.setattr(modeling, "DEV_SAMPLE_PATH", sample)
    monkeypatch.setattr(modeling, "MODELS_DIR", tmp_path / "models")
    result = modeling.run_experiment("DEV")
    assert len(result["comparison"]) == 3
    artifact = Path(result["artifact_dir"])
    assert artifact.parent.name == "runs" and artifact.parent.parent.name == "dev"
    pipeline = joblib.load(artifact / "pipeline_final.joblib")
    assert len(pipeline.predict(frame().iloc[:1])) == 1
    assert (artifact / "leakage_audit.json").exists()
    assert (artifact / "cv_folds.csv").exists()
    assert (artifact / "predictions_all_models.csv").exists()
