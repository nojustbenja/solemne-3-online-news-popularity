"""Contrato Rol 2 - Rol 3 previo a OFFICIAL. Aprobaciones y datos ficticios aislados."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src import modeling
from src.config import DOCS_DIR
from src.feature_schema import SAFE_ORIGINAL_FEATURES, validate_feature_schema
from src.modeling import load_variable_approval, make_pipeline, publish_final_artifacts
from src.preprocessing import build_feature_schema, build_preprocessor

APPROVAL_PATH = DOCS_DIR / "VARIABLES_OFICIALES.json"


def _approved_file(tmp_path, **changes):
    data = json.loads(APPROVAL_PATH.read_text(encoding="utf-8"))
    data.update(approval_status="aprobado", agreement_date="2000-01-01", agreement_reference="fixture")
    data.update(changes)
    path = tmp_path / "variables.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _official_pipeline(tmp_path):
    approval = load_variable_approval(_approved_file(tmp_path))
    columns, new = approval["columns"], approval["use_new_features"]
    return columns, make_pipeline(
        columns, 20,
        preprocessor=build_preprocessor(columns, use_new_features=new, use_pca=approval["use_pca"]),
        feature_schema=build_feature_schema(columns, approval["references"], use_new_features=new))


def _articles(columns, rows=40):
    frame = pd.DataFrame(0.0, index=range(rows), columns=columns)
    frame["n_tokens_content"] = np.arange(rows) * 10.0
    frame["n_unique_tokens"] = 0.5
    frame["num_imgs"] = np.arange(rows) % 4
    frame["num_keywords"] = 5
    frame["weekday_is_monday"] = 1
    frame["data_channel_is_tech"] = np.arange(rows) % 2
    return frame


def test_official_variables_are_25_allowed_and_exclude_lda_and_sentiment(tmp_path):
    columns = load_variable_approval(_approved_file(tmp_path))["columns"]
    assert len(columns) == len(set(columns)) == 25
    assert set(columns) <= SAFE_ORIGINAL_FEATURES
    assert not any(term in c for c in columns for term in ("LDA", "sentiment", "subjectivity", "polarity"))


@pytest.mark.parametrize("changes", [
    {"approval_status": "pendiente"}, {"agreement_reference": " "},
    {"agreement_date": None}, {"agreement_date": "ayer"}, {"agreement_date": "2999-01-01"}])
def test_variable_approval_is_rejected_while_incomplete(tmp_path, changes):
    with pytest.raises(ValueError):
        load_variable_approval(_approved_file(tmp_path, **changes))


def test_pipeline_with_approved_variables_trains_and_creates_new_features(tmp_path):
    columns, pipeline = _official_pipeline(tmp_path)
    X = _articles(columns)
    pipeline.fit(X, np.arange(len(X)) % 2)
    assert pipeline.named_steps["model"].n_features_in_ == 28
    assert pipeline.predict(X.iloc[[0]]).tolist() in ([0], [1])


@pytest.mark.parametrize("changes, message", [
    ({"n_tokens_content": -500}, "n_tokens_content"),
    ({"n_unique_tokens": 701}, "n_unique_tokens"),
    ({"num_imgs": 2.5}, "num_imgs"),
    ({"data_channel_is_tech": 7}, "data_channel_is_tech"),
    ({"data_channel_is_tech": 1, "data_channel_is_bus": 1}, "un canal"),
    ({"weekday_is_tuesday": 1}, "un día"),
    ({"weekday_is_monday": 0}, "un día"),
    ({"is_weekend": 1}, "is_weekend")])
def test_impossible_articles_are_rejected_with_a_clear_message(tmp_path, changes, message):
    columns, pipeline = _official_pipeline(tmp_path)
    X = _articles(columns)
    pipeline.fit(X, np.arange(len(X)) % 2)
    with pytest.raises(ValueError, match=message):
        pipeline.predict(X.iloc[[0]].assign(**changes))


def test_valid_edge_cases_are_accepted(tmp_path):
    columns, pipeline = _official_pipeline(tmp_path)
    X = _articles(columns)
    pipeline.fit(X, np.arange(len(X)) % 2)
    article = X.iloc[[0]]
    pipeline.predict(article.assign(data_channel_is_tech=0))
    pipeline.predict(article.assign(weekday_is_monday=0, weekday_is_sunday=1, is_weekend=1))
    pipeline.predict(article.assign(weekday_is_monday=np.nan))


def test_all_46_candidates_have_a_valid_domain():
    columns = sorted(SAFE_ORIGINAL_FEATURES)
    schema = build_feature_schema(columns, {c: "fixture" for c in columns})
    by_name = {f["name"]: f for f in schema["features"]}
    assert by_name["min_negative_polarity"]["minimum"] == -1
    assert by_name["global_sentiment_polarity"]["minimum"] == -1
    assert by_name["LDA_00"]["maximum"] == 1


def test_active_group_outside_schema_is_rejected():
    schema = build_feature_schema(["num_imgs"], {"num_imgs": "fixture"})
    schema["active_groups"] = [{"columns": ["is_weekend"], "min_active": 0, "max_active": 1, "message": "x"}]
    with pytest.raises(ValueError, match="ajenas"):
        validate_feature_schema(schema)


@pytest.mark.parametrize("in_schema", [True, False])
def test_schema_and_preprocessor_must_agree_on_new_features(in_schema):
    columns = ["num_imgs", "num_videos", "num_keywords"]
    references = {c: "fixture" for c in columns}
    with pytest.raises(ValueError, match="use_new_features"):
        make_pipeline(columns, 20, preprocessor=build_preprocessor(columns, use_new_features=not in_schema),
                      feature_schema=build_feature_schema(columns, references, use_new_features=in_schema))
    make_pipeline(columns, 20, preprocessor=build_preprocessor(columns),
                  feature_schema=build_feature_schema(columns, references))


def test_publish_writes_flat_dashboard_metrics_and_refuses_dev(tmp_path):
    run = tmp_path / "official-1"
    run.mkdir()
    (run / "pipeline_final.joblib").write_bytes(b"fixture")
    metrics = {"mode": "OFFICIAL", "selected_model": "Random Forest", "test": {"recall_pos": 0.5}}
    (run / "metrics.json").write_text(json.dumps(metrics))
    model_path, metrics_path = tmp_path / "out" / "m.joblib", tmp_path / "out" / "metrics.json"
    publish_final_artifacts(run, model_path, metrics_path)
    published = json.loads(metrics_path.read_text())
    assert published["recall_pos"] == 0.5 and published["execution_id"] == "official-1"
    assert model_path.read_bytes() == b"fixture"
    (run / "metrics.json").write_text(json.dumps({**metrics, "mode": "DEV"}))
    with pytest.raises(ValueError, match="OFFICIAL"):
        publish_final_artifacts(run, model_path, metrics_path)


def test_full_experiment_finishes_with_approved_variables(tmp_path, monkeypatch):
    """Permutation importance breaks one-hot groups, so it must run after input validation."""
    approval = load_variable_approval(_approved_file(tmp_path))
    columns, new = approval["columns"], approval["use_new_features"]
    data = _articles(columns, rows=120)
    sunday = np.arange(len(data)) % 3 == 0
    data["weekday_is_sunday"] = data["is_weekend"] = sunday.astype(int)
    data["weekday_is_monday"] = (~sunday).astype(int)
    data["shares"] = np.where(np.arange(len(data)) % 2, 2000, 1000)
    data["is_popular"] = (data["shares"] >= 1400).astype(int)
    raw, sample = tmp_path / "raw.csv", tmp_path / "sample_80.csv"
    data.to_csv(raw, index=False)
    data.to_csv(sample, index_label="source_row_id")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "sample_metadata.json").write_text(json.dumps({
        "mode": "DEV", "seed": modeling.DEV_SEED, "rows": len(data),
        "source_sha256": digest(raw), "sample_sha256": digest(sample)}))
    monkeypatch.setattr(modeling, "RAW_CSV_PATH", raw)
    monkeypatch.setattr(modeling, "DEV_SAMPLE_PATH", sample)
    monkeypatch.setattr(modeling, "MODELS_DIR", tmp_path / "models")
    result = modeling.run_experiment(
        "DEV", preprocessor=build_preprocessor(columns, use_new_features=new),
        feature_schema=build_feature_schema(columns, approval["references"], use_new_features=new))
    importance = pd.read_csv(f"{result['artifact_dir']}/feature_importance.csv")
    assert set(importance["feature"]) == set(columns)
