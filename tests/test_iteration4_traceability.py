"""Trazabilidad de futuras ejecuciones; fixtures no son evidencia académica."""
import pandas as pd
import pytest
from src.modeling_traceability import create_partition_plan, export_model_predictions, metrics_from_prediction_file


def data():
    return pd.DataFrame({"shares": [1000, 2000] * 30,
                         "url": [f"https://example.com/{i}" for i in range(60)],
                         "num_imgs": [1] * 60},
                        index=pd.Index(range(100, 160), name="source_row_id"))


def test_distinct_urls_with_same_features_not_grouped_and_folds_saved(tmp_path):
    plan = create_partition_plan(data(), 20, "sample-hash")
    train, test = set(plan["train_ids"]), set(plan["test_ids"])
    assert not train & test and train | test == set(data().index)
    assert plan["method"] == "stratified_70_30"
    assert len(test) == 18
    plan["save"](tmp_path)
    folds = pd.read_csv(tmp_path / "cv_folds.csv")
    assert set(folds.source_row_id) == train
    for _, fold in folds.groupby("fold"):
        assert not set(fold.loc[fold.role == "train", "source_row_id"]) & set(fold.loc[fold.role == "validation", "source_row_id"])


def test_per_model_predictions_support_metric_recalculation(tmp_path):
    y = pd.Series([0, 1, 1], index=[12, 15, 18])
    preds = {"Dummy": pd.DataFrame({"prediction": [1, 1, 1], "probability_positive": [.7, .7, .7]}, index=y.index),
             "Decision Tree": pd.DataFrame({"prediction": [0, 1, 0], "probability_positive": [.2, .8, .4]}, index=y.index),
             "Random Forest": pd.DataFrame({"prediction": [0, 1, 1], "probability_positive": [.1, .7, .9]}, index=y.index)}
    path = tmp_path / "predictions_all.csv"
    export_model_predictions(preds, y, "fixture-run", path)
    result = metrics_from_prediction_file(path)
    assert result["Random Forest"]["accuracy"] == 1.0
    assert result["Dummy"]["recall_pos"] == 1.0
    assert len(pd.read_csv(path)) == 9


def test_matching_urls_are_grouped_across_holdout_and_folds(tmp_path):
    rows = data()
    rows.loc[101, "url"] = rows.loc[100, "url"] + "#section"
    plan = create_partition_plan(rows, 20, "sample-hash")
    assert plan["method"] == "stratified_group_3fold_nearest_30"
    assert (100 in plan["train_ids"]) == (101 in plan["train_ids"])
    plan["save"](tmp_path)
    for _, part in pd.read_csv(tmp_path / "cv_folds.csv").groupby("fold"):
        assert not set(part.loc[part.role == "train", "group_id"]) & set(part.loc[part.role == "validation", "group_id"])


def test_metrics_reject_mismatched_model_cohorts(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"source_row_id": [1, 2, 1, 3], "y_true": [0, 1, 0, 1],
                  "prediction": [0, 1, 0, 1], "probability_positive": [.2, .8, .1, .9],
                  "model": ["Dummy", "Dummy", "Decision Tree", "Decision Tree"],
                  "execution_id": ["run"] * 4}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="cohorte"):
        metrics_from_prediction_file(path)


def test_additional_attributes_flag_possible_matches_without_forcing_grouping():
    rows = data()
    for i in range(10):
        rows[f"extra_{i}"] = 1
    plan = create_partition_plan(rows, 20, "sample-hash")
    assert plan["method"] == "stratified_70_30"
    assert plan["potential_matches"]["status"] == "not_checked_insufficient_original_attributes"


def test_full_predictor_matches_are_audited_not_automatically_grouped():
    rows = data()
    cols = ["n_tokens_title", "n_tokens_content", "num_hrefs", "num_self_hrefs", "num_videos",
            "num_keywords", "data_channel_is_tech", "weekday_is_friday", "is_weekend"]
    for col in cols:
        rows[col] = 1
    plan = create_partition_plan(rows, 20, "sample-hash")
    assert plan["potential_matches"]["additional_matching_rows"] == len(rows) - 1
    assert plan["method"] == "stratified_70_30"
