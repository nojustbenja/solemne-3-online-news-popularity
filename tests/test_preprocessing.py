import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.feature_schema import SAFE_ORIGINAL_FEATURES, validate_feature_schema
from src.preprocessing import (
    AI_FEATURE_COLUMNS,
    add_ai_features,
    build_feature_schema,
    build_preprocessor,
    get_feature_columns,
)


def _raw_features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "num_imgs": [2, 0, 3, 1, 0, 4, 2, 1, 0, 3, 1, 2],
            "num_videos": [1, 0, 0, 2, 0, 1, 1, 0, 0, 1, 2, 0],
            "num_keywords": [3, 0, 2, 4, 0, 2, 5, 1, 2, 3, 4, 2],
            "n_tokens_content": [120, 0, 95, 160, 40, 220, 180, 90, 60, 200, 150, 110],
        }
    )


def test_add_ai_features_are_row_wise_and_handle_zero_denominators():
    frame = _raw_features()
    result = add_ai_features(frame)

    assert result.loc[0, "total_media_items"] == 3
    assert result.loc[0, "video_share_of_media"] == pytest.approx(1 / 3)
    assert result.loc[0, "media_items_per_keyword"] == 1
    assert result.loc[1, list(AI_FEATURE_COLUMNS)].tolist() == [0, 0, 0]
    assert list(frame.columns) == [
        "num_imgs",
        "num_videos",
        "num_keywords",
        "n_tokens_content",
    ]
    assert add_ai_features(frame.iloc[[0]]).loc[0, "media_items_per_keyword"] == 1


def test_add_ai_features_preserves_missing_values_and_rejects_bad_inputs():
    frame = _raw_features().iloc[[0]].copy()
    frame.loc[0, "num_imgs"] = np.nan
    assert pd.isna(add_ai_features(frame).loc[0, "total_media_items"])

    with pytest.raises(ValueError, match="Faltan columnas"):
        add_ai_features(frame.drop(columns="num_keywords"))

    frame.loc[0, "num_imgs"] = -1
    with pytest.raises(ValueError, match="negativos"):
        add_ai_features(frame)

    frame.loc[0, "num_imgs"] = np.inf
    with pytest.raises(ValueError, match="no finitos"):
        add_ai_features(frame)


def test_get_feature_columns_excludes_targets_metadata_and_unapproved_fields():
    columns = [
        "num_imgs",
        "kw_avg_avg",
        "url",
        "shares",
        "is_popular",
        "source_row_id",
        "total_media_items",
    ]
    frame = pd.DataFrame(columns=columns)

    assert get_feature_columns(frame) == ["num_imgs"]


def test_preprocessor_is_cloneable_and_fits_inside_each_cv_fold():
    frame = _raw_features()
    X = frame[["num_imgs", "num_videos", "num_keywords"]]
    y = pd.Series([0, 1] * 6)
    preprocessor = build_preprocessor(
        list(X.columns),
        use_new_features=True,
        use_pca=True,
        random_state=17,
    )
    cloned = clone(preprocessor)
    transformed = cloned.fit_transform(X.iloc[:8])

    assert transformed.shape[0] == 8
    assert cloned.named_steps["pca"].n_components_ >= 1
    assert (
        cloned.named_steps["pca"].explained_variance_ratio_.sum() + 1e-12
        >= 0.80
    )

    pipeline = Pipeline(
        [
            ("preprocess", preprocessor),
            ("model", RandomForestClassifier(n_estimators=5, random_state=17)),
        ]
    )
    result = cross_validate(
        pipeline,
        X,
        y,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=17),
        scoring="f1_macro",
        return_estimator=True,
        error_score="raise",
    )
    assert len(result["estimator"]) == 3
    assert all(
        estimator.named_steps["preprocess"].named_steps["pca"].n_components_
        >= 1
        for estimator in result["estimator"]
    )


def test_preprocessor_rejects_invalid_feature_columns_and_missing_ai_inputs():
    with pytest.raises(ValueError, match="no autorizados"):
        build_preprocessor(["kw_avg_avg"])

    with pytest.raises(ValueError, match="num_imgs"):
        build_preprocessor(["num_imgs"], use_new_features=True)

    with pytest.raises(ValueError, match="n_components"):
        build_preprocessor(["num_imgs"], use_pca=True, n_components=1.2)


def test_feature_schema_requires_real_temporal_authorization_references():
    columns = ["num_imgs", "num_videos", "num_keywords"]
    with pytest.raises(ValueError, match="autorización temporal"):
        build_feature_schema(columns, {})

    references = {
        column: f"test-fixture: approved-source-for-{column}" for column in columns
    }
    schema = build_feature_schema(columns, references, use_new_features=True)

    assert schema["version"] == "rol2-v1"
    assert len(schema["derived_features"]) == len(AI_FEATURE_COLUMNS)
    assert all(
        column in SAFE_ORIGINAL_FEATURES
        for column in (feature["name"] for feature in schema["features"])
    )
    validate_feature_schema(schema)
