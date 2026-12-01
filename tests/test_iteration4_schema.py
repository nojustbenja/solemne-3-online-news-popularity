"""Contratos de esquema con fixtures artificiales, no resultados académicos."""
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

from src.modeling import make_pipeline


def schema():
    return {"version": "test-1", "features": [
        {"name": "num_imgs", "type": "number", "required": True,
         "missing": "impute", "minimum": 0, "temporal_authorized": True,
         "authorization_reference": "fixture"},
        {"name": "data_channel_is_tech", "type": "number", "required": False,
         "missing": "impute", "allowed_values": [0, 1], "temporal_authorized": True,
         "authorization_reference": "fixture"}],
        "excluded": ["shares", "is_popular", "url", "timedelta"],
        "derived_features": []}


def test_schema_accepts_optional_new_column_and_allows_imputation():
    model = make_pipeline(["num_imgs", "data_channel_is_tech"], 7319,
                          preprocessor=SimpleImputer(strategy="median"), feature_schema=schema())
    X = pd.DataFrame({"num_imgs": [1.0, np.nan, 3.0, 4.0], "data_channel_is_tech": [0., 1., 0., 1.]})
    transformed = model[:-1].fit_transform(X, [0, 1, 0, 1])
    assert transformed.shape == (4, 2)
    assert np.isfinite(transformed).all()


@pytest.mark.parametrize("name", ["shares", "is_popular", "url", "timedelta", "source_row_id", "kw_avg_avg", "invented_feature"])
def test_schema_rejects_forbidden_or_unknown_features(name):
    invalid = schema()
    invalid["features"][0]["name"] = name
    with pytest.raises(ValueError):
        make_pipeline([name, "data_channel_is_tech"], 7319, feature_schema=invalid)


def test_required_column_absent_and_prohibited_missing_rejected():
    s = schema()
    s["features"][0]["missing"] = "forbid"
    pipe = make_pipeline(["num_imgs", "data_channel_is_tech"], 7319, feature_schema=s)
    with pytest.raises(ValueError, match="obligatoria"):
        pipe[:-1].fit_transform(pd.DataFrame({"data_channel_is_tech": [1., 0.]}))
    with pytest.raises(ValueError, match="faltante"):
        pipe[:-1].fit_transform(pd.DataFrame({"num_imgs": [1., np.nan], "data_channel_is_tech": [0., 1.]}))


def test_schema_rejects_unapproved_temporal_fields_and_bad_domain():
    s = schema()
    s["features"][0]["temporal_authorized"] = False
    with pytest.raises(ValueError, match="temporal"):
        make_pipeline(["num_imgs", "data_channel_is_tech"], 7319, feature_schema=s)
    s = schema()
    pipe = make_pipeline(["num_imgs", "data_channel_is_tech"], 7319, feature_schema=s)
    with pytest.raises(ValueError, match="dominio"):
        pipe[:-1].fit_transform(pd.DataFrame({"num_imgs": [1.], "data_channel_is_tech": [3.]}))


def test_legacy_pipeline_cannot_accept_target_or_new_raw_columns_without_schema():
    for column in ("shares", "is_popular", "data_channel_is_tech"):
        with pytest.raises(ValueError):
            make_pipeline([column], 7319)


def test_permitted_null_cannot_pass_through_without_imputation():
    model = make_pipeline(["num_imgs", "data_channel_is_tech"], 7319,
                          preprocessor=FunctionTransformer(), feature_schema=schema())
    with pytest.raises(ValueError, match="imput"):
        model[:-1].fit_transform(pd.DataFrame({"num_imgs": [1., np.nan], "data_channel_is_tech": [0., 1.]}))


def test_imputer_is_fitted_only_on_each_training_fold():
    fits = []

    class RecordingImputer(SimpleImputer):
        def fit(self, X, y=None):
            fits.append(set(X.index))
            return super().fit(X, y)

    X = pd.DataFrame({"num_imgs": [1., np.nan, 3., 4., 5., np.nan, 7., 8.],
                      "data_channel_is_tech": [0., 1.] * 4})
    folds = [(np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])),
             (np.array([4, 5, 6, 7]), np.array([0, 1, 2, 3]))]
    pipeline = make_pipeline(["num_imgs", "data_channel_is_tech"], 20,
                             estimator=DecisionTreeClassifier(max_depth=1),
                             preprocessor=RecordingImputer(strategy="median"), feature_schema=schema())
    cross_val_score(pipeline, X, [0, 1] * 4, cv=folds)
    assert fits == [set(X.index[train]) for train, _ in folds]
    assert all(not (seen & set(X.index[valid])) for seen, (_, valid) in zip(fits, folds))
