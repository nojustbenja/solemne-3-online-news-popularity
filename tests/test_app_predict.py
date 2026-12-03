"""Tests de las utilidades de predicción del dashboard (requisitos 9.3 y 9.4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from app.predict_utils import ALL_INPUT_COLUMNS, predict_frame, validate_raw_frame
from src.modeling import make_pipeline
from src.preprocessing import build_feature_schema, build_preprocessor


def _fila_valida() -> dict:
    fila = {c: 0 for c in ALL_INPUT_COLUMNS}
    fila.update(
        {
            "n_tokens_title": 6,
            "n_tokens_content": 500,
            "n_unique_tokens": 0.6,
            "n_non_stop_words": 0.7,
            "n_non_stop_unique_tokens": 0.5,
            "num_hrefs": 4,
            "num_self_hrefs": 1,
            "num_imgs": 1,
            "num_videos": 0,
            "num_keywords": 5,
            "average_token_length": 4.5,
            "data_channel_is_tech": 1,
            "weekday_is_monday": 1,
            "is_weekend": 0,
        }
    )
    return fila


def _pipeline() -> object:
    columns = list(ALL_INPUT_COLUMNS)
    schema = build_feature_schema(
        columns, {c: "fixture de prueba" for c in columns}, use_new_features=True
    )
    prep = build_preprocessor(columns, use_new_features=True)
    pipe = make_pipeline(
        columns,
        seed=20,
        estimator=DecisionTreeClassifier(max_depth=3, random_state=20),
        preprocessor=prep,
        feature_schema=schema,
    )
    rng = np.random.default_rng(20)
    filas = []
    for _ in range(60):
        fila = _fila_valida()
        fila["n_tokens_content"] = int(rng.integers(50, 1500))
        fila["num_imgs"] = int(rng.integers(0, 10))
        filas.append(fila)
    X = pd.DataFrame(filas)
    y = (X["n_tokens_content"] > 700).astype(int)
    pipe.fit(X, y)
    return pipe


def test_fila_valida_no_tiene_errores():
    assert validate_raw_frame(pd.DataFrame([_fila_valida()])) == []


def test_detecta_columnas_faltantes():
    df = pd.DataFrame([_fila_valida()]).drop(columns=["num_keywords"])
    errores = validate_raw_frame(df)
    assert any("num_keywords" in e for e in errores)


def test_detecta_valores_negativos():
    fila = _fila_valida()
    fila["num_imgs"] = -1
    assert any("negativos" in e for e in validate_raw_frame(pd.DataFrame([fila])))


def test_detecta_dos_canales():
    fila = _fila_valida()
    fila["data_channel_is_lifestyle"] = 1
    assert any("canal" in e for e in validate_raw_frame(pd.DataFrame([fila])))


def test_detecta_dia_incoherente():
    fila = _fila_valida()
    fila["weekday_is_monday"] = 0
    fila["weekday_is_friday"] = 1
    fila["is_weekend"] = 1
    assert any("is_weekend" in e for e in validate_raw_frame(pd.DataFrame([fila])))


def test_predict_devuelve_clase_y_probabilidad():
    pipe = _pipeline()
    preds, probas = predict_frame(pipe, pd.DataFrame([_fila_valida()]))
    assert preds.shape == (1,)
    assert int(preds[0]) in {0, 1}
    assert probas is not None and 0.0 <= probas[0] <= 1.0


def test_predict_rechaza_registro_imposible():
    pipe = _pipeline()
    fila = _fila_valida()
    fila["data_channel_is_bus"] = 1
    with pytest.raises(ValueError):
        predict_frame(pipe, pd.DataFrame([fila]))
