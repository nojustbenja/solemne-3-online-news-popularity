"""Tests del dashboard con `streamlit.testing.v1.AppTest`.

Cubren lo que la rúbrica pide de la app desplegada: las tres pestañas renderizan
(9.2, 9.3-9.4, 9.6), la pestaña 2 lee métricas reales de `models/metrics.json`,
el formulario predice, un CSV inválido muestra un error claro sin traceback y el
hallazgo escrito en la pestaña 1 cuadra con el CSV versionado del dashboard.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import DASHBOARD_SHARES_PATH, METRICS_JSON_PATH, POPULARITY_THRESHOLD

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app" / "app.py"

COLUMNAS_ARTICULO = [
    "n_tokens_title",
    "n_tokens_content",
    "n_unique_tokens",
    "n_non_stop_words",
    "n_non_stop_unique_tokens",
    "num_hrefs",
    "num_self_hrefs",
    "num_imgs",
    "num_videos",
    "num_keywords",
    "average_token_length",
    "data_channel_is_lifestyle",
    "data_channel_is_entertainment",
    "data_channel_is_bus",
    "data_channel_is_socmed",
    "data_channel_is_tech",
    "data_channel_is_world",
    "weekday_is_monday",
    "weekday_is_tuesday",
    "weekday_is_wednesday",
    "weekday_is_thursday",
    "weekday_is_friday",
    "weekday_is_saturday",
    "weekday_is_sunday",
    "is_weekend",
]
FILA_ARTICULO = [
    6, 500, 0.6, 0.7, 0.5, 4, 1, 1, 0, 5, 4.5,
    0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0,
]


def _app() -> AppTest:
    at = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at.run()
    return at


def _num(valor: float, decimales: int = 4) -> str:
    """Mismo formato con coma decimal que usa la app."""
    return f"{valor:.{decimales}f}".replace(".", ",")


def _tabla(at: AppTest, columna: str) -> pd.DataFrame:
    for elemento in at.dataframe:
        if columna in elemento.value.columns:
            return elemento.value
    raise AssertionError(f"Ninguna tabla renderizada tiene la columna {columna}")


def _csv_articulo(fila: list[float]) -> bytes:
    return (
        ",".join(COLUMNAS_ARTICULO)
        + "\n"
        + ",".join(str(v) for v in fila)
        + "\n"
    ).encode("utf-8")


def test_las_tres_pestanas_renderizan_sin_excepciones():
    at = _app()
    assert not at.exception
    assert len(at.tabs) == 3
    etiquetas = " ".join(t.label for t in at.tabs)
    assert "9.6" in etiquetas and "9.2" in etiquetas and "9.3" in etiquetas
    assert any("Datos de exploración cargados" in s.value for s in at.success)
    assert any("Pipeline del modelo cargado" in s.value for s in at.success)


def test_pestana_2_muestra_metricas_distintas_de_cero():
    at = _app()
    metrics = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
    tabla = _tabla(at, "Valor en test")
    assert "F1 macro" in set(tabla["Indicador"])
    valores = [float(v.replace(",", ".")) for v in tabla["Valor en test"]]
    assert len(valores) == 7
    assert all(valor > 0 for valor in valores), valores
    f1_macro = tabla.loc[tabla["Indicador"] == "F1 macro", "Valor en test"].iloc[0]
    assert f1_macro == _num(metrics["f1_macro"])
    precision_pos = tabla.loc[
        tabla["Indicador"] == "Precision (clase popular)", "Valor en test"
    ].iloc[0]
    assert precision_pos == _num(metrics["precision_pos"])


def test_pestana_2_informa_el_criterio_de_exito_como_no_cumplido():
    at = _app()
    metrics = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
    criterio = json.loads(
        (PROJECT_ROOT / "docs" / "CRITERIO_EXITO.json").read_text(encoding="utf-8")
    )
    texto = " ".join(error.value for error in at.error)
    assert "Criterio de éxito: **No cumplido**" in texto
    assert metrics["f1_macro"] < criterio["f1_macro"]
    assert metrics["recall_pos"] < criterio["recall_pos"]
    assert f"F1 macro {_num(metrics['f1_macro'])} vs {_num(criterio['f1_macro'], 2)}" in texto
    assert (
        f"recall de la clase popular {_num(metrics['recall_pos'])} vs "
        f"{_num(criterio['recall_pos'], 2)}"
    ) in texto
    tabla_criterio = _tabla(at, "Estado")
    assert set(tabla_criterio["Estado"]) == {"No alcanzado"}


def test_formulario_devuelve_una_prediccion():
    at = _app()
    at.number_input(key="inp_n_tokens_content").set_value(900)
    at.selectbox(key="sel_canal").set_value("tech")
    at.selectbox(key="sel_dia").set_value("saturday")
    at.button[0].click().run()
    assert not at.exception
    predicciones = [s.value for s in at.success if s.value.startswith("Predicción:")]
    assert len(predicciones) == 1
    assert "Popular" in predicciones[0]


def test_csv_valido_devuelve_predicciones():
    at = _app()
    at.radio(key="modo_fuente").set_value("Carga de CSV").run()
    at.file_uploader(key="csv_articulo").set_value(
        ("articulo.csv", _csv_articulo(FILA_ARTICULO), "text/csv")
    ).run()
    assert not at.exception
    assert any(
        "Predicciones generadas para 1 registro" in s.value for s in at.success
    )


def test_csv_invalido_muestra_error_sin_traceback():
    at = _app()
    at.radio(key="modo_fuente").set_value("Carga de CSV").run()
    at.file_uploader(key="csv_articulo").set_value(
        ("articulo.csv", b"shares,dia\n1000,lunes\n", "text/csv")
    ).run()
    assert not at.exception
    errores = [e.value for e in at.error]
    assert any(e.startswith("Registro inválido") for e in errores)
    assert any("Faltan columnas obligatorias" in e for e in errores)
    assert not any("Traceback" in e for e in errores)
    assert any("la app sigue funcionando" in i.value for i in at.info)


def test_hallazgo_de_la_pestana_1_cuadra_con_los_datos_versionados():
    df = pd.read_csv(DASHBOARD_SHARES_PATH)
    assert set(df.columns) == {"shares", "is_weekend"}
    fin_de_semana = df[df["is_weekend"] == 1]["shares"]
    dia_habil = df[df["is_weekend"] == 0]["shares"]
    pct_fin = (fin_de_semana >= POPULARITY_THRESHOLD).mean() * 100
    pct_habil = (dia_habil >= POPULARITY_THRESHOLD).mean() * 100
    assert round(pct_fin, 1) == 71.4
    assert round(pct_habil, 1) == 50.7
    assert fin_de_semana.median() == 1900
    assert dia_habil.median() == 1400
    assert len(df) == 31715

    texto = " ".join(m.value for m in _app().markdown)
    assert f"{pct_fin:.1f} %".replace(".", ",") in texto
    assert f"{pct_habil:.1f} %".replace(".", ",") in texto
    assert f"{fin_de_semana.median():,.0f}".replace(",", ".") in texto
    assert f"{dia_habil.median():,.0f}".replace(",", ".") in texto
    assert f"{len(df):,}".replace(",", ".") in texto


def test_el_script_rechaza_una_muestra_que_no_coincide_con_el_manifiesto(tmp_path):
    from scripts.make_dashboard_data import build_dashboard_shares

    muestra = tmp_path / "sample_80.csv"
    muestra.write_text("shares,is_weekend\n1000,0\n", encoding="utf-8")
    manifiesto = tmp_path / "sample_manifest.json"
    manifiesto.write_text(
        json.dumps({"sample_sha256": "0" * 64, "sample_size": 1}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="SHA-256"):
        build_dashboard_shares(muestra, manifiesto, tmp_path / "dashboard_shares.csv")
