"""Dashboard Interactivo — Online News Popularity (Solemne III, Rol 4)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# Ensure project root is on sys.path when launched via `streamlit run app/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
for _p in (PROJECT_ROOT, APP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.config import (  # noqa: E402
    FINAL_PIPELINE_PATH,
    METRICS_JSON_PATH,
    POPULARITY_THRESHOLD,
    SAMPLE_80_PATH,
    UCI_DATASET_URL,
)
from predict_utils import (  # noqa: E402
    ALL_INPUT_COLUMNS,
    INPUT_GROUPS,
    predict_frame,
    validate_raw_frame,
)


st.set_page_config(
    page_title="Online News Popularity — Solemne III",
    page_icon="📰",
    layout="wide",
)

st.title("📰 Predicción de Popularidad de Noticias Online")
st.caption(
    f"Solemne III — Introducción a la Ciencia de Datos | Fuente: "
    f"[UCI Online News Popularity]({UCI_DATASET_URL}) | Umbral de popularidad: "
    f"`shares >= {POPULARITY_THRESHOLD}`"
)

tab_overview, tab_eval, tab_predict = st.tabs(
    [
        "1. Contexto y Exploración (9.6)",
        "2. Resultados del Modelo (9.2)",
        "3. Predecir Nuevo Registro (9.3–9.4)",
    ]
)

with tab_overview:
    st.subheader("Contexto, fuente y exploración interactiva")
    st.markdown(
        "Explora cómo se distribuyen los shares según el día de publicación. "
        "Usa el límite para ajustar el rango del gráfico y el selector para "
        "comparar fines de semana con días hábiles.\n\n"
        "**Hallazgo (muestra oficial, 31.715 artículos):** los artículos de fin de "
        "semana son populares (`shares >= 1.400`) en el **71,4 %** de los casos, frente "
        "al **50,7 %** en día de semana; la mediana de shares es 1.900 vs 1.400. "
        "**Implicación para la decisión editorial:** conviene priorizar la publicación "
        "o la promoción en fin de semana; para un artículo concreto, la pestaña 2 "
        "informa la predicción del modelo. Patrón descriptivo, no causal."
    )

    if SAMPLE_80_PATH.exists():
        df_sample = pd.read_csv(SAMPLE_80_PATH)
        st.success(f"Muestra 80 % cargada correctamente: {len(df_sample):,} registros.")
        col1, col2 = st.columns(2)
        with col1:
            max_shares = st.slider(
                "Límite superior de shares para visualizar distribución",
                min_value=1000,
                max_value=20000,
                value=10000,
                step=500,
            )
        with col2:
            only_weekend = st.selectbox(
                "Filtrar por día de publicación",
                options=["Todos", "Fin de semana", "Día de semana"],
            )
        filtered = df_sample[df_sample["shares"] <= max_shares]
        if only_weekend == "Fin de semana" and "is_weekend" in filtered.columns:
            filtered = filtered[filtered["is_weekend"] == 1]
        elif only_weekend == "Día de semana" and "is_weekend" in filtered.columns:
            filtered = filtered[filtered["is_weekend"] == 0]

        popular_pct = (
            (filtered["shares"] >= POPULARITY_THRESHOLD).mean() * 100
            if not filtered.empty
            else 0
        )

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Artículos filtrados", f"{len(filtered):,}")
        metric2.metric("Populares", f"{popular_pct:.1f}%")
        metric3.metric(
            "Mediana de shares",
            f"{filtered['shares'].median():,.0f}" if not filtered.empty else "—",
        )

        fig = px.histogram(
            filtered,
            x="shares",
            nbins=40,
            title="Distribución de shares (muestra filtrada)",
            labels={"shares": "Cantidad de shares", "count": "Artículos"},
        )
        st.plotly_chart(fig, width="stretch")
    else:
        st.warning(
            "Aún no existe `data/processed/official/sample_80.csv`. "
            "Ejecutar `python scripts/make_official_sample.py` para generarla."
        )

with tab_eval:
    st.subheader("Métricas del modelo elegido sobre conjunto de prueba")
    if METRICS_JSON_PATH.exists():
        metrics = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
        if isinstance(metrics.get("test"), dict):
            metrics = {k: v for k, v in metrics.items() if k != "test"} | metrics["test"]
        faltan = [
            k
            for k in ("precision_pos", "recall_pos", "f1_pos", "roc_auc")
            if k not in metrics
        ]
        if faltan:
            st.warning(
                f"`models/metrics.json` no trae las claves planas {faltan}. "
                "Publicar con `publish_final_artifacts` (Rol 3), que las aplana."
            )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Precision (Popular)", f"{metrics.get('precision_pos', 0):.3f}")
        c2.metric("Recall (Popular)", f"{metrics.get('recall_pos', 0):.3f}")
        c3.metric("F1 (Popular)", f"{metrics.get('f1_pos', 0):.3f}")
        c4.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
        nombres = ["Precision", "Recall", "F1", "ROC-AUC"]
        valores = [
            metrics.get("precision_pos", 0),
            metrics.get("recall_pos", 0),
            metrics.get("f1_pos", 0),
            metrics.get("roc_auc", 0),
        ]
        fig_metrics = px.bar(
            x=nombres,
            y=valores,
            labels={"x": "Métrica", "y": "Valor"},
            title="Métricas del modelo en el conjunto de prueba",
        )
        fig_metrics.update_yaxes(range=[0, 1])
        st.plotly_chart(fig_metrics, width="stretch")
        st.json(metrics)
    else:
        st.warning(
            "Aún no existe `models/metrics.json`. "
            "Ejecutar `notebooks/03_modelado_evaluacion_official.ipynb` (Rol 3) para generarlo."
        )

with tab_predict:
    st.subheader("Predicción de un nuevo artículo (CSV o formulario)")
    if not FINAL_PIPELINE_PATH.exists():
        st.warning(
            "Aún no existe `models/final_pipeline.joblib`. "
            "Ejecutar `notebooks/03_modelado_evaluacion_official.ipynb` (Rol 3) "
            "y publicar con `publish_final_artifacts`."
        )
    else:
        try:
            import joblib

            pipeline = joblib.load(FINAL_PIPELINE_PATH)
            st.success("Pipeline del modelo cargado correctamente.")
        except Exception as exc:  # noqa: BLE001
            pipeline = None
            st.error(
                f"No se pudo cargar `{FINAL_PIPELINE_PATH.name}`: {exc}. "
                "Regenerarlo con el cuaderno oficial (Rol 3)."
            )
        if pipeline is not None:
            modo = st.radio(
                "Fuente del registro",
                ["Formulario", "Carga de CSV"],
                horizontal=True,
                key="modo_fuente",
            )
            if modo == "Carga de CSV":
                archivo = st.file_uploader(
                    "CSV con las 25 columnas de entrada (ver esquema abajo)",
                    type=["csv"],
                    key="csv_articulo",
                )
                if archivo is not None:
                    try:
                        df_in = pd.read_csv(archivo)
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"No se pudo leer el CSV: {exc}")
                    else:
                        errores = validate_raw_frame(df_in)
                        if errores:
                            for error in errores:
                                st.error(f"Registro inválido: {error}")
                            st.info(
                                "Corrija el archivo y vuelva a cargarlo; "
                                "la app sigue funcionando."
                            )
                        else:
                            try:
                                preds, probas = predict_frame(pipeline, df_in)
                            except ValueError as exc:
                                st.error(f"Registro inválido: {exc}")
                            else:
                                st.success(
                                    f"Predicciones generadas para {len(df_in)} registro(s)."
                                )
                                resultado = df_in.loc[:, ALL_INPUT_COLUMNS].copy()
                                resultado["prediccion"] = [
                                    "Popular" if p == 1 else "No popular" for p in preds
                                ]
                                if probas is not None:
                                    resultado["probabilidad_popular"] = probas.round(3)
                                st.dataframe(resultado)
            else:
                with st.form("form_nuevo_articulo"):
                    st.markdown(
                        "Complete los metadatos del borrador **antes de publicarlo**. "
                        "Las 3 variables derivadas con IA las calcula el pipeline."
                    )
                    conteos = [
                        ("n_tokens_title", "Tokens en el título", 6),
                        ("n_tokens_content", "Tokens en el contenido", 800),
                        ("num_hrefs", "Enlaces externos", 5),
                        ("num_self_hrefs", "Autoenlaces", 2),
                        ("num_imgs", "Imágenes", 1),
                        ("num_videos", "Videos", 0),
                        ("num_keywords", "Palabras clave", 5),
                    ]
                    proporciones = [
                        ("n_unique_tokens", "Proporción de tokens únicos", 0.6),
                        ("n_non_stop_words", "Proporción de palabras no vacías", 0.7),
                        ("n_non_stop_unique_tokens", "Proporción de no vacías únicas", 0.5),
                    ]
                    valores: dict[str, float] = {}
                    cols = st.columns(3)
                    for i, (campo, etiqueta, defecto) in enumerate(conteos):
                        with cols[i % 3]:
                            valores[campo] = st.number_input(
                                etiqueta,
                                min_value=0,
                                value=defecto,
                                step=1,
                                key=f"inp_{campo}",
                            )
                    for i, (campo, etiqueta, defecto) in enumerate(proporciones):
                        with cols[i % 3]:
                            valores[campo] = st.number_input(
                                etiqueta + " (0–1)",
                                min_value=0.0,
                                max_value=1.0,
                                value=defecto,
                                step=0.01,
                                key=f"inp_{campo}",
                            )
                    avg_len = st.number_input(
                        "Largo promedio de palabra (average_token_length)",
                        min_value=0.0,
                        value=4.5,
                        step=0.1,
                        key="inp_avg_len",
                    )
                    canal = st.selectbox(
                        "Canal editorial (máx. 1)",
                        [
                            "Ninguno",
                            "lifestyle",
                            "entertainment",
                            "bus",
                            "socmed",
                            "tech",
                            "world",
                        ],
                        key="sel_canal",
                    )
                    dia = st.selectbox(
                        "Día de publicación programado",
                        [
                            "monday",
                            "tuesday",
                            "wednesday",
                            "thursday",
                            "friday",
                            "saturday",
                            "sunday",
                        ],
                        key="sel_dia",
                    )
                    enviado = st.form_submit_button("Predecir")
                if enviado:
                    fila = {c: 0 for c in ALL_INPUT_COLUMNS}
                    fila.update(valores)
                    fila["average_token_length"] = avg_len
                    if canal != "Ninguno":
                        fila[f"data_channel_is_{canal}"] = 1
                    fila[f"weekday_is_{dia}"] = 1
                    fila["is_weekend"] = int(dia in {"saturday", "sunday"})
                    df_in = pd.DataFrame([fila])
                    errores = validate_raw_frame(df_in)
                    if errores:
                        for error in errores:
                            st.error(f"Registro inválido: {error}")
                        st.info(
                            "Corrija los campos y vuelva a enviar; la app sigue funcionando."
                        )
                    else:
                        try:
                            preds, probas = predict_frame(pipeline, df_in)
                        except ValueError as exc:
                            st.error(f"Registro inválido: {exc}")
                        else:
                            etiqueta = "Popular" if int(preds[0]) == 1 else "No popular"
                            if probas is not None:
                                st.success(
                                    f"Predicción: **{etiqueta}** "
                                    f"(probabilidad de popularidad {probas[0]:.1%})"
                                )
                            else:
                                st.success(f"Predicción: **{etiqueta}**")
                            st.caption(
                                f"Criterio del modelo: popular si "
                                f"`shares >= {POPULARITY_THRESHOLD}`. Los shares reales "
                                "solo se conocen después de publicar."
                            )
    with st.expander("Esquema de entrada (25 columnas)"):
        for grupo, columnas in INPUT_GROUPS.items():
            st.markdown(f"**{grupo}**")
            st.code(", ".join(columnas))
