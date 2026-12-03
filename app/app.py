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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    FINAL_PIPELINE_PATH,
    METRICS_JSON_PATH,
    POPULARITY_THRESHOLD,
    SAMPLE_80_PATH,
    UCI_DATASET_URL,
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
            "Ejecutar `notebooks/03_modelado_evaluacion_official.ipynb` (Rol 3) para exportar el modelo."
        )
    else:
        st.success("Modelo serializado detectado. Rol 4: conectar formulario/CSV y validación de errores.")
