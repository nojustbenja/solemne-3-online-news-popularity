# Mapa de evidencias para el informe y el video

Cifras tomadas de los cuadernos oficiales ejecutados y verificadas en `main` (commit `fe2d1f1`, 2026-12-04).
Las celdas se numeran 1..N contando markdown y código, como las muestra Jupyter. Si un cuaderno se
vuelve a ejecutar o se le agregan celdas, revisar esta tabla antes de citarla.

Cuaderno 1 = `notebooks/01_comprension_datos_official.ipynb` · Cuaderno 2 = `notebooks/02_preparacion_datos.ipynb` ·
Cuaderno 3 = `notebooks/03_modelado_evaluacion_official.ipynb`

## Cuaderno 1 (requisitos 1.1–2.7)

| Celda | Contenido | Cifras clave |
| :--- | :--- | :--- |
| 2 | 1.1 Preguntas Business Understanding | 3 preguntas con tarea CRISP-DM |
| 3–5 | 1.2 contexto, 1.3 usuario (editor jefe), 1.4 pregunta | Clasificación binaria `shares ≥ 1400` |
| 6 | 1.5 Criterio de éxito | Recall popular ≥ 0,70 y F1 macro ≥ 0,65; Dummy F1 macro ≈ 0,35 |
| 7 | 2.1 Preguntas Data Understanding | — |
| 8 | 2.2 Ficha UCI | DOI 10.24432/C5NS3V, 2015, CC BY 4.0, Fernandes, Vinagre, Cortez (y Sernadela en la ficha) |
| 9 | Forma real del CSV | 39.644 filas × 61 columnas (UCI declara 39.797 y 58 predictores) |
| 11 | 2.3 Diccionario completo | 61 variables con tipo, descripción y % faltantes |
| 13 | 2.4 Calidad | 0 faltantes en 61 columnas; 0 filas, URL o predictores duplicados; IQR 1,5: 39 de 46 variables con atípicos (p. ej. `num_imgs` 19,4 %, `shares` 11,5 %); objetivo: 21.154 populares (53,4 %) y 18.490 no populares (46,6 %) |
| 14 | 2.4 Cinco gráficos con interpretación | Distribución de shares (mediana 1.400, máx. 843.300), clases, canal (6.134 sin canal), día (sábado 74,5 % populares), muestra vs población |
| 15 | 2.5 Sintético | "No informado" con cita UCI/.names |
| 16 | 2.6 Limitaciones | 5 limitaciones |
| 17–18 | 2.7 Muestra 80 % | Estratificada por `is_popular`, semilla 20: 31.715 filas (14.792 / 16.923); diferencia máx. 0,0003 p.p. |

Dato complementario para 7.1 (`data/processed/official/day_popularity.csv`, población completa): sábado 74,5 % y
domingo 68,7 % de artículos populares, frente a 48,7–54,6 % de lunes a viernes.

## Cuaderno 2 (requisitos 3.1–3.6)

| Celda | Contenido | Cifras clave |
| :--- | :--- | :--- |
| 3 | 3.1 Preguntas Data Preparation | — |
| 4 | Partición y variables | Train 22.200, holdout 9.515, 5 folds; 46 candidatas → 25 aprobadas |
| 6 | 3.2 Tabla de transformaciones | 9 pasos con filas y variables antes/después (62 → 46 → 25 → 28 variables; 0 filas eliminadas) |
| 7–8 | 3.4 Prompt y variables IA | `total_media_items`, `video_share_of_media`, `media_items_per_keyword` |
| 10 | 3.3/3.4 CV en los mismos folds | F1 macro: base 0,6371, con IA 0,6360, base+PCA 0,6265, IA+PCA 0,6250 |
| 11 | Deltas por fold y PCA | Delta F1 con IA entre −0,0056 y +0,0005; PCA 13 componentes (80,4 %) / 14 (82,8 %) |
| 12 | Interpretación 3.3 y 3.4 | Variables IA sin mejora medible; PCA no se usa |
| 13 | 3.5 Decisiones críticas | Excluir históricas `kw_*`/`self_reference_*`; no eliminar atípicos; escalado/PCA en fold |
| 14 | 3.6 Cambios | Sin cambios en pregunta ni criterio |

## Cuaderno 3 (requisitos 4.1–5.3)

| Celda | Contenido | Cifras clave |
| :--- | :--- | :--- |
| 2 | 4.1 Preguntas Modeling | — |
| 3 | 4.2 Técnica y métricas | F1 macro (selección) y recall popular |
| 5–6 | 4.3 Validación | 70/30 estratificado, semilla 20, CV 5 folds estratificada; run `official-20261203T204345Z-47680b95` |
| 7–8 | 4.4 Línea base (CV) | Dummy 0,3479; árbol (`max_depth=5`) 0,6273 |
| 9–10 | 4.5 Random Forest | 12 combinaciones; elegido `n_estimators=200, max_depth=10, min_samples_leaf=2, max_features=0.5, class_weight=balanced`; F1 macro CV 0,6395 |
| 11–12 | 4.6 Fuga | 0 IDs y 0 URL compartidas; **103 filas de prueba (1,08 %) con vector idéntico en train**, todas con `n_tokens_content = 0`; sin ellas F1 macro 0,6490 y recall 0,6762 (no inflan) |
| 14 | 5.1 Comparación en prueba | RF: accuracy 0,6504, F1 macro 0,6485, recall 0,6791, precisión 0,6702, ROC-AUC 0,6925; árbol: F1 macro 0,6330, recall 0,6610; Dummy F1 macro 0,3479 |
| 16 | 5.2 Matriz y métricas por clase | TN 2.741, FP 1.697, FN 1.629, TP 3.448; No popular P 0,6272 R 0,6176 F1 0,6224; Popular P 0,6702 R 0,6791 F1 0,6746; importancia: canal world 0,066, entertainment 0,055, `num_imgs` 0,023, canal bus 0,022, `is_weekend` 0,019 |
| 18–19 | 5.3 Elección y criterio | Random Forest; no cumple: F1 macro −0,0015 y recall −0,0209 respecto de la meta |
| 21 | Publicación al dashboard | `models/final_pipeline.joblib` y `models/metrics.json` coinciden con la ejecución |

## Dashboard

- URL pública: https://solemne-3-online-news-popularity-qnzzhpcv2sq2ugrrmr3happ.streamlit.app/
  (respuesta 200 a un visitante anónimo con cookies, comprobado el 2026-12-04).
- Archivos de demostración para 9.3/9.4: `app/ejemplos/registros_validos.csv` (3 artículos del conjunto de
  prueba: probabilidad 0,88, 0,21 y 0,50), `app/ejemplos/registros_invalidos.csv` (valor negativo, texto en
  columna numérica, dos canales) y `app/ejemplos/registro_incompleto.csv` (falta `num_videos`).
- Hallazgo del dashboard (muestra oficial): fin de semana 71,4 % populares vs 50,7 % día de semana; medianas 1.900 vs 1.400.
