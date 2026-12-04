# Mapa de evidencias de Roles 1 y 3

## Cómo localizar y leer este mapa

**Numeración: posición de la celda desde 1, incluyendo celdas Markdown y de código**, no el número `In [n]` del kernel. Se verificó cada posición e ID con `nbformat` leyendo los dos archivos existentes; las celdas Markdown no tienen contador de ejecución. Se dan IDs para detectar desplazamientos si se edita el notebook. Algunos textos 2.1 del cuaderno 1 y 5.3 del cuaderno 3 fueron editados después de ejecutar, usando los resultados guardados; no se reejecutaron los notebooks por esas ediciones. La tabla siguiente preserva la evidencia **DEV histórica**; la muestra oficial del Rol 1 se detalla después. La verificación de integridad y sus límites aparecen en `docs/ROL3_AUDITORIA_PARTICIONES_RESULTADOS.md`.

| Requisito | Archivo y celda real (posición 1-based; ID) | Resultado o evidencia DEV | Estado y pendiente concreto |
|---|---|---|---|
| 1.1 | `notebooks/01_comprension_datos.ipynb`, celda 2, `e786515c` | Tres preguntas Business Understanding y tareas verificadas. | DEV, borrador; revisión académica humana. |
| 1.2 | Cuaderno 01, celda 3, `eda65ddb` | Medio digital y recursos de promoción limitados. | DEV; validar contexto con el equipo. |
| 1.3 | Cuaderno 01, celda 4, `27f92905` | Editor jefe y priorización de promoción/distribución, sin causalidad. | DEV; validar utilidad y costes editoriales. |
| 1.4 | Cuaderno 01, celda 5, `964e960a`; `.names` secciones 3 y 9 | Clasificación binaria y corte shares ≥ 1400 de uso previo, no universal. | DEV; mantener corte hasta decisión grupal legítima. |
| 1.5 | Cuaderno 01, celda 6, `4aff4e19`; `docs/ROL1_METODOLOGIA.md` | Recall+ ≥0,70 y F1 macro ≥0,65, registrados antes del entrenamiento. | DEV; falta ratificación grupal documentada. |
| 2.1 | Cuaderno 01, celda 7, `415d88a6` | Describe Data, Explore Data, Verify Data Quality; respuestas reales breves. | DEV; texto actualizado después de ejecución, revisión humana. |
| 2.2 | Cuaderno 01, celdas 8–9, `34fb2462`, `ad83c290`; `data/raw/OnlineNewsPopularity.names` | CSV 39.644 × 61 frente a 39.797 declaradas por UCI; 58 predictores, DOI y licencia. | DEV; aclarar si es relevante la discrepancia de registros ante el docente. |
| 2.3 | Cuaderno 01, celdas 10–11, `3283e983`, `62fdcc0e`; `data/processed/dev/variable_dictionary.csv` | Diccionario de 61 columnas, con descripción fuente y calidad. | DEV; verificar disponibilidad temporal y extracción con Rol 2. |
| 2.4 | Cuaderno 01, celdas 12–14, `553cab4e`, `c183d7b0`, `c7dd26c0`; `data/processed/dev/data_quality.csv`, `iqr_outliers.csv`, `eda_summary.json` y cinco PNG | 0 faltantes, 0 duplicados completos/URL, tres proporciones con anomalías, 5 gráficos reales. | DEV descriptivo; investigar valores fuera de rango sin eliminar automáticamente; IQR no prueba error. |
| 2.5 | Cuaderno 01, celda 15, `bfff6eee`; `.names` sección 4 | Noticias Mashable y estadísticas derivadas; el texto no se distribuye. | DEV; UCI consultado no declara explícitamente ausencia total de datos sintéticos; no afirmar certeza. |
| 2.6 | Cuaderno 01, celda 16, `9e96654c` | Medio único, antigüedad, falta de texto/promoción y exposición desigual. | DEV; contrastar relevancia y generalización para el caso oficial. |
| 2.7 | Cuaderno 01, celdas 17–18, `bc354262`, `a2ef748d`; `data/processed/dev/sample_80.csv`, `sample_metadata.json` y `sample_comparison.csv` | 31.715 filas; 14.792 clase 0 y 16.923 clase 1; IDs únicos; semilla 7319 y hash. | DEV; falta número de grupo, regeneración de muestra oficial, confirmación de procedencia. |
| 4.1 | `notebooks/03_modelado_evaluacion.ipynb`, celda 2, `0f1a970c` | Tres preguntas Modeling, tareas asociadas y respuestas preliminares. | DEV, borrador; revisión humana. |
| 4.2 | Cuaderno 03, celda 3, `742ae5d6`; `src/modeling.py` función `evaluate_binary_classifier` | F1 macro y recall+, métricas adicionales y umbrales propuestos. | DEV; ratificar criterio antes de OFFICIAL. |
| 4.3 | Cuaderno 03, celdas 4–5, `b74f196f`, `38c636bf`; `src/modeling_traceability.py` función `create_partition_plan` y `src/modeling.py` función `run_experiment` | Split reproducido 21.146/10.569; cinco folds de train reconstruidos sin grupos compartidos. | DEV; test 33,3249% por tres folds; no se guardaron IDs de folds originales. Acordar método y persistirlos antes de OFFICIAL. |
| 4.4 | Cuaderno 03, celdas 5–6 y 15, `38c636bf`, `bc547172`, `4aad8f3f`; `src/modeling.py`, `models/dev/cv_results.csv` | Dummy most_frequent y árbol gini profundidad 5, hoja 10; CV y test guardados. | DEV; faltan predicciones guardadas de ambos para auditoría independiente. |
| 4.5 | Cuaderno 03, celdas 5, 7 y 15, `38c636bf`, `e4a0a187`, `4aad8f3f`; `models/dev/cv_results.csv`, `metadata.json` | Búsqueda DEV limitada a dos configuraciones; bosque elegido, CV F1 macro 0,565867 ± 0,003442. | DEV; prueba interna de búsqueda no es evaluación oficial ni comparación anidada imparcial. |
| 4.6 | Cuaderno 03, celdas 8–9, `3e7a0a3c`, `f558dc3d`; `models/dev/leakage_audit.json`, `docs/ROL3_AUDITORIA_ATRIBUTOS.md` | 9 predictores DEV; 0 IDs/grupos reconstruidos compartidos; riesgo temporal pendiente. | DEV; nueve valores iguales no identifican necesariamente duplicados; validar corte temporal, extractor y guardar folds oficiales. |
| 5.1 | Cuaderno 03, celdas 10–11, `8217255d`, `12b06151`; `models/dev/model_comparison.csv` | Comparación Dummy, árbol y bosque en los mismos 10.569 registros de test. | DEV; solo el bosque tiene predicciones conservadas para recalcular resultados. |
| 5.2 | Cuaderno 03, celdas 12–13, `044dd734`, `c96612e1`; `models/dev/metrics.json`, `classification_report.csv`, `confusion_matrix.json`, `test_predictions.csv` | Bosque: matriz [[3090,1839],[2674,2966]], reportes, importancia y gráficas. Métricas y 10.569 predicciones verificadas. | DEV; importancia no causal; revisión editorial de costes y limitaciones. |
| 5.3 | Cuaderno 03, celdas 14–15, `58e03edc`, `4aad8f3f`; `models/dev/cv_results.csv` | Elegido bosque por CV, no por test; test recall+ 0,525887 y F1 macro 0,572938 no alcanzan ambos umbrales propuestos. | DEV; párrafo añadido después de ejecución con datos guardados. No declarar cumplimiento o fracaso oficial. |

## Actualización Rol 1 OFFICIAL — grupo 20

El cuaderno original DEV se preservó. Se ejecutó una copia del mismo cuaderno con `run_understanding(mode="OFFICIAL")` y se guardó en `notebooks/01_comprension_datos_official.ipynb`; conserva las mismas posiciones e IDs de celdas. Las celdas 9 (`ad83c290`) y 18 (`a2ef748d`) muestran fuente, muestra y metadatos oficiales; la celda 14 (`c7dd26c0`) muestra las figuras oficiales. La celda 17 (`bc354262`) identifica grupo y semilla 20. Evidencia adicional: `data/processed/official/sample_80.csv`, `sample_manifest.json` y `sample_comparison.csv`.

El manifiesto y los datos se regeneraron y verificaron sin reemplazo: 31.715 filas de 39.644, 14.792 clase 0 y 16.923 clase 1; 31.715 IDs originales únicos. SHA-256 muestra `082b4531c792e5742c5e01676ec4572da7444277db6cba76fdfc1b3053a95c38`. La misma distribución de clases que DEV no implica los mismos IDs. Los hashes no acreditan por sí solos la autoridad de una fuente. Esta actualización oficial corresponde únicamente al muestreo y EDA de Rol 1; no existe evaluación oficial del modelo.

## Pendientes transversales antes del entrenamiento OFFICIAL

1. El grupo 20 y muestra de Rol 1 están registrados; falta ratificar el criterio de éxito con fecha y referencia reales, a cargo del grupo.
2. El bloqueo contra DEV y la verificación determinista del manifiesto se implementaron y probaron con fixtures. La procedencia auténtica y la ratificación siguen requiriendo comprobación humana independiente.
3. Recibir transformador, decisión PCA, tres atributos nuevos y esquema autorizado del Rol 2. La infraestructura de esquema y nulos está preparada; la integración académica aún no existe. Véase `docs/ROL2_CONTRATO_INTEGRACION.md`.
4. Revisar la política futura de identidad por URL/ID y guardar IDs reales de train/test y folds; no elegir particiones por métricas. Confirmar disponibilidad y reproducibilidad de entradas antes de publicar.
5. Congelar metodología y criterio antes de experimentar, evaluar test oficial una sola vez y realizar revisión humana de informe y fuentes. La propuesta de calibración por OOF está documentada, no ejecutada.
