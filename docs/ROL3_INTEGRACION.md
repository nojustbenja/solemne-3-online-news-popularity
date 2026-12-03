# Contrato de integración Rol 3 (provisional)

> **Actualización 2026-12-03:** el entrenamiento OFFICIAL ya se ejecutó con aprobación del grupo. Los avisos de «pendiente» o «no ejecutar» de este documento son históricos; el estado vigente está en `ROL3_ESTADO.md`, iteración 7.

Ampliación 2026-12-01: los roles 1 y 3 se desarrollan conjuntamente en esta rama local; Rol 2 conserva la responsabilidad de preprocesamiento definitivo y PCA. Existe una muestra oficial del grupo 20 para Rol 1, pero todos los resultados de modelado disponibles siguen siendo DEV; el criterio anterior al modelado sigue pendiente de ratificación grupal.

**Iteración 4:** el control valida grupo 20, muestra/manifiesto, criterio registrado y preprocesador clonable; rechaza DEV y sus copias. `run_experiment` añade un bloqueo explícito `ROLE2_INTEGRATION_APPROVED = False`, independiente del criterio, mientras no se revise la integración real de Rol 2. El esquema configurable admite campos adicionales aprobados y política explícita de nulos. **No ejecutar entrenamiento OFFICIAL:** el criterio real sigue pendiente y aún no se han entregado ni revisado las transformaciones del Rol 2. Un booleano, los hashes y un registro local no autentican independientemente la procedencia, el contrato ni el acuerdo humano.

Rol 1 debe proporcionar muestra oficial estratificada 80% con identificadores estables, objetivo shares/is_popular consistente con >=1400, número oficial del grupo, procedencia de muestra y criterio de éxito confirmado por escrito. Rol 2 debe entregar transformaciones sklearn clonables y reproducibles, compatibles con Pipeline, documentación de columnas originales y derivadas, decisión PCA y comparación con/sin nuevas variables usando mismas particiones y folds. No aceptar PCA, escalado o selección ajustados antes del split o sobre toda la muestra.

DEV usa únicamente datos UCI reales locales y preprocesamiento provisional separado; nunca suplir dependencias oficiales con datos DEV. Las rutas oficiales y provisionales deben estar separadas. El pipeline serializado incorpora preprocesamiento y clasificador; esquema versionado detalla columnas, tipos y rangos conocidos. Para Rol 4: validar registro completo, retornar clase (0 no popular, 1 popular) y predict_proba cuando exista; no imputar columnas ausentes silenciosamente. No cargar joblib de fuentes no confiables. Rol 5 consume métricas, matriz de confusión, CV, auditoría, metadatos y evidencia localizada del notebook.

Transición: incorporar entregables R1/R2 verificados, contrastar contratos temporales/duplicados, fijar semilla oficial y criterio, ejecutar nuevamente en OFFICIAL, examinar CV y una única prueba reservada y entregar pipeline/metadata/schema/métricas con trazabilidad. No se ha ejecutado entrenamiento oficial.

## Rutas e inferencia
Los artefactos DEV históricos permanecen en `models/dev/`. Las ejecuciones futuras usan directorios nuevos `models/<dev|official>/runs/<execution_id>/` para no sobrescribirlos. Además de pipeline, métricas y gráficas, se exportan `partition_assignments.csv`, `cv_folds.csv`, `partition_metadata.json` y `predictions_all_models.csv`; cada predicción conserva ID original, clase real/predicha, probabilidad, modelo e ID de ejecución. No se fabricaron predicciones de Dummy o árbol para el DEV histórico. Solo cargar joblib de procedencia confiable. El esquema configurado define campos requeridos, opcionales y derivados, tipos, dominios y nulos; la primera clase es 0, la segunda 1. La disponibilidad real y extracción de texto requieren revisión.

DEV sigue usando `data/processed/dev/sample_80.csv` y su metadata histórica, con semilla 7319. OFFICIAL usa la muestra `data/processed/official/sample_80.csv`, `sample_manifest.json` y grupo/semilla 20; `src/sampling.py` regenera IDs y datos desde el CSV original y compara hashes, distribución y versión. `source_row_id` se preserva como índice original. La interfaz futura `run_experiment(mode="OFFICIAL", group_number=20, official_sample=..., sample_manifest=..., criterion_path=..., preprocessor=..., feature_schema=...)` también exige un preprocesador clonable y un esquema explícitamente autorizado. `docs/CRITERIO_EXITO.json` está pendiente; `confirmed=True` en un diccionario ya no es suficiente. La aprobación y fuente oficial deben ser revisadas por humanos.

## Verificación local sin repetir experimentos
Usar el CSV UCI y el entorno `.venv` ya existentes; no descargar ni sobrescribir los resultados DEV históricos. Las pruebas usan únicamente fixtures artificiales aislados:

```sh
TMPDIR="$HOME/.hermes/cache/scratch" MPLCONFIGDIR="$HOME/.hermes/cache/scratch/matplotlib" .venv/bin/python -m pytest tests -q
.venv/bin/python -c 'from pathlib import Path; from src.sampling import verify_sample; from src.config import RAW_CSV_PATH; d=Path("data/processed/official"); f=verify_sample(RAW_CSV_PATH,d/"sample_80.csv",d/"sample_manifest.json",expected_mode="OFFICIAL",expected_seed=20,expected_group_number=20,group_confirmed=True); print(len(f),f.is_popular.value_counts().sort_index().to_dict())'
```

La ejecución descriptiva oficial del Rol 1 quedó en `notebooks/01_comprension_datos_official.ipynb` y no modifica la copia DEV. No repetir cuadernos ni entrenamientos para cambios documentales; no iniciar modelado OFFICIAL hasta satisfacer los bloqueos reales.
