# Guía rápida para Rol 2 (Guille): preparación de datos

Resumen del contrato largo (`ROL2_CONTRATO_INTEGRACION.md`). Con esto alcanza para empezar hoy.

## 1. Dejar todo listo

```bash
python -m src.data_loader                 # descarga data/raw/OnlineNewsPopularity.csv
python scripts/make_official_sample.py    # regenera y verifica la muestra oficial (31.715 filas, semilla 20)
```

La muestra canónica está en `data/processed/official/sample_80.csv`; los CSV
raw y la muestra no se versionan. No usar `data/processed/sample_80.csv` ni
crear una partición distinta para este cuaderno.
Las versiones de pandas y scikit-learn están fijadas en `requirements.txt`
para reproducir los bytes y la procedencia del manifiesto oficial.

## 2. Cargar la muestra y la partición train/test

```python
import hashlib
import pandas as pd
from src.config import PROCESSED_DATA_DIR, GROUP_NUMBER
from src.modeling_traceability import create_partition_plan
from src.feature_schema import SAFE_ORIGINAL_FEATURES

path = PROCESSED_DATA_DIR / "official" / "sample_80.csv"
sample = pd.read_csv(path).set_index("source_row_id")
sample_hash = hashlib.sha256(path.read_bytes()).hexdigest()
plan = create_partition_plan(sample, GROUP_NUMBER, sample_hash)

train = sample.loc[plan["train_ids"]]      # 22.200 filas: todo el ajuste va aquí
test_ids = plan["test_ids"]                # no leer X_test ni evaluar test en fase 3
folds = plan["folds"]                      # 5 folds de CV sobre train, con grupos
features = [c for c in sample.columns if c in SAFE_ORIGINAL_FEATURES]  # 46 variables
```

El plan reserva test y conserva IDs/grupos; la fase 3 trabaja únicamente con
`train` y sus folds. `shares`, `is_popular`, `url`, `timedelta` y
`source_row_id` nunca entran como variables. Las 12 columnas `kw_*` y
`self_reference_*` quedan fuera por riesgo de fuga. Las 46 columnas restantes
son candidatas técnicas, no una aprobación temporal automática: revisar
`docs/ROL3_AUDITORIA_ATRIBUTOS.md`. En particular, no usar LDA ni sentimiento
hasta demostrar extracción previa y reproducible.

## 3. Qué entregar (requisitos 3.1 a 3.6)

Archivos tuyos: `notebooks/02_preparacion_datos.ipynb` y `src/preprocessing.py`.

| Req. | Qué hacer |
|---|---|
| 3.1 | 3 preguntas CRISP-DM de *Data Preparation*, cada una con su tarea de la guía y respuesta de hasta 3 líneas. |
| 3.2 | Tabla de transformaciones: qué se hizo, por qué, y filas/columnas antes y después. Incluye `url`/`timedelta` excluidas de X y las 12 `kw_*`/`self_reference_*` excluidas. No eliminar filas silenciosamente. |
| 3.3 | PCA sobre las variables numéricas **ajustado solo dentro de cada fold de train**: varianza acumulada y n.º de componentes para ≥ 80 %. Decide si se usa en el modelo y justifícalo. |
| 3.4 | Al menos 3 variables nuevas hechas con ayuda de IA, calculadas **fila por fila** (sin estadísticas globales). Muestra su aporte: F1 macro en CV con y sin ellas, con los mismos `folds`, o importancia de variables. Registra la consulta completa y revisión humana. |
| 3.5 | Al menos 2 decisiones de preparación que cambian los resultados (atípicos, balanceo, escalado, LDA/sentimiento disponibles antes de publicar) con su justificación. |
| 3.6 | Declara si la pregunta o el criterio de éxito cambiaron. Si no, escribe "sin cambios". |

## 4. Reglas anti-fuga (requisito 4.6)

- Imputación, escalado y PCA se ajustan solo con `train`, dentro de cada fold. Usa `Pipeline`/`ColumnTransformer`.
- No mires `test` para decidir nada.
- `build_preprocessor(feature_cols)` debe devolver un transformador **sin ajustar** que se pueda clonar (`sklearn.base.clone`). Rol 3 lo conecta al modelo.
- La comparación de variables es diagnóstica y apareada. Si se usa para seleccionar configuración, hay que reservar una validación interna independiente o usar validación anidada; nunca seleccionar con test.
- `src/config.py` mantiene `ROLE2_INTEGRATION_APPROVED = False` hasta que el equipo revise el código, esquema y disponibilidad temporal. No entrenar OFFICIAL desde el cuaderno de Rol 2.

## 5. Referencia para comparar

Los valores históricos DEV (semilla 7319) son solo referencia y no deben repetirse. El criterio registrado es recall positivo ≥ 0,70 y F1 macro ≥ 0,65; confirmar el acuse del grupo antes de la ejecución OFFICIAL.

## 6. Cuando termines

Avisa a Simón (Rol 3) y a Vicente (Rol 1). Tras la revisión conjunta del transformador, esquema y disponibilidad temporal, Rol 3 puede actualizar `ROLE2_INTEGRATION_APPROVED` y ejecutar OFFICIAL con semilla 20. No activar el indicador antes de esa aprobación.
