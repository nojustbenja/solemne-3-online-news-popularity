# Guía rápida para Rol 2 (Guille): preparación de datos

Resumen del contrato largo (`ROL2_CONTRATO_INTEGRACION.md`). Con esto alcanza para empezar hoy.

## 1. Dejar todo listo

```bash
python -m src.data_loader                 # descarga data/raw/OnlineNewsPopularity.csv
python scripts/make_official_sample.py    # regenera y verifica la muestra oficial (31.715 filas, semilla 20)
```

## 2. Cargar la muestra y la partición train/test

```python
import pandas as pd
from src.config import PROCESSED_DATA_DIR, GROUP_NUMBER
from src.data_understanding import _hash
from src.modeling_traceability import create_partition_plan
from src.feature_schema import SAFE_ORIGINAL_FEATURES

path = PROCESSED_DATA_DIR / "official" / "sample_80.csv"
sample = pd.read_csv(path).set_index("source_row_id")
plan = create_partition_plan(sample, GROUP_NUMBER, _hash(path))

train = sample.loc[plan["train_ids"]]      # 22.200 filas: todo el ajuste va aquí
test = sample.loc[plan["test_ids"]]        # 9.515 filas: NO se toca en la fase 3
folds = plan["folds"]                      # 5 folds de CV sobre train, con grupos
features = [c for c in sample.columns if c in SAFE_ORIGINAL_FEATURES]  # 46 variables
```

Reglas: `shares`, `is_popular`, `url`, `timedelta` y `source_row_id` nunca entran como variables. Las columnas `kw_*` y `self_reference_*` quedan fuera (su disponibilidad previa a publicar no está demostrada).

## 3. Qué entregar (requisitos 3.1 a 3.6)

Archivos tuyos: `notebooks/02_preparacion_datos.ipynb` y `src/preprocessing.py`.

| Req. | Qué hacer |
|---|---|
| 3.1 | 3 preguntas CRISP-DM de *Data Preparation*, cada una con su tarea de la guía y respuesta de hasta 3 líneas. |
| 3.2 | Tabla de transformaciones: qué se hizo, por qué, y filas/columnas antes y después. Incluye `url`/`timedelta` eliminadas y las 12 `kw_*`/`self_reference_*` excluidas. |
| 3.3 | PCA sobre las variables numéricas **ajustado solo con `train`**: varianza acumulada y n.º de componentes para ≥ 80 %. Decide si se usa en el modelo y justifícalo. |
| 3.4 | Al menos 3 variables nuevas hechas con ayuda de IA, calculadas **fila por fila** (sin estadísticas globales). Muestra su aporte: F1 macro en CV con y sin ellas, con los mismos `folds`, o importancia de variables. Registra la consulta a la IA. |
| 3.5 | Al menos 2 decisiones de preparación que cambian los resultados (atípicos, balanceo, escalado, LDA/sentimiento disponibles antes de publicar) con su justificación. |
| 3.6 | Declara si la pregunta o el criterio de éxito cambiaron. Si no, escribe "sin cambios". |

## 4. Reglas anti-fuga (requisito 4.6)

- Imputación, escalado y PCA se ajustan solo con `train`, dentro de cada fold. Usa `Pipeline`/`ColumnTransformer`.
- No mires `test` para decidir nada.
- `build_preprocessor(feature_cols)` debe devolver un transformador **sin ajustar** que se pueda clonar (`sklearn.base.clone`). Rol 3 lo conecta al modelo.

## 5. Referencia para comparar

Con las 9 variables de DEV (semilla 7319, solo referencia), el Random Forest tiene F1 macro en CV de 0,566. Con las 46 variables seguras, un Random Forest pequeño dio 0,630 en CV (diagnóstico, no oficial). El criterio de éxito del grupo es recall positivo ≥ 0,70 y F1 macro ≥ 0,65.

## 6. Cuando termines

Avisa a Simón (Rol 3) y a Vicente (Rol 1). Simón integra tu transformador, levanta `ROLE2_INTEGRATION_APPROVED` en `src/config.py` y entrena el modelo oficial con semilla 20.
