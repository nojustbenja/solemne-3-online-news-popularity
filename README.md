# Solemne III — Dashboard Interactivo: Online News Popularity

Proyecto grupal de **Introducción a la Ciencia de Datos (Semana 17, Universidad San Sebastián)** siguiendo la metodología **CRISP-DM**.

- **Dataset:** [Online News Popularity (UCI Machine Learning Repository)](https://archive.ics.uci.edu/dataset/332/online+news+popularity)
- **Técnica:** Clasificación binaria (`is_popular = 1` si `shares >= 1400`, corte estándar de Fernandes et al., 2015)
- **Stack del Dashboard:** Python + Streamlit + Plotly (despliegue en Streamlit Community Cloud)
- **Semilla de reproducibilidad:** definida de forma centralizada en [`src/config.py`](src/config.py) (`SEED = 20`, el número del grupo; `DEV_SEED = 7319` solo reproduce resultados DEV históricos).

---

## Resultados del modelo oficial

Entrenamiento oficial del grupo 20 (run `official-20261203T204345Z-47680b95`, semilla 20, Random Forest), ejecutado en `notebooks/03_modelado_evaluacion_official.ipynb`:

| Métrica (test) | Valor |
| :--- | :--- |
| F1 macro | 0,6485 |
| Recall clase popular | 0,6791 |

El criterio de éxito de [`docs/CRITERIO_EXITO.json`](docs/CRITERIO_EXITO.json) (recall clase popular ≥ 0,70 y F1 macro ≥ 0,65) **no se alcanzó**. El resultado se informa tal cual, sin reajustar la partición ni el umbral.

---

## Estructura del repositorio

```text
solemne-3/
├── app/
│   ├── app.py                          # Dashboard interactivo (Streamlit + Plotly)
│   └── predict_utils.py                # Carga del pipeline y predicción para la app
├── data/
│   ├── raw/                            # Dataset UCI original (descargado por script)
│   └── processed/                      # Muestras, EDA y splits (official = entrega, dev = historial)
├── docs/                               # Documentación de estado, metodología y criterios
├── models/                             # Artefactos: models/final_pipeline.joblib (versionado) y runs oficiales
├── notebooks/
│   ├── 01_comprension_datos_official.ipynb   # Fases 1 y 2 — OFICIAL (entrega)
│   ├── 02_preparacion_datos.ipynb            # Fase 3 — OFICIAL (entrega)
│   ├── 03_modelado_evaluacion_official.ipynb # Fases 4 y 5 — OFICIAL (entrega)
│   └── dev/                                  # Historial DEV (semilla 7319), no es entrega
│       ├── 01_comprension_datos.ipynb
│       └── 03_modelado_evaluacion.ipynb
├── scripts/
│   ├── make_official_sample.py         # Muestra oficial estratificada (semilla 20)
│   └── make_dashboard_data.py          # Genera data/processed/official/dashboard_shares.csv
├── src/
│   ├── config.py                       # Semilla, rutas y constantes globales
│   ├── data_loader.py                  # Descarga y carga reproducible desde UCI
│   ├── data_understanding.py           # EDA y tablas descriptivas
│   ├── feature_schema.py               # Esquema de variables del modelo
│   ├── preprocessing.py                # Transformaciones y pipeline sin fuga de datos
│   ├── sampling.py                     # Verificación de la muestra oficial
│   ├── modeling.py                     # Entrenamiento, validación y exportación
│   └── modeling_traceability.py        # Trazabilidad y auditoría de ejecuciones
├── tests/                              # Pruebas automatizadas (pytest)
├── requirements.txt                    # Dependencias de ejecución del dashboard
├── requirements-dev.txt                # Dependencias de desarrollo (cuadernos, scripts y tests)
└── README.md
```

Los cuadernos con sufijo `_official` (y `02_preparacion_datos.ipynb`) son la entrega. Los cuadernos de `notebooks/dev/`, `models/dev/` y `data/processed/dev/` conservan el historial provisional con semilla 7319 y no constituyen entrega.

---

## Ejecución local (Requisito 9.5)

### 1. Clonar el repositorio e instalar dependencias

```bash
git clone https://github.com/nojustbenja/solemne-3-online-news-popularity.git
cd solemne-3-online-news-popularity

python3 -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

`requirements-dev.txt` incluye lo del dashboard más Jupyter, pytest y utilidades de red; es lo que se necesita para reproducir cuadernos y tests en local. Para solo ejecutar el dashboard basta `requirements.txt`.

### 2. Descargar el dataset UCI

```bash
python -m src.data_loader
```

Esto descarga y extrae `data/raw/OnlineNewsPopularity.csv` (y su `.names`) automáticamente desde el repositorio UCI.

### 3. Generar la muestra oficial (80 %, semilla 20)

```bash
python scripts/make_official_sample.py
```

`data/processed/official/sample_80.csv` no se versiona en Git. El script lo regenera de forma idéntica y lo verifica contra `sample_manifest.json` (31.715 filas).

### 4. Ejecutar los cuadernos oficiales en orden

Abrir Jupyter (`jupyter lab` o VS Code) y ejecutar de principio a fin:

1. `notebooks/01_comprension_datos_official.ipynb`
2. `notebooks/02_preparacion_datos.ipynb`
3. `notebooks/03_modelado_evaluacion_official.ipynb`

### 5. Generar los datos del dashboard

```bash
python scripts/make_dashboard_data.py
```

Genera `data/processed/official/dashboard_shares.csv` (versionado) a partir de la muestra oficial.

### 6. Levantar el dashboard interactivo localmente

```bash
streamlit run app/app.py
```

La aplicación quedará disponible en `http://localhost:8501`.

---

## Despliegue (Streamlit Community Cloud)

- **Repositorio:** `https://github.com/nojustbenja/solemne-3-online-news-popularity`
- **Main file:** `app/app.py`
- **Python version:** 3.12 (configurar 3.12 en "Advanced settings"; el pickle del modelo requiere numpy ≥ 2)
- **Requirements file:** `requirements.txt`

URL pública: https://solemne-3-online-news-popularity-qnzzhpcv2sq2ugrrmr3happ.streamlit.app/ (verificada pública el 2026-12-04 16:22 UTC: un visitante anónimo sin login completa el flujo y obtiene HTTP 200 sirviendo la app; el salto 303 inicial de `/` es la sesión anónima de Streamlit, no un login)

---

## Trabajo en equipo (5 integrantes)

Revisar [`docs/DIVISION_TRABAJO.md`](docs/DIVISION_TRABAJO.md) para ver:
- Asignación de roles y criterios de la rúbrica (100 puntos cubiertos).
- Convención de ramas (`feat/rol-1-datos`, `feat/rol-2-preparacion`, etc.).
- Flujo de Pull Requests hacia `main`.
