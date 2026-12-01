# Solemne III — Dashboard Interactivo: Online News Popularity

Proyecto grupal de **Introducción a la Ciencia de Datos (Semana 17, Universidad San Sebastián)** siguiendo la metodología **CRISP-DM**.

- **Dataset:** [Online News Popularity (UCI Machine Learning Repository)](https://archive.ics.uci.edu/dataset/332/online+news+popularity)
- **Técnica:** Clasificación binaria (`is_popular = 1` si `shares >= 1400`, corte estándar de Fernandes et al., 2015)
- **Stack del Dashboard:** Python + Streamlit + Plotly (despliegue en Streamlit Community Cloud)
- **Semilla de reproducibilidad:** definida de forma centralizada en [`src/config.py`](src/config.py) (`SEED = 20`, el número del grupo; `DEV_SEED = 7319` solo reproduce resultados DEV históricos).

---

## Estructura del repositorio

```text
solemne-3/
├── app/
│   └── app.py                          # Dashboard interactivo (Streamlit + Plotly)
├── data/
│   ├── raw/                            # Dataset UCI original (descargado por script)
│   └── processed/                      # Muestra estratificada 80% y splits train/test
├── docs/
│   ├── DIVISION_TRABAJO.md             # Reparto de tareas para 5 integrantes y flujo Git
│   └── INFORME_ESTRUCTURA.md           # Plantilla del informe (máx. 5 págs + anexos)
├── models/                             # Pipeline final serializado y metrics.json
├── notebooks/
│   ├── 01_comprension_datos.ipynb      # Fases 1 y 2 (EDA + muestra 80%)
│   ├── 02_preparacion_datos.ipynb      # Fase 3 (Limpieza, PCA, Features IA)
│   └── 03_modelado_evaluacion.ipynb    # Fases 4 y 5 (Baseline, Alternativo, Evaluación)
├── src/
│   ├── config.py                       # Semilla, rutas y constantes globales
│   ├── data_loader.py                  # Descarga y carga reproducible desde UCI
│   ├── preprocessing.py                # Transformaciones y pipeline sin fuga de datos
│   └── modeling.py                     # Entrenamiento, validación y exportación
├── requirements.txt                    # Dependencias Python
└── README.md
```

---

## Ejecución local (Requisito 9.5)

### 1. Clonar el repositorio e instalar dependencias

```bash
git clone https://github.com/nojustbenja/solemne-3-online-news-popularity.git
cd solemne-3-online-news-popularity

python3 -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Descargar el dataset UCI

```bash
python -m src.data_loader
```

Esto descarga y extrae `data/raw/OnlineNewsPopularity.csv` automáticamente desde el repositorio UCI.

### 3. Generar la muestra oficial (80 %, semilla 20)

```bash
python scripts/make_official_sample.py
```

`data/processed/official/sample_80.csv` no se versiona en Git. El script lo regenera de forma idéntica y lo verifica contra `sample_manifest.json` (31.715 filas).

### 4. Ejecutar los cuadernos en orden

Abrir Jupyter (`jupyter lab` o VS Code) y ejecutar de principio a fin:
1. `notebooks/01_comprension_datos.ipynb`
2. `notebooks/02_preparacion_datos.ipynb`
3. `notebooks/03_modelado_evaluacion.ipynb`

### 5. Levantar el dashboard interactivo localmente

```bash
streamlit run app/app.py
```

La aplicación quedará disponible en `http://localhost:8501`.

---

## Trabajo en equipo (5 integrantes)

Revisar [`docs/DIVISION_TRABAJO.md`](docs/DIVISION_TRABAJO.md) para ver:
- Asignación de roles y criterios de la rúbrica (100 puntos cubiertos).
- Convención de ramas (`feat/rol-1-datos`, `feat/rol-2-preparacion`, etc.).
- Flujo de Pull Requests hacia `main`.
