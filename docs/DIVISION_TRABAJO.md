# División del Trabajo (5 Integrantes) y Flujo de Git

> **Regla de coordinación:** Todas las decisiones de diseño, cambios de umbral/métrica, cambios en `src/config.py` o merges a `main` pasan por revisión mediante Pull Request.

---

## Asignación del equipo

| Rol | Integrante | Rama | Fases / Requisitos | Peso |
| :--- | :--- | :--- | :--- | :---: |
| **Rol 1** | **Vicente** | `feat/rol-1-datos` | Fases 1 y 2 (`1.1–1.5`, `2.1–2.7`) | 25 % |
| **Rol 2** | **Guille** | `feat/rol-2-preparacion` | Fase 3 (`3.1–3.6`) | 15 % |
| **Rol 3** | **Simón** | `feat/rol-3-modelado` | Fases 4 y 5 (`4.1–4.6`, `5.1–5.3`) | 25 % |
| **Rol 4** | **Carlita** | `feat/rol-4-dashboard` | Fase 9 (`9.1–9.6`) | 15 % |
| **Rol 5** | **Benjamín Zamora** | `feat/rol-5-informe-ia` | Fases 6, 7 y 8 (`6.1–8.3`) + Integración final | 20 % |

---

## Distribución de roles (100 % de la rúbrica)

### Rol 1 (Vicente) — Comprensión del Problema, Datos y Muestreo (25 %)
- **Rama:** `feat/rol-1-datos`
- **Archivos propios:** `notebooks/01_comprension_datos_official.ipynb`, `data/processed/official/sample_80.csv`
- **Requisitos cubiertos:**
  - `1.1`–`1.5`: 3 preguntas CRISP-DM (*Business Understanding*), contexto, usuario (rol concreto) y decisión, pregunta analítica (clasificación) y criterio de éxito fijado antes de modelar (métrica, umbral y justificación).
  - `2.1`–`2.7`: 3 preguntas CRISP-DM (*Data Understanding*), ficha UCI, tabla de variables relevantes, calidad de datos (faltantes, duplicados, atípicos con método declarado, distribución objetivo, ≥3 gráficos interpretados), declaración de datos sintéticos con cita UCI, ≥3 limitaciones y generación de la **muestra estratificada del 80 %** con `OFFICIAL_SEED` de `src/config.py` + tabla comparativa completo vs muestra.
- **Entrega clave para los demás:** guardar `data/processed/official/sample_80.csv` y `sample_manifest.json` para que Rol 2 y Rol 3 trabajen sobre exactamente la misma muestra verificable.

### Rol 2 (Guille) — Preparación de Datos, PCA e Ingeniería de Características con IA (15 %)
- **Rama:** `feat/rol-2-preparacion`
- **Archivos propios:** `notebooks/02_preparacion_datos.ipynb`, `src/preprocessing.py`
- **Requisitos cubiertos:**
  - `3.1`: 3 preguntas CRISP-DM (*Data Preparation*).
  - `3.2`: Tabla de transformaciones (qué, por qué, filas/columnas antes y después).
  - `3.3`: PCA (varianza explicada acumulada, n° de componentes para ≥80 % y decisión justificada de uso en modelado).
  - `3.4`: Creación de **≥3 variables nuevas con ayuda de IA** y demostración de su aporte (comparando métrica o importancia de variables).
  - `3.5`: ≥2 decisiones críticas de preparación justificadas (ej. manejo de atípicos, eliminación de `url`/`timedelta`, escalado).
  - `3.6`: Registro de cambios en pregunta/umbral o declaración explícita de que no hubo cambios.
- **Entrega clave para los demás:** funciones reproducibles en `src/preprocessing.py` que Rol 3 integra dentro de su pipeline y folds. Rol 3 es responsable de crear la partición y, si necesita `train.csv` / `test.csv`, exportarlos desde el mismo plan; Rol 2 no inspecciona el holdout.

### Rol 3 (Simón) — Modelado y Evaluación Técnica (25 %)
- **Rama:** `feat/rol-3-modelado`
- **Archivos propios:** `notebooks/03_modelado_evaluacion_official.ipynb`, `src/modeling.py`, `models/final_pipeline.joblib`, `models/metrics.json`
- **Requisitos cubiertos:**
  - `4.1`–`4.6`: 3 preguntas CRISP-DM (*Modeling*), técnica y ≥2 métricas justificadas, esquema de validación (train/test estratificado + CV `k≥5` con `OFFICIAL_SEED` fija, sin tocar test para hiperparámetros), modelo **línea base** simple, modelo **alternativo** documentando rangos probados y elegidos, y auditoría explícita de fuga de información (3 preguntas Sí/No + explicación).
  - `5.1`–`5.3`: Tabla comparativa en conjunto de prueba reservado, matriz de confusión + precisión, recall y F1 por clase, y justificación del modelo elegido (máx. 1 párrafo).
- **Entrega clave para los demás:** pipeline final serializado (`models/final_pipeline.joblib`) y métricas/resultados en `models/metrics.json` para que el dashboard (Rol 4) muestre exactamente los mismos números que el cuaderno.

### Rol 4 (Carlita) — Dashboard Interactivo y Despliegue Web (15 %)
- **Rama:** `feat/rol-4-dashboard`
- **Archivos propios:** `app/app.py`, ajustes en `requirements.txt` y `README.md`
- **Requisitos cubiertos:**
  - `9.1`: URL pública en Streamlit Community Cloud sin credenciales (activa desde la entrega hasta la publicación de notas).
  - `9.2`: Métricas del modelo elegido sobre test y ≥1 gráfico (coincidentes con el cuaderno), con títulos, etiquetas, unidades e interpretación de resultados y límites.
  - `9.3`: Formulario o carga de CSV para predecir un nuevo registro aplicando el mismo preprocesamiento.
  - `9.4`: Validación robusta de entradas inválidas o incompletas con mensaje claro sin que la app se caiga.
  - `9.5`: Instrucciones verificadas de ejecución local en `README.md`.
  - `9.6`: Dashboard en Streamlit + Plotly con **≥2 controles de exploración** (independientes de 9.3) que actualizan gráficos/indicadores, más contexto, fuente y hallazgo con implicación para la decisión.

### Rol 5 (Benjamín Zamora) — Evaluación del Problema, Aplicación, Revisión IA e Integración Final (20 %)
- **Rama:** `feat/rol-5-informe-ia`
- **Archivos propios:** `docs/INFORME_ESTRUCTURA.md` (y documento final del informe), anexo de revisión con IA, guion de presentación.
- **Requisitos cubiertos:**
  - `6.1`–`6.2`: Contraste de criterio de éxito (1.5) vs resultado obtenido (Sí/No/Parcialmente) + evaluación en 3 dimensiones (desempeño, variables explicativas, ≥3 limitaciones).
  - `7.1`–`7.2`: Hallazgo con evidencia localizada exactamente por **cuaderno y celda** (ej. `"Cuaderno 3, celda 14"`), decisión, rol responsable y prueba/información adicional previa a aplicar.
  - `8.1`–`8.3`: Revisión crítica con IA (herramienta, fecha, prompt completo, respuesta en 3 párrafos: coherencia, utilidad y errores; tabla con ≥3 observaciones aceptadas/corregidas/rechazadas con evidencia de datos y cambios aplicados).
  - **Ensamblaje final:** control estricto del informe (máx. 5 páginas evaluables, Calibri/Arial 11, márgenes 2,5 cm, interlineado sencillo + portada + anexos + tabla de contribuciones) y coordinación de la grabación (máx. 10 min, ≥1 min sustantivo por integrante).

---

## Flujo de Git para el equipo

1. Actualizar `main` antes de partir:
   ```bash
   git checkout main
   git pull origin main
   ```
2. Crear la rama de tu rol:
   ```bash
   git checkout -b feat/rol-X-nombre
   ```
3. Trabajar **solo en los archivos de tu rol** para evitar conflictos.
4. Subir tu rama y abrir un **Pull Request** hacia `main`:
   ```bash
   git add .
   git commit -m "feat(rol-X): descripcion breve"
   git push -u origin feat/rol-X-nombre
   ```
5. Revisión y merge a `main` por el coordinador del proyecto.
