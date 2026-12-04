# Plantilla de Informe — Solemne III (Máx. 5 páginas evaluables)

> **Formato obligatorio (Rúbrica):** Máximo **5 páginas** sin contar portada ni anexos. Fuente **Calibri o Arial 11**, márgenes **2,5 cm**, interlineado **sencillo**. Toda cifra, tabla o gráfico debe citar su ubicación exacta (ej. `Cuaderno 1, celda 12`).

---

## Portada (no cuenta para el límite de 5 páginas)
- **Título:** Predicción de Popularidad de Artículos Digitales — Online News Popularity
- **Asignatura:** Introducción a la Ciencia de Datos — Solemne III (Semana 17)
- **Integrantes:**
  1. Vicente Peña (Rol 1 — Comprensión del problema, datos y muestreo)
  2. Guillermo Serrano (Rol 2 — Preparación de datos, PCA e ingeniería de características con IA)
  3. Simon Aspee (Rol 3 — Modelado y evaluación técnica)
  4. Carla Yupanqui (Rol 4 — Dashboard interactivo y despliegue web)
  5. Benjamin Zamora (Rol 5 — Evaluación del problema, aplicación, revisión IA e integración final)
- **Conjunto de datos:** Online News Popularity (UCI Machine Learning Repository)
- **Enlace al Dashboard (URL pública):** https://solemne-3-online-news-popularity-qnzzhpcv2sq2ugrrmr3happ.streamlit.app/
- **Enlace al Repositorio:** https://github.com/nojustbenja/solemne-3-online-news-popularity
- **Enlace a la Presentación Grabada (≤10 min):** https://drive.google.com/drive/folders/1XGMz1QAbHk9Z6GP04KC-xe1ZHFz6Yybq?usp=sharing (carpeta del grupo)

---

## Cuerpo evaluable (Máximo 5 páginas)

### 1. Comprensión del problema (`1.2`, `1.3`, `1.4`, `1.5`)
- *(1.1 va en Anexo A)*
- **1.2 Contexto de aplicación:** ...
- **1.3 Usuario y decisión:** ...
- **1.4 Pregunta analítica:** ...
- **1.5 Criterio de éxito (previo al modelado):** Métrica, umbral y justificación.

### 2. Comprensión de los datos (`2.2`–`2.7`)
- *(2.1 va en Anexo A)*
- **2.2 Ficha UCI:** ...
- **2.3 Tabla de variables relevantes:** ...
- **2.4 Calidad de datos y 3 gráficos interpretados:** (citar cuaderno y celda)
- **2.5 Declaración de datos sintéticos:** No (artículos reales de Mashable, 2013–2015, según documentación UCI).
- **2.6 Limitaciones (≥3):** ...
- **2.7 Muestra estratificada del 80 %:** Variable de estratificación, `OFFICIAL_SEED`, registros y tabla comparativa.

### 3. Preparación de los datos (`3.2`–`3.6`)
- *(3.1 va en Anexo A)*
- **3.2 Tabla de transformaciones (antes/después):** ...
- **3.3 Reducción de dimensionalidad (PCA ≥80 % varianza y decisión):** ...
- **3.4 Ingeniería de características con IA (≥3 variables y aporte):** ...
- **3.5 Decisiones críticas de preparación (≥2):** ...
- **3.6 Cambios en pregunta o criterio de éxito:** ...

### 4. Modelado (`4.2`–`4.6`)
- *(4.1 va en Anexo A)*
- **4.2 Técnica y ≥2 métricas justificadas:** ...
- **4.3 Esquema de validación:** ...
- **4.4 Modelo línea base:** ...
- **4.5 Modelo alternativo (variables, rangos probados y elegidos):** ...
- **4.6 Revisión de fuga de información (3 preguntas Sí/No):** ...

### 5. Evaluación técnica (`5.1`–`5.3`)
- **5.1 Tabla comparativa en prueba:** ...
- **5.2 Matriz de confusión y precisión/recall/F1 por clase:** ...
- **5.3 Modelo elegido y justificación (máx. 1 párrafo):** ...

### 6. Evaluación del problema (`6.1`–`6.2`)
- **6.1 Tabla de contraste con criterio de éxito (`1.5`):** ...
- **6.2 Evaluación en 3 dimensiones (desempeño, interpretación, ≥3 limitaciones):** ...

### 7. Propuesta de aplicación (`7.1`–`7.2`)
- **7.1 Hallazgo con evidencia (cuaderno y celda):** ...
- **7.2 Decisión, responsable y prueba/información adicional previa:** ...

### 8. Revisión crítica con IA (`8.3`)
- *(8.1 y 8.2 van en Anexo B)*
- **8.3 Tabla de observaciones (≥3) y cambios realizados:** ...

---

## Anexos (no cuentan para el límite de 5 páginas)
- **Anexo A:** Preguntas CRISP-DM (`1.1`, `2.1`, `3.1`, `4.1`).
- **Anexo B:** Registro completo de Revisión Crítica con IA (`8.1`, `8.2`).
- **Anexo C:** Declaración de contribuciones (solo los 5 integrantes; las herramientas de IA no figuran como contribuyentes) y, por separado, declaración de uso de IA.

| Integrante | Rol asignado | Tareas realizadas |
| :--- | :--- | :--- |
| Vicente Peña | Rol 1 — Problema, Datos y Muestreo | Fases 1–2 (`1.1–1.5`, `2.1–2.7`), `01_comprension_datos_official.ipynb`, muestra 80 % |
| Guillermo Serrano | Rol 2 — Preparación, PCA y Features IA | Fase 3 (`3.1–3.6`), `02_preparacion_datos.ipynb`, `src/preprocessing.py` |
| Simon Aspee | Rol 3 — Modelado y Evaluación Técnica | Fases 4–5 (`4.1–4.6`, `5.1–5.3`), `03_modelado_evaluacion_official.ipynb`, `src/modeling.py` |
| Carla Yupanqui | Rol 4 — Dashboard y Despliegue Web | Fase 9 (`9.1–9.6`), `app/app.py`, despliegue público Streamlit Cloud |
| Benjamin Zamora | Rol 5 — Evaluación, Revisión IA e Integración | Fases 6–8 (`6.1–8.3`), coordinación Git/PRs, informe final y guion de video |
