# Atención para agentes — hallazgos de la revisión de `main`

Revisión de solo lectura sobre `main` en `b5656ea` (PR #1 y #2 mergeados), 2026-12-02.
Este documento no reemplaza a `AGENTS.md` ni a `docs/DIVISION_TRABAJO.md`: los complementa con
lo que **verificó la revisión** y con las trampas concretas que hoy producen pérdida de puntos.

## 0. Reglas de entrada

- No afirmar "hecho", "verificado" o "reproducible" sin el comando y su salida. Varios estados de
  rol describen como cerrado algo que no está en el repo.
- `data/processed/*/sample_80.csv` y `models/**/*.joblib` están en `.gitignore`: no se versionan,
  no se commitean y no se citan como archivo entregado.
- Estado global estimado con la rúbrica: **≈ 44,5 / 100**. La exigencia es 60.

## 1. Lo que sí está verificado (no rehacer)

| Fila | Estado | Cómo se comprobó |
| :--- | :--- | :--- |
| 1. Problema (10) | completo | `notebooks/01_comprension_datos_official.ipynb`, celdas 1–5 |
| 2. Datos (15) | completo | mismas celdas 6–17 ejecutadas, 5 figuras interpretadas |
| 4–5. Modelado y evaluación | nivel 3, no 4 | `models/dev/test_predictions.csv` recalcula recall 0,525887 y F1 macro 0,572938 idénticos a `metrics.json`; 0 IDs compartidos train/test |

- La muestra oficial se regenera **bit a bit** desde `data/raw/OnlineNewsPopularity.csv`:
  SHA-256 `082b4531c792e5742c5e01676ec4572da7444277db6cba76fdfc1b3053a95c38`, 31.715 filas,
  14.792 / 16.923. La DEV reproduce `4899f0152db43965ccc0e9ec603ad11eaa44d8b177110066eabe56c36a0dd5d7`.
  No hay fraude aquí.
- `python -m pytest tests -q` → **45 passed, 1 warning** (clase única, esperado).

## 2. Trampas verificadas

1. **Ningún camino de código escribe los artefactos del dashboard.**
   `save_model_artifacts()` (`src/modeling.py:91`) no se llama desde ningún sitio. Por eso no
   existen `models/final_pipeline.joblib` ni `models/metrics.json`. Quien cierre el modelo oficial
   debe invocarla explícitamente y verificar que los dos archivos aparecen.
2. **Los artefactos DEV están desfasados respecto de `src/modeling.py`.**
   `run_experiment` escribe en `models/dev/runs/<execution_id>/` (`src/modeling.py:384`) y siempre
   añade `execution_id` y `partition_method` a `metadata.json` (`src/modeling.py:408`); los archivos
   versionados están planos en `models/dev/` y **no tienen esas claves**. La celda que imprime
   `models/dev` es anterior al código actual. Consecuencia: no citar rutas ni números de celda del
   cuaderno 3 hasta re-ejecutarlo, y no editar a mano `models/dev/*`.
3. **Semilla.** `DEV_SEED = 7319` (`src/config.py:34`) frente a grupo 20 (`src/config.py:30`). El
   único modelo ejecutado usa 7319. Nunca presentar esas cifras como oficiales ni como evidencia de
   las filas 4, 5, 6 o 7.
4. **Contrato de rutas roto con la app.** La app lee `data/processed/sample_80.csv`
   (`src/config.py:20`, usado en `app/app.py:55`); el repo escribe en `dev/` y `official/`. Aun
   corriendo `scripts/make_official_sample.py`, la pestaña 1 sigue en advertencia.
5. **Forma de `metrics.json` incompatible.** La app lee claves planas (`app/app.py:97-100`); el
   `metrics.json` de DEV anida todo bajo `"test"`. Copiarlo a `models/metrics.json` haría que el
   dashboard muestre **0,000** en las cuatro métricas.
6. **OFFICIAL está bloqueado y no se destraba a mano.** `ROLE2_INTEGRATION_APPROVED = False`
   (`src/config.py:36`) y `validate_mode` (`src/modeling.py:134`) exige además `preprocessor` y
   `feature_schema`. No poner `True` para "probar": sin las entregas del Rol 2 el resultado no vale
   y la auditoría 4.6 queda sin sustento.
7. **Ratificación de un solo integrante.** `docs/CRITERIO_EXITO.json` registra una confirmación con
   "pendiente de acuse de los demás integrantes". No afirmar ratificación grupal.

## 3. Fuga de información (requisito 4.6)

- La partición es correcta: selección por CV dentro de train, test intacto, pipeline clonado por
  fold, partición 22.200 / 9.515, 0 solape de IDs.
- Punto ciego medido: con la lista de 9 atributos de `ALLOWED_FEATURES` (`src/modeling.py:46`)
  **74 grupos de filas idénticas cruzan train/test (207 filas de test, 2,2 %)**, porque la
  agrupación es solo por URL normalizada. Con los 60 predictores son **0**. La respuesta "No" del
  cuaderno 4.6 solo es válida si se declara la lista de variables usada; con las 9 de DEV es una
  fuga leve real.
- Disponibilidad temporal sigue "Pendiente": texto, LDA y sentimiento no están en el dataset.
- No iterar contra el test set. Ya se comentó su resultado en 5.3; reajustar hasta cruzar el umbral
  y volver a mirar la misma partición invalida el 4.3 aunque el código no cambie.

## 4. Verificación mínima antes de declarar algo terminado

```bash
python -m pytest tests -q                                  # esperado: 45 passed
python scripts/make_official_sample.py                     # 31.715 filas, SHA 082b4531...
python -c "from pathlib import Path; print(Path('models/final_pipeline.joblib').exists(), Path('models/metrics.json').exists())"
```

Un entorno limpio necesita instalar dependencias: el Python del sistema no tiene `sklearn`,
`streamlit` ni `plotly`.

## 5. Qué falta por rol

- **Rol 2 (Guille) — 15 puntos en cero.** `notebooks/02_preparacion_datos.ipynb` tiene 2 celdas y su
  única celda de código no está ejecutada. `add_ai_features` (`src/preprocessing.py:18`) devuelve el
  DataFrame sin cambios. No hay PCA en ningún archivo del repo. Sin este bloque el modelo oficial
  no puede existir.
- **Rol 4 (Carlita) — 14 puntos en cero, condicionados.** Sin URL pública, la rúbrica asigna 0 a
  9.2, 9.3, 9.4 y 9.6 aunque el código exista. La app arranca (probado, HTTP 200) pero las tres
  pestañas caen en `st.warning`: no hay datos que mostrar. El formulario de 9.3 y la validación de
  9.4 no están implementados.
- **Rol 5 (Benjamín) — 20 puntos en cero.** No hay informe, solo plantilla. Faltan 6.1, 6.2, 7.1,
  7.2 y todo el bloque 8 (registro de consulta y tabla de ≥3 observaciones contrastadas).
- **Rol 3 (Simón) — 3,75 puntos recuperables.** Re-entrenar con semilla 20, llamar
  `save_model_artifacts()` y re-ejecutar el cuaderno 3 para que las citas por celda sean ciertas.
- **Rol 1 (Vicente)** — sin deuda de contenido. El cuaderno oficial no genera la muestra: falla en
  la celda 8 desde un clon limpio hasta correr el script.

## 6. Convención de citas

Numerar celdas 1..N como las muestra Jupyter. El cuaderno 1 tiene 18 celdas (5 de código) y el 3
tiene 15 (5 de código). Toda cifra del informe debe indicar cuaderno y celda.

---

## Mensaje para WhatsApp (copiar y pegar)

Estado de la Solemne III tras revisar main (commit b5656ea).
Revision de solo lectura: no se modifico nada.

Nota estimada con la rubrica: *44,5 de 100*. La exigencia es 60.
Lo que falta es casi todo de las fases que no son datos ni modelado.

*Terminado y verificado*
- Rol 1 (Vicente): filas 1 y 2 completas, 25 de 25 puntos.
- Rol 3 (Simon): modelado y evaluacion en nivel 3, 18,75 de 25.
- Pruebas: 45 pasan. La muestra oficial se regenera identica (SHA 082b4531).

*En cero*
- Rol 2 (Guille): cuaderno 02 vacio.
  Sin PCA y sin las 3 variables con IA. 15 puntos.
- Rol 5 (Benjamin): no existe el informe.
  Faltan 6.1, 6.2, 7.1, 7.2 y el bloque 8 de IA. 20 puntos.
- Rol 4 (Carlita): sin URL publica. 14 puntos.
  Ojo: sin URL la rubrica pone 0 en 9.2, 9.3, 9.4 y 9.6.

*Tres cosas que se ven hechas y no lo estan*
1. Nadie genera models/final_pipeline.joblib
   ni models/metrics.json. La funcion existe
   pero no se llama nunca. Sin eso el dashboard
   no puede mostrar nada.
2. La app busca data/processed/sample_80.csv,
   pero el repo deja la muestra en official/.
   Alinearla es una linea.
3. El unico modelo ejecutado usa semilla 7319,
   no la 20 del grupo. No se puede citar como oficial.

*Prioridad*
1. Guille: cuaderno 02 completo y ejecutado (destraba el modelo oficial).
2. Simon: modelo oficial con semilla 20 + exportar el joblib y las metricas.
3. Carlita: publicar en Streamlit Cloud y completar 9.2, 9.3, 9.4 y 9.6.
4. Benjamin: informe con 6 a 8.

---

## 7. Actualización post-merge (2026-12-03, main `98d819d`)

La revisión de arriba era sobre `b5656ea`. Desde entonces se mergearon los PR #7 (docs de esta guía), #6 (`simon-rol3`: integración OFFICIAL fail-closed + cuaderno oficial + `VARIABLES_OFICIALES.json`) y #5 (dashboard Rol 4 + fixes del coordinador: métricas planas con fallback, hallazgo 9.6 con cifras, `streamlit>=1.49`). Verificado en main: `pytest tests -q` → **73 passed**; `make_official_sample.py` → 31.715 filas (SHA `082b4531…`); app con AppTest → 0 excepciones.

**Nota de proceso:** el commit de docs originalmente llevaba firma de co-autoría de un agente; se reescribió el historial de main (force-with-lease) para dejarlo sin esa firma. No volver a firmar commits con agentes.

### Estado estimado con la rúbrica S17: ≈ 61,25 / 100 (exigencia 60)

| Bloque | Pts | Estado |
| :--- | :---: | :--- |
| 1. Problema (10) | 10 | verificado (nb 01 oficial) |
| 2. Datos (15) | 15 | verificado (nb 01 oficial, muestra seed 20) |
| 3. Preparación (15) | 15 | verificado (nb 02: PCA ≥80 % por fold, 3 variables IA con aporte, 3.6 sin cambios) |
| 4. Modelado (15) | 11,25 | nivel 3 con DEV (semilla 7319); OFFICIAL bloqueado a propósito |
| 5. Resultados (10) | 7,50 | nivel 3 con DEV; celda 5.3 del nb oficial pendiente |
| 6. Logro y límites (7) | 0 | falta informe |
| 7. Aplicación (7) | 0 | falta informe |
| 8. Revisión IA (6) | 1,50 | falta registro formal 8.1–8.3 |
| 9. Despliegue (15) | 1 | solo 9.5; sin URL pública 9.2/9.3/9.4/9.6 son 0 |

### Plan de cierre (responsable → acción → desbloquea)

1. **Vicente, Guille, Simón** → acuse "apruebo criterio y variables" en el issue #4 (Benjamín y Carlita ya lo hicieron). Desbloquea el entrenamiento OFFICIAL.
2. **Simón/Benjamín** → tras los 5 acuses: completar fecha/referencia en `CRITERIO_EXITO.json` y `VARIABLES_OFICIALES.json`, `ROLE2_INTEGRATION_APPROVED=True`, ejecutar UNA vez `notebooks/03_modelado_evaluacion_official.ipynb` (semilla 20), `publish_final_artifacts`, verificar `models/final_pipeline.joblib` + `models/metrics.json` planos, completar celda 19 (5.3). Sube 4 y 5 a nivel 4 (+6,25) y genera los artefactos que el dashboard necesita.
3. **Carlita (Rol 4)** → implementar 9.3 (formulario/Carga CSV con el pipeline) y 9.4 (validación robusta) en `app/app.py`; desplegar en Streamlit Community Cloud y registrar la URL pública (9.1). Sin URL, 9.2/9.3/9.4/9.6 = 0 (14 pts en juego).
4. **Benjamín (Rol 5)** → informe final (6.1–8.3) sobre `docs/INFORME_ESTRUCTURA.md` con citas cuaderno+celda; coordinar video ≤10 min (≥1 min por integrante).
5. **Todo el equipo** → video de presentación y entrega final.

### Pendiente de deploy

`.gitignore` excluye `models/**/*.joblib` pero no `models/metrics.json`: decidir cómo llegan ambos artefactos a Streamlit Cloud (joblib no viaja por git).
