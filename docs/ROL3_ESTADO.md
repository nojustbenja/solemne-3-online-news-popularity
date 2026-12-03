# Estado Rol 3

## Bloque 1: inspección y documentación inicial
Repositorio local existente, git inicialmente limpio en main; creada rama local feat/rol-3-modelado. Leídos README, docs existentes, config, loader, preprocessing, modeling, notebook y requirements. Roles 1 y 2 aún sin entregas; número de grupo y éxito oficial pendientes. No hay CSV en data/raw. La búsqueda de copia local continúa. Prohibida la red por alcance local.

Entorno .venv creado con Python 3.12 y paquetes desde caché uv offline; requests no estaba disponible en caché. Comandos: `uv venv --python /opt/homebrew/bin/python3.12 .venv`; `uv pip install --offline --python .venv/bin/python pandas numpy scikit-learn scipy joblib pytest nbformat nbclient ipykernel matplotlib`. Primera prueba previa a implementación: `.venv/bin/python -m pytest tests/test_modeling.py -q`, 1 fallo esperado: falta create_target.

Pendientes: implementar bloques 2–6, pruebas, ejecución real si aparece dataset, documento final y verificación. No se entrenó ni produjo métricas. IA: Hermes Agent (Nous Research), modelo gpt-6.1-terra vía OpenAI Codex Subscription; asistencia para inspección, código, pruebas y documentación, sujeta a revisión humana.

## Bloques 2–3 (en curso)
Se agregó creación del objetivo, validación de modo con bloqueo OFFICIAL, lista de atributos permitidos, pipeline con validación explícita y división estratificada o por grupos de duplicados; seis pruebas focalizadas pasaron con `TMPDIR="$HOME/.hermes/cache/scratch" .venv/bin/python -m pytest tests/test_modeling.py -q`. Son pruebas con entradas artificiales exclusivamente de prueba, no evidencia ni resultados académicos. Falta la ejecución experimental y auditoría real.

## Bloques 3–6: implementación y verificación parcial (2026-12-01)
Implementados Dummy, árbol, RandomizedSearchCV del bosque, CV de entrenamiento, selección por CV, evaluación reservada, auditoría de duplicados, gráficas y exportaciones con rutas separadas. Incorporada validación del esquema en pipeline y semilla en `random_state` de transformadores sklearn clonables. El notebook de 15 celdas incluye secciones 4.1–5.3 y borradores; nbformat lo valida. Documentados contratos, limitaciones y comandos. Se añadió matplotlib y pytest a requirements. Para producir archivos definitivos debe probarse con datos y contratos reales; la verificación de procedencia de insumos oficiales exige revisión humana.

Archivos creados: `AGENTS.md`, `docs/ROL3_METODOLOGIA.md`, `docs/ROL3_INTEGRACION.md`, `docs/ROL3_ESTADO.md`, `tests/test_modeling.py`. Modificados: `src/modeling.py`, `notebooks/03_modelado_evaluacion.ipynb`, `requirements.txt`. `.venv` es local e ignorado. No se modificaron config ni componentes de otros roles.

Pruebas finales: `TMPDIR="$HOME/.hermes/cache/scratch" MPLCONFIGDIR="$HOME/.hermes/cache/scratch/matplotlib" .venv/bin/python -m pytest tests -q` → **12 passed, 1 warning** en 2.28 s. El warning de sklearn corresponde intencionalmente al caso de una sola clase; ROC-AUC se omite. La prueba de integración usa entradas artificiales pequeñas bajo directorio temporal aislado, entrena y recarga su pipeline, y no produce resultados académicos ni archivos en models. `git diff --check` sin observaciones; notebook estructuralmente válido, sin salidas.

Intento real de ejecución del notebook: se instaló kernel aislado con `.venv/bin/python -m ipykernel install --prefix "$HOME/.hermes/cache/scratch/rol3-jupyter" --name rol3-local --display-name 'Rol 3 local'` y se ejecutó con el comando reproducible de ROL3_INTEGRACION.md. Falló en la primera celda: `FileNotFoundError`, falta `data/raw/OnlineNewsPopularity.csv`; no se completó ni entrenó con UCI. La búsqueda local en Downloads, Documents, datasets, data y proyectos no halló el CSV ni ZIP; tampoco Spotlight lo encontró. No se recurrió a la red por la restricción local. No hay métricas DEV reales ni modelo DEV real; 4.1 está redactado y 4.2–5.3 implementados de forma provisional pero pendientes de verificación real y revisión metodológica.

Bloqueos externos: CSV UCI real local; número oficial del grupo; muestra Rol 1; criterio de éxito confirmado; transformaciones, decisión PCA y comparación de variables nuevas de Rol 2. La auditoría temporal, la reproducibilidad de atributos de texto y la detección exhaustiva de duplicados no están demostradas. Siguiente paso exacto: recibir copia real del CSV en `data/raw/OnlineNewsPopularity.csv`; ejecutar una vez completo el notebook mediante el comando de `docs/ROL3_INTEGRACION.md`, revisar salidas, cargar el joblib generado y actualizar este estado sin presentar DEV como oficial. Después integrar y verificar los entregables de los roles 1/2 antes de ejecutar OFFICIAL.

Registro IA: sesión 2026-12-01, Hermes Agent de Nous Research, modelo gpt-6.1-terra mediante OpenAI Codex Subscription; el usuario proporcionó el encargo de Rol 3 y la IA inspeccionó, implementó, probó y documentó bajo revisión humana pendiente. No se ha realizado la revisión académica independiente requerida del Rol 5.

## Ampliación y resultados reales DEV — 2026-12-01
El bloqueo histórico del CSV quedó resuelto: se descargó el ZIP oficial UCI y se verificó el CSV fuente SHA-256 `b66d9088632308cc27fa35af847650d174a5a50503987c4e511de94a99d1c218`. Rol 1 y Rol 3 trabajan conjuntamente; el criterio 0,70 recall positivo y 0,65 F1 macro fue registrado antes del entrenamiento en ROL1_METODOLOGIA.md y no está ratificado. Rol 1 generó `data/processed/dev/sample_80.csv` (SHA-256 `4899f0152db43965ccc0e9ec603ad11eaa44d8b177110066eabe56c36a0dd5d7`); Rol 3 lo consume directamente y comprueba sus hashes e identificadores. Se corroboró que coincide en orden e identidad con la muestra anterior reproducida usando la misma semilla. Ver ROL1_ESTADO.md para EDA y fuentes.

Se ejecutó una sola vez el notebook 03 completo en DEV, sin errores. Los tres modelos utilizaron la misma prueba reservada: Dummy accuracy 0,533636, recall positivo 1,000000, F1 macro 0,347955 y ROC-AUC 0,500000; árbol 0,569117, 0,778369, 0,537460 y 0,587173; bosque 0,572996, 0,525887, 0,572938 y 0,606749 respectivamente. Son métricas en test, no métricas oficiales. CV F1 macro media (desviación): Dummy 0,347929 (0,000028), árbol 0,535973 (0,023202), bosque 0,565867 (0,003442). Por la regla predefinida de máximo F1 macro en CV se eligió bosque; es menos interpretable que el árbol y su utilidad requiere evaluar el coste de falsos negativos. La prueba se consultó solo después de seleccionar, sin reajuste posterior.

El bosque no cumple la propuesta DEV: recall positivo 0,525887 < 0,70 y F1 macro 0,572938 < 0,65. Matriz absoluta `[[3090, 1839], [2674, 2966]]`; 2.674 falsos negativos y 1.839 falsos positivos. No constituye evaluación del criterio oficial. Se detectaron 552 coincidencias exactas y 559 por redondeo entre los nueve atributos de modelado; no equivale a duplicados idénticos en los 58 atributos originales. Se usaron grupos y la prueba alcanzó 10.569/31.715 = 33,325%; entrenamiento 21.146. No se detectaron IDs ni grupos compartidos. La detección aproximada no es exhaustiva.

Se recargó el pipeline DEV confiable y se reprodujeron las 10.569 clases y probabilidades guardadas exactamente; se rechazaron entradas incompletas y negativas. Hash de muestra en metadata coincide con la muestra Rol 1. `TMPDIR="$HOME/.hermes/cache/scratch" MPLCONFIGDIR="$HOME/.hermes/cache/scratch/matplotlib" .venv/bin/python -m pytest tests -q`: 15 aprobadas y una advertencia de sklearn por caso de clase única, 2,29 s. Cuadernos 01 y 03 ejecutados y validados sin outputs de error. Artefactos: `models/dev/`, resultados EDA `data/processed/dev/`. Pendientes: número de grupo, ratificación, transformadores y PCA del Rol 2, procedencia temporal y extractor de atributos, muestra/entrenamiento oficiales, contraste con variables nuevas y revisión humana del informe. No se ejecutó OFFICIAL.

Después de la ejecución se añadió exclusivamente texto al apartado 5.3 del notebook con la justificación basada en las métricas ya registradas; no se reentrenó. `git diff --check` terminó sin observaciones. La API de etiquetas del boxplot del Rol 1 se comprobó por separado, sin alterar datos ni entrenamientos.

## Iteración 3 — auditoría técnica (2026-12-01)
Sin reentrenar ni ejecutar notebooks se inspeccionaron el esquema, los 58 atributos, la muestra y los artefactos existentes. La auditoría y propuesta previa están en `ROL3_AUDITORIA_ATRIBUTOS.md` y `ROL3_AUDITORIA_PARTICIONES_RESULTADOS.md`; salida numérica de comprobaciones en `ROL3_AUDITORIA_DATOS.json`. Creados el contrato propuesto `ROL2_CONTRATO_INTEGRACION.md` y el índice de 21 requisitos `ROL1_ROL3_EVIDENCIAS.md`. Se cotejaron los 58 nombres y nueve usados con el esquema y se verificaron posiciones e IDs de celdas de los dos notebooks.

31.156 grupos reconstruidos, 106 con más de una fila, máximo 31; cero intersecciones de IDs y grupos entre train y test. Los 106 grupos no son duplicados exactos en los 58 predictores y tienen URLs distintas. Los cinco folds reconstruidos no comparten grupos; los IDs de folds históricos no se guardaron, por lo que no se afirma verificación independiente de cada fold original. La división por tres folds explica 33,3249% de test. Se recomienda acordar un criterio de identidad más sólido y documentarlo antes de modificar o ejecutar OFFICIAL, sin elegir particiones según métricas.

Las 10.569 predicciones/probabilidades guardadas del bosque, matriz, métricas y reporte se verificaron contra el pipeline local y la muestra, sin fit; las predicciones de Dummy y árbol no fueron guardadas y sus métricas no pudieron recalcularse independientemente. Se documentaron comparaciones, limitaciones, posible optimismo al seleccionar hiperparámetros y una propuesta OOF anidada para umbral sin ejecutarla.

**Bloqueante crítico:** una prueba aislada de `validate_mode` aceptó la ruta de muestra DEV como `official_sample` con un criterio autodeclarado; no se ejecutó OFFICIAL. Se exige corregir y probar la procedencia de muestra/manifest y ratificación antes de cualquier corrida oficial. También se debe adaptar la entrada fija de nueve columnas, resolver la validación de nulos anterior a la imputación y preservar el ID oficial original; estas brechas no se modificaron en esta iteración. El contrato para Rol 2 es propuesta, no integración ya existente. `AGENTS.md` y `ROL3_INTEGRACION.md` advierten explícitamente el bloqueo. No se modificó código ni se repitieron pruebas de entrenamiento, búsquedas de hiperparámetros o notebooks.

## Iteración 4 — corrección y preparación de integración (2026-12-01)

**Bloqueos técnicos corregidos:** `src/sampling.py` genera/verifica manifiestos versionados y regenera IDs y datos desde la fuente; `validate_mode` rechaza muestra DEV y copias, semillas/manifiestos incompatibles y criterios no ratificados. `docs/CRITERIO_EXITO.json` conserva 1400, recall+ ≥ 0,70, F1 macro ≥ 0,65, selección F1 macro y estado pendiente, sin fecha ni acuerdo ficticios. El usuario confirmó grupo 20, sin ratificar por ello el criterio. `run_experiment` mantiene además `ROLE2_INTEGRATION_APPROVED = False`; no activar sin revisión real del Rol 2. Ni hashes ni campos locales prueban autenticidad o ratificación humana.

**Esquema e imputación:** `src/feature_schema.py` admite entradas originales explícitamente autorizadas, requeridas/opcionales, tipos, dominios, exclusiones, derivados, versión y reglas de nulos. El validador histórico conserva compatibilidad DEV. Un nulo permitido llega al transformador, que se ajusta dentro de cada fold; si no es imputado, el pipeline falla. No se amplió el conjunto de entrenamiento real ni se implementó Rol 2.

**Metodología futura y trazabilidad:** `src/modeling_traceability.py` usa grupos por URL normalizada/ID original y registra coincidencias de atributos adicionales solo como candidatos. Se conservan IDs de train/test y folds, grupos, semilla y hash de muestra; nuevas ejecuciones escriben por ID único y exportan predicciones de los tres modelos, verificando métricas desde archivos. El procedimiento previo agrupó por nueve atributos en DEV; esas particiones y resultados históricos no se cambian. Falta revisión editorial de equivalencias y disponibilidad temporal. Las predicciones históricas de Dummy/árbol y asignaciones originales de folds no pueden comprobarse retrospectivamente sin fabricar evidencia.

**Muestra y notebook Rol 1:** generación y verificación reales de muestra oficial 80%, grupo/semilla 20, 31.715 filas (14.792 clase 0; 16.923 clase 1), IDs únicos y orden reproducible; SHA-256 `082b4531c792e5742c5e01676ec4572da7444277db6cba76fdfc1b3053a95c38`. Cuaderno oficial descriptivo ejecutado en una copia aislada, cinco celdas de código sin error. Cotejados 28 archivos DEV históricos: cero diferencias. La recarga del pipeline DEV local confiable reprodujo las 10.569 clases y probabilidades guardadas, sin ajuste ni entrenamiento. Véase `ROL1_ESTADO.md` y `ROL1_ROL3_EVIDENCIAS.md`.

**Pruebas:** componentes afectados con fixtures pequeños `TMPDIR="$HOME/.hermes/cache/scratch" MPLCONFIGDIR="$HOME/.hermes/cache/scratch/matplotlib" .venv/bin/python -m pytest tests/test_iteration4_sampling.py tests/test_iteration4_criterion.py tests/test_iteration4_schema.py tests/test_iteration4_traceability.py tests/test_modeling.py::test_dev_experiment_exports_isolated_inference_artifact -q`: 29 aprobadas; además se verificó el ajuste del imputador por fold. Suite completa ejecutada una vez: `TMPDIR="$HOME/.hermes/cache/scratch" MPLCONFIGDIR="$HOME/.hermes/cache/scratch/matplotlib" .venv/bin/python -m pytest tests -q` → 44 aprobadas, una advertencia esperada por clase única. Después se agregó una barrera explícita para Rol 2 y se verificaron sus componentes afectados con el mismo entorno y `pytest tests/test_iteration4_criterion.py tests/test_modeling.py -q` → 18 aprobadas, la misma advertencia. La suite completa no se repitió; los entrenamientos de pruebas usaron solamente fixtures artificiales pequeños y no son resultados académicos.

**Documentación y archivos:** actualizados `AGENTS.md`, metodología, integración, estados y contrato Rol 2; creado `docs/DECISIONES_METODOLOGICAS.md`, actualizada la matriz de evidencias. Código: `src/config.py`, `src/data_understanding.py`, `src/modeling.py`, `src/sampling.py`, `src/feature_schema.py`, `src/modeling_traceability.py`; pruebas `tests/test_iteration4_*.py` y `tests/test_modeling.py`. No se descargaron datos ni se ejecutó entrenamiento OFFICIAL ni se repitió el experimento DEV real.

**Siguiente paso exacto:** el equipo debe ratificar o rechazar el criterio y registrar fecha y referencia auténticas; Rol 2 debe entregar preprocesamiento, esquema, atributos nuevos, decisión PCA y pruebas. Revisar disponibilidad temporal y equivalencias; solo tras aceptación humana documentada integrar el transformador y levantar el bloqueo explícito. Luego diseñar y ejecutar la evaluación oficial, no antes. IA: Hermes Agent (Nous Research), modelo gpt-6.1-terra; toda decisión académica requiere revisión humana.

## Iteración 5 — consolidación local

Tras la barrera de Rol 2 se ejecutó la suite completa una última vez: `TMPDIR="$HOME/.hermes/cache/scratch" MPLCONFIGDIR="$HOME/.hermes/cache/scratch/matplotlib" .venv/bin/python -m pytest tests -q` → **45 aprobadas, una advertencia** esperada de scikit-learn por clase única. Las pruebas de entrenamiento usan únicamente fixtures pequeños aislados. Los tres notebooks se validaron estructuralmente sin ejecución ni salidas de error.

Se verificaron manifiestos, código y pruebas, y se excluyeron mediante `.gitignore` las dos muestras CSV reproducibles, los binarios joblib en `models/` y cachés de pytest; también permanecen excluidos `.venv`, datos UCI originales, cachés de Python/Jupyter y credenciales. Los archivos locales se conservan. Se incluyen manifiestos, evidencia tabular y gráfica, notebooks, documentación, código y pruebas. Sin descarga, reentrenamiento real ni ejecución OFFICIAL. El criterio sigue pendiente y `ROLE2_INTEGRATION_APPROVED = False`; la integración Rol 2 y la revisión humana siguen siendo requisitos externos.

## Iteración 6 — integración técnica del Rol 2 y cuaderno oficial (2026-12-02)

Se revisó `feat/rol-2-preparacion` (commit `5ff257c`) en una copia aislada: 51 pruebas aprobadas, cuaderno 02 ejecutado completo, hashes de fuente y muestra oficial iguales a los documentados. Las cifras de CV del cuaderno 02 se reprodujeron salvo diferencias desde el cuarto decimal en tres variantes; la diferencia de F1 macro por las tres variables nuevas cambia de signo entre equipos (−0,00005 y +0,00008), por lo que no hay mejora demostrada.

**Correcciones:**
- `build_feature_schema` define ahora el dominio de cada variable (conteos enteros ≥ 0, proporciones en [0, 1], indicadores 0/1) y reglas de combinación: máximo un canal, exactamente un día e `is_weekend` coherente. Son límites por definición, no aprendidos de los datos. Las 39.643 filas de la fuente sin la anomalía conocida (ID 31037, fuera de la muestra oficial) los cumplen.
- `build_feature_schema` y `build_preprocessor` comparten el valor por defecto `use_new_features=False`, y `make_pipeline` rechaza que no coincidan. Antes se podía declarar las variables nuevas y entrenar sin ellas.
- La importancia por permutación se calcula después de validar la entrada. Con las reglas anteriores, desordenar un solo indicador detenía el experimento tras evaluar test; hay una prueba de regresión.

**Preparado:** `docs/VARIABLES_OFICIALES.json` con 25 variables originales propuestas (sin LDA ni sentimiento), tres nuevas y sin PCA, en estado **pendiente**. `notebooks/03_modelado_evaluacion_official.ipynb`, sin ejecutar, cubre 4.1–5.3, entrena una sola vez y reutiliza la ejecución guardada. `publish_final_artifacts` copia modelo y métricas a las rutas que lee el dashboard.

**Diagnóstico previo, solo CV en train oficial y bosque fijo (200 árboles, hoja 5), con variables nuevas:** 9 variables F1 macro 0,606 y recall 0,662; 17: 0,613 y 0,671; 25: 0,639 y 0,700; 41: 0,637 y 0,710; 46: 0,642 y 0,720. La propuesta de 25 se basa en la disponibilidad antes de publicar. Como estos folds son los mismos de la selección final, el valor de CV puede ser algo optimista.

**No se hizo:** entrenamiento OFFICIAL, evaluación en test, aprobación de variables ni cambio de `ROLE2_INTEGRATION_APPROVED` (sigue en `False`).

**Siguiente paso:** el grupo aprueba las variables y confirma el criterio; se completan `approval_status`, `agreement_date` y `agreement_reference`; se activa `ROLE2_INTEGRATION_APPROVED`; se ejecuta el cuaderno oficial una vez y se redacta 5.3. IA: Claude Code (Claude Opus 5.5), con revisión humana pendiente.

## Iteración 7 — entrenamiento oficial (2026-12-03)

**Aprobación:** el grupo aprobó el criterio y las 25 variables. Benjamín y Carlita lo registraron en el issue #4; Vicente, Guille y Simón, por el WhatsApp del grupo el 2026-12-03, según informó Simón. Con eso se activó `ROLE2_INTEGRATION_APPROVED`.

**Ejecución:** `notebooks/03_modelado_evaluacion_official.ipynb` se ejecutó una sola vez, sin errores (221 s). ID `official-20261203T204345Z-47680b95`, semilla 20, 22.200 filas de entrenamiento y 9.515 de prueba, partición estratificada 70/30, 0 IDs y 0 URL compartidos. Muestra SHA-256 `082b4531c792e5742c5e01676ec4572da7444277db6cba76fdfc1b3053a95c38`.

| Modelo | F1 macro CV | F1 macro prueba | Recall popular prueba | ROC-AUC prueba |
|---|---:|---:|---:|---:|
| Dummy | 0,3479 | 0,3479 | 1,0000 | 0,5000 |
| Árbol de decisión | 0,6273 | 0,6330 | 0,6610 | 0,6623 |
| **Bosque aleatorio (elegido por CV)** | 0,6395 | 0,6485 | 0,6791 | 0,6925 |

Hiperparámetros elegidos: 200 árboles, `max_depth` 10, `min_samples_leaf` 2, `max_features` 0,5 y `class_weight` balanced. Matriz de confusión: `[[2741, 1697], [1629, 3448]]`.

**Criterio de éxito: no cumplido.** F1 macro 0,6485 < 0,65 y recall popular 0,6791 < 0,70. No redondear 0,6485 a 0,65 para declararlo cumplido. La prueba ya se usó: no se debe reajustar modelo, umbral ni variables con esta partición.

**Verificación independiente:** F1 macro, recall y matriz recalculados desde `test_predictions.csv` coinciden con `metrics.json`; el modelo exportado reproduce las 9.515 predicciones y probabilidades. El dashboard carga el modelo y las métricas sin excepciones.

**Celdas para citar** (cuaderno 03 oficial, numeradas desde 1): 4.1 celda 2; 4.2 celda 3; 4.3 celdas 5–6; 4.4 celdas 7–8; 4.5 celdas 9–10; 4.6 celdas 11–12; 5.1 celdas 13–14; 5.2 celdas 15–16; 5.3 celdas 17–19. Después de ejecutar solo se editó texto: el párrafo 5.3 (celda 19) y una aclaración en 4.5 (celda 9).

**Entregado:** `models/final_pipeline.joblib` (3,7 MB), `models/metrics.json` y evidencia en `models/official/runs/`. El `.joblib` está en `.gitignore`; para que llegue a Streamlit Cloud hay que agregarlo con `git add -f`.
