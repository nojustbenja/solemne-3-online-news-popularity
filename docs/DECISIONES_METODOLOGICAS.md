# Decisiones metodológicas y técnicas — Iteración 4

> Registro histórico, escrito antes del entrenamiento oficial. Los "pendientes" de abajo ya se resolvieron: el criterio se ratificó el 2026-12-03 (`docs/CRITERIO_EXITO.json`), las variables se aprobaron el mismo día (`docs/VARIABLES_OFICIALES.json`) y el entrenamiento oficial está en `notebooks/03_modelado_evaluacion_official.ipynb`.

## 1. Grupo y muestreo oficial

- **Problema:** el grupo era desconocido y la muestra DEV (semilla 7319) podía presentarse erróneamente como oficial.
- **Decisión:** el usuario confirmó grupo 20; `GROUP_NUMBER = SEED = OFFICIAL_SEED = 20`, mientras `DEV_SEED = 7319` reproduce exclusivamente DEV. La confirmación del grupo no ratifica el criterio de éxito.
- **Justificación:** corresponde al requerimiento de semilla por número de grupo, evitando confundir los modos.
- **Evidencia:** `data/processed/official/sample_80.csv` y `sample_manifest.json`; fuente SHA-256 `b66d9088632308cc27fa35af847650d174a5a50503987c4e511de94a99d1c218`, muestra `082b4531c792e5742c5e01676ec4572da7444277db6cba76fdfc1b3053a95c38`, 31.715 IDs únicos y reproducción estratificada exacta. El manifiesto registra IDs ordenados, versión, método, versiones de bibliotecas y distribuciones.
- **Impacto:** muestra y EDA oficiales separados, sin modificar DEV; en ese momento no se había ejecutado modelado oficial (hoy existe el run `official-20261203T204345Z-47680b95`, ver §5). **Implementado y verificado.** Los hashes y la confirmación local no autentican independientemente el origen o la autoridad del acuerdo: revisión humana sigue siendo obligatoria.

## 2. Bloqueo de procedencia y criterio

- **Problema:** el modo OFFICIAL aceptaba la muestra DEV y un booleano de confirmación.
- **Decisión:** exigir grupo confirmado coherente, muestra y manifiesto que se regeneren exactamente desde el CSV de origen con semilla de grupo, hashes y datos concordantes; rechazar DEV y copias idénticas. Exigir criterio con definición, cortes, versión, estado, fecha y referencia humanos.
- **Evidencia:** `src/sampling.py`, `src/modeling.py`, `docs/CRITERIO_EXITO.json` y pruebas de manipulación. El criterio quedó **ratificado** el 2026-12-03 con fecha y referencia registrados; no se inventó aprobación.
- **Impacto:** la verificación protege consistencia y trazabilidad, no demuestra independientemente autenticidad o autorización humana. **Corrección de software implementada; aprobación registrada el 2026-12-03 y preparación de Rol 2 integrada en el entrenamiento oficial.**

## 3. Esquema, nulos e integración Rol 2

- **Problema:** el pipeline estaba acoplado a nueve campos y rechazaba nulos antes de imputar.
- **Decisión:** mantener el validador histórico para el joblib DEV y admitir un esquema explícito versionado con campos conocidos, autorización temporal documentada, tipos, dominios, campos requeridos/opcionales, política de nulos, exclusiones y derivados. Rechazar variables prohibidas, desconocidas o no autorizadas. Si se permiten nulos, exigir que el preprocesamiento realmente los resuelva.
- **Justificación:** separar validación estructural, reglas de dominio e imputación aprendida dentro del pipeline y cada fold, sin convertir el CSV completo en lista de predictores.
- **Evidencia:** `src/feature_schema.py`, `make_pipeline` y pruebas de fixtures; `docs/VARIABLES_OFICIALES.json` y `notebooks/02_preparacion_datos.ipynb` (el contrato de integración se eliminó en la limpieza de la entrega, commit `2feb23d`).
- **Impacto:** Rol 2 entregó y justificó las transformaciones, los tres atributos con IA, la decisión de PCA y la evidencia temporal; tras la revisión grupal se levantó el bloqueo y se ejecutó el entrenamiento OFFICIAL. **Integración realizada y ejecutada.**

## 4. Identidad, partición y trazabilidad futura

- **Problema:** igualdad de nueve atributos se había tratado como agrupación; 106 grupos tenían URLs distintas y no se conservaron folds ni predicciones de todos los modelos históricos.
- **Decisión metodológica previa al futuro entrenamiento:** para nuevas ejecuciones agrupar por URL normalizada conservadora (sin fragmento; query conservada); sin URL, conservar ID único. Solo si hay grupos con coincidencias, usar `StratifiedGroupKFold` de tres folds y elegir por proximidad a 30% sin mirar métricas; de lo contrario usar split estratificado 70/30. Coincidencias por más de nueve atributos originales se registran solo como candidatos de revisión, no como duplicados ni como criterio de split. URLs distintas no prueban que el contenido sea distinto.
- **Evidencia:** `src/modeling_traceability.py` y sus pruebas. Cada ejecución futura crea un directorio único y guarda ID original, grupo, asignaciones train/test, los roles por fold, seed, método y hash, además de predicciones por modelo e ID de ejecución. Las métricas pueden recalcularse desde esas predicciones.
- **Impacto:** esta política puede cambiar la partición de ejecuciones nuevas; **no modifica las particiones ni métricas DEV históricas**. Sigue requiriendo revisión de equivalencia editorial, extracción y aprobación grupal antes de entrenar OFFICIAL. Las predicciones históricas de Dummy y árbol y los folds históricos no se inventan ni recuperan mediante reentrenamiento.

## 5. Criterio y umbral

- **Decisión:** mantener `shares >= 1400`, recall+ ≥ 0,70, F1 macro ≥ 0,65 y selección por F1 macro. No se ajustó el umbral de decisión. La propuesta opcional OOF/anidada de la auditoría sigue sin ejecutar.
- **Estado:** criterio ratificado el 2026-12-03. Existe evaluación oficial (run `official-20261203T204345Z-47680b95`, `models/metrics.json`): F1 macro 0,6485 y recall popular 0,6791 — no alcanzan el criterio y se informan tal cual, sin mover el umbral ni la partición.
