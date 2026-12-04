# Anexo B — Registro de revisión crítica con IA (requisitos 8.1–8.3)

## 8.1 Herramienta, fecha y prompt completo

- **Herramienta:** Mistral Vibe (agente de código), modelo `mistral-large-4-0`.
- **Fecha:** 2026-12-04, 19:22 UTC.
- **Prompt completo enviado por el integrante (Benjamín Zamora, Rol 5):**

  > "quiero que auditemos todas esas cosas que se atribuyó la ia, y ademas limpiar lo que no sirve para la entrega y dejar lo que realmente pidn"
  >
  > "resolvamos eso entonces"

  (La auditoría se ejecutó sobre el estado de `main` tras la limpieza de la entrega, commit `2feb23d`: se auditaron las atribuciones de IA asentadas en la bitácora interna, se verificaron las cifras contra los artefactos oficiales y se corrigieron las referencias rotas.)

## 8.2 Respuesta de la IA (tres párrafos)

- **Coherencia:** el repositorio es coherente con la rúbrica en lo esencial. Los tres cuadernos oficiales están ejecutados de principio a fin (18, 14 y 21 celdas, todas con salida) y las cifras oficiales son consistentes en los cuatro lugares donde aparecen (README, `docs/INFORME_EVIDENCIAS.md`, `models/metrics.json` y el run `official-20261203T204345Z-47680b95`): F1 macro 0,6485, recall popular 0,6791, ROC-AUC 0,6925, matriz de confusión [[2741, 1697], [1629, 3448]]. El criterio de éxito (recall ≥ 0,70, F1 macro ≥ 0,65) se informa como **no alcanzado**, sin mover el umbral ni la partición. Persistían, sin embargo, inconsistencias de documentación: README y `docs/DECISIONES_METODOLOGICAS.md` describían como presentes o pendientes artefactos DEV y estados que la limpieza y el entrenamiento oficial ya habían dejado atrás.
- **Utilidad:** la limpieza dejó únicamente los entregables que la rúbrica pide (cuadernos oficiales, app, artefactos oficiales, código, tests y documentación del informe). El faltante sustantivo era el propio registro de revisión con IA (8.1–8.3): la pauta del video pedía citar una "tabla 8.3 del informe" que no existía en el repositorio. Este anexo lo cubre y la pauta ahora apunta a evidencia real.
- **Errores detectados:** (a) referencias en README a `notebooks/dev/`, `models/dev/` y `data/processed/dev/`, eliminados en `2feb23d`; (b) textos de `DECISIONES_METODOLOGICAS.md` que seguían diciendo "criterio pendiente" y "no existe evaluación oficial" aunque `docs/CRITERIO_EXITO.json` está ratificado desde el 2026-12-03 y existe el run oficial, además de una cita a `docs/ROL2_CONTRATO_INTEGRACION.md`, archivo eliminado; (c) la cita a una tabla 8.3 inexistente en `docs/PAUTA_VIDEO.md`. Se advirtió además que el acuerdo del criterio descansa en un acuse por WhatsApp informado por un integrante, lo que el propio `CRITERIO_EXITO.json` declara como no acreditativo de aprobación independiente.

## 8.3 Tabla de observaciones y cambios realizados

| # | Observación de la IA | Estado | Evidencia | Cambio aplicado |
| :-: | :--- | :--- | :--- | :--- |
| 1 | El README listaba `notebooks/dev/`, `models/dev/` y `data/processed/dev/` como si existieran; la limpieza (`2feb23d`) los eliminó | Corregida | `git show 2feb23d --stat`; árbol de `origin/main` sin rutas `dev/` | README actualizado: estructura sin `dev/` y nota de que el historial DEV quedó en el historial de git |
| 2 | `DECISIONES_METODOLOGICAS.md` decía "criterio pendiente, fecha `null`" y "no existe evaluación oficial de modelos" | Corregida | `docs/CRITERIO_EXITO.json` (ratificado 2026-12-03); `models/metrics.json` del run `official-20261203T204345Z-47680b95` | Secciones 2, 3 y 5 actualizadas; la cita a `docs/ROL2_CONTRATO_INTEGRACION.md` (borrado) se cambió por `docs/VARIABLES_OFICIALES.json` y el cuaderno 2 |
| 3 | `docs/PAUTA_VIDEO.md` pedía citar en el video "la tabla 8.3 del informe", que no existía en el repositorio | Corregida | Búsqueda de anexos/informe en el repo: solo existía `PAUTA_VIDEO.md` | La pauta ahora referencia la tabla 8.3 de este anexo (`docs/REVISION_IA.md`) |
| 4 | Se podría ajustar el umbral o reentrenar sobre test para alcanzar el criterio de éxito | Rechazada | `models/metrics.json`: F1 macro 0,6485 < 0,65 y recall 0,6791 < 0,70; regla del repo y del README de informar el resultado tal cual | Ninguno: no se movió el umbral de 1400 ni la partición; el resultado se informa como no alcanzado |
| 5 | El acuerdo del criterio (`CRITERIO_EXITO.json`) se apoya en un acuse por WhatsApp "según informó Simón" | Aceptada como limitación documentada | Campo `human_responsibility` de `docs/CRITERIO_EXITO.json` | Ninguno: el archivo ya declara que no acredita aprobación independiente; se deja constancia para el informe |

---

*Anexo B del informe (8.1–8.3). La tabla 8.3 de este anexo es la que cita el guion del video (`docs/PAUTA_VIDEO.md`).*
