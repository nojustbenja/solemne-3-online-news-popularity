# Rol 5 — Estado (Benjamín Zamora)

## Bloque 2026-12-04 — Auditoría contra la rúbrica (rama `fix/auditoria-rubrica`)

Hecho, con su comprobación:

- **Cuaderno 2 fallaba al ejecutarse de principio a fin** (celda 4 exigía `ROLE2_INTEGRATION_APPROVED is False`,
  pero vale `True` desde el entrenamiento oficial). Se quitó la aserción y se actualizaron los textos de 3.6 y
  de entrega. Además, 3.3 y 3.4 se calculaban con 9 variables mientras el modelo usa 25: ahora usan las 25 de
  `docs/VARIABLES_OFICIALES.json`. La tabla 3.2 pasó a 9 pasos con filas y variables antes/después.
- **Cuaderno 1**: la celda 13 muestra atípicos por IQR (antes solo se exportaban a CSV) y duplicados; la celda 11
  muestra el diccionario completo; se corrigió la fecha de ratificación del criterio en la celda 6.
- **Cuaderno 3**: la celda 12 cuenta casi duplicados entre train y prueba con las 25 variables (103 filas, todas
  sin texto) y recalcula las métricas sin ellas (F1 macro 0,6490). La celda 21 reconoce los artefactos ya
  publicados cuando falta el binario de la ejecución.
- **Dashboard**: línea de umbral en el histograma, lectura de la matriz de confusión, recuadro de límites y
  corrección de la referencia a la pestaña de predicción. CSV de demostración en `app/ejemplos/`.
- Documentos nuevos: `docs/INFORME_EVIDENCIAS.md` (cifras con cuaderno y celda) y `docs/PAUTA_VIDEO.md`.

Comandos y salida:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_comprension_datos_official.ipynb   # sin errores
jupyter nbconvert --to notebook --execute --inplace notebooks/02_preparacion_datos.ipynb            # sin errores
jupyter nbconvert --to notebook --execute --inplace notebooks/03_modelado_evaluacion_official.ipynb # sin errores, sin reentrenar
python -m pytest tests -q   # 103 passed, 27 subtests passed
curl -sSL -c cj -b cj <URL pública>   # 200 como visitante anónimo
```

Pendiente:

- Revisión crítica con IA (8.1–8.3): no existe todavía en el repositorio. Se hará en el chat del informe.
- Informe `.docx` de máximo 5 páginas y grabación del video.
