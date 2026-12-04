# Guía de trabajo — Solemne III (Online News Popularity)

Proyecto grupal de Introducción a la Ciencia de Datos, 5 integrantes, metodología CRISP-DM.

Esto es una guía, no un informe de estado. No registra avances, resultados ni notas: eso vive en los
`docs/ROL*_ESTADO.md`, en los cuadernos y en los artefactos. Si algo de acá no cuadra con lo que ves
en el código o en los notebook, gana lo que ves, y conviene corregir este archivo.

## Primero identifica a tu usuario

Cada tarea viene de un integrante del grupo. Antes de escribir nada, mira quién te habla o a nombre
de quién llega el pedido, ubícalo en la tabla y **carga solo el documento de ese rol**. El reparto
completo de fases y archivos está en `docs/DIVISION_TRABAJO.md`; no hace falta tenerlo todo presente.

| Usuario | Rol | Requisitos de la rúbrica | Lee antes de empezar |
| :--- | :--- | :--- | :--- |
| Vicente | 1 | 1.1–2.7 | `docs/ROL1_ESTADO.md`, `docs/ROL1_METODOLOGIA.md` |
| Guille | 2 | 3.1–3.6 | `docs/GUIA_ROL2.md`, `docs/ROL2_CONTRATO_INTEGRACION.md` |
| Simón | 3 | 4.1–5.3 | `docs/ROL3_ESTADO.md`, `docs/ROL3_METODOLOGIA.md`, `docs/ROL3_INTEGRACION.md` |
| Carlita | 4 | 9.1–9.6 | `README.md`, `app/app.py` |
| Benjamín Zamora | 5 | 6.1–8.3 | `docs/INFORME_ESTRUCTURA.md`, `docs/ROL5_ESTADO.md` |

Si no logras identificar usuario o rol, o el pedido cruza dos roles, pregunta antes de tocar archivos.
Trabaja en la rama del rol, no modifiques `main` y no descartes cambios ni PRs de otras personas.

## Cómo conviene trabajar

Registra el avance por bloques en el documento de estado del rol, y cierra una tarea solo cuando
tengas el comando y su salida, o cuando dejes escrito el bloqueo exacto y el próximo paso. Declarar
"hecho" sin esa comprobación es lo que más problemas causa en este repo.

Grupo y semilla oficial: 20. `DEV_SEED = 7319` reproduce únicamente el historial DEV; presentarlo como
entrega es un error de la rúbrica, no un detalle. Tampoco conviene mover el umbral de 1400 ni el
criterio de `docs/CRITERIO_EXITO.json`: si un resultado no lo alcanza, se informa y se analiza.

Separa muestra, train, CV y test, y ajusta imputación, escalado, selección y PCA dentro del
entrenamiento y de cada fold. Selecciona por CV, nunca por test. Si necesitas reajustar para cruzar
el umbral, la misma partición deja de servir como evidencia.

Las muestras `data/processed/*/sample_80.csv` están en `.gitignore`: se regeneran localmente y no se
citan como archivo entregado. Los `models/**/*.joblib` también, con una excepción versionada a
propósito: `models/final_pipeline.joblib` (el dashboard lo necesita en Streamlit Community Cloud,
ver `.gitignore`). No cargues un `joblib` de origen dudoso.

## Comprobaciones que evitan retrabajo

Cada punto es una verificación de un minuto, no una afirmación sobre el estado actual.

- **¿Quién escribe los artefactos del modelo?** Es `publish_final_artifacts` en `src/modeling.py`,
  llamada desde el cuaderno 03 oficial. Si nadie la llama, `models/final_pipeline.joblib` y
  `models/metrics.json` no se generan solos, y el dashboard no tiene qué mostrar.
- **¿Los artefactos de `models/dev` corresponden al código vigente?** Compara dónde escribe
  `run_experiment` y qué claves trae `metadata.json`. Si no coinciden, no cites rutas ni celdas viejas
  y re-ejecuta el notebook antes de usar sus cifras.
- **¿La app y el código apuntan a la misma ruta y a la misma forma de métricas?** Si la app espera
  claves planas y el archivo las anida, los indicadores salen en cero y parece un error de modelo.
- **Antes de responder 4.6**, declara la lista de variables usada: cuántas filas casi duplicadas
  cruzan train/test depende de esa lista, no de la partición.
- **¿Hay URL pública?** Sin ella la rúbrica asigna 0 a 9.2, 9.3, 9.4 y 9.6 aunque el código exista.

## Comandos útiles

```bash
python -m pytest tests -q
python -m src.data_loader                    # data/raw/OnlineNewsPopularity.csv
python scripts/make_official_sample.py       # muestra oficial, semilla 20
streamlit run app/app.py
```

Un entorno limpio necesita instalar `requirements-dev.txt` (incluye `requirements.txt` más Jupyter,
pytest y utilidades de red; para solo ejecutar el dashboard basta `requirements.txt`): el Python del
sistema no trae `sklearn`, `streamlit` ni `plotly`. En el informe, toda cifra debe citar cuaderno y
celda, numerando 1..N como las muestra Jupyter.
