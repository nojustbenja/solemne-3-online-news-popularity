# Pauta de la presentación grabada (máximo 10 minutos)

Reglas de la rúbrica que esta pauta cubre: duración ≤ 10:00 (lo que pase del minuto 10 no se evalúa), al
menos 1 minuto de contenido sustantivo por integrante, y mostrar pregunta, método, hallazgo principal,
decisión, utilidad, limitaciones y una demostración del dashboard con el efecto de los controles, la
lectura de los gráficos y el ingreso de un registro nuevo. El enlace se entrega sin pedir permisos.

Meta de duración: **9:30**, para dejar 30 s de margen. Las cifras vienen de `docs/INFORME_EVIDENCIAS.md`.

## Antes de grabar

- Abrir la URL pública 10 minutos antes: Streamlit Community Cloud duerme la app y tarda en despertar.
  https://solemne-3-online-news-popularity-qnzzhpcv2sq2ugrrmr3happ.streamlit.app/
- Tener descargados `app/ejemplos/registros_validos.csv`, `app/ejemplos/registros_invalidos.csv` y
  `app/ejemplos/registro_incompleto.csv`.
- Tener abiertos en pestañas: Cuaderno 1 celda 14 (gráficos), Cuaderno 3 celdas 14 y 16 (comparación y matriz).
- Cada integrante con cámara o voz identificable y diciendo su nombre al empezar su bloque.
- Ensayar una vez con cronómetro. Si un bloque se pasa, recortar texto, no la demo.

## Guion

| Tiempo | Integrante | Qué se dice | Qué se muestra |
| :--- | :--- | :--- | :--- |
| 0:00–1:30 | Vicente | Problema, usuario, pregunta, criterio y datos | Cuaderno 1 |
| 1:30–2:50 | Guille | Preparación, fuga, variables con IA y PCA | Cuaderno 2 |
| 2:50–4:40 | Simón | Validación, modelos, resultados y fuga | Cuaderno 3 |
| 4:40–7:40 | Carlita | Demostración del dashboard | App pública |
| 7:40–9:30 | Benjamín | Evaluación, decisión, limitaciones y revisión con IA | App pestaña 2 o diapositiva |

### 1. Vicente — Problema y datos (0:00–1:30)

- "Somos el grupo 20. Trabajamos con Online News Popularity de UCI: 39.644 artículos de Mashable
  publicados entre 2013 y 2015."
- Usuario: el editor jefe de un medio digital. Decisión: a qué artículos darles la promoción, que es limitada.
- Pregunta: ¿se puede clasificar si un artículo superará 1.400 compartidos usando solo información
  disponible antes de publicarlo? Es clasificación binaria.
- Criterio de éxito, fijado antes de modelar: recall de la clase popular ≥ 0,70 (no perder artículos que sí
  iban a ser populares) y F1 macro ≥ 0,65 (que no gane prediciendo siempre "popular").
- Calidad: sin faltantes ni duplicados; atípicos fuertes (shares llega a 843.300 con mediana 1.400).
  Clases 53,4 % / 46,6 %.
- Muestra: 80 % estratificada por la variable objetivo con semilla 20, 31.715 artículos; la proporción de
  clases cambia menos de 0,001 puntos.

### 2. Guille — Preparación (1:30–2:50)

- Sacamos las 12 variables `kw_*` y `self_reference_*` porque resumen compartidos históricos y podrían
  filtrar información posterior; y LDA y sentimiento porque no se pueden recalcular para una noticia nueva.
  Quedan 25 variables aprobadas por el grupo.
- Imputación por mediana y escalado se ajustan dentro de cada fold; no se eliminó ninguna fila.
- Con ayuda de IA creamos 3 variables: total de elementos multimedia, proporción de videos y multimedia
  por palabra clave. Resultado honesto: no mejoran el F1 macro (0,6371 sin ellas, 0,6360 con ellas).
- PCA necesita 13 componentes para el 80 % de varianza y baja el F1 macro a 0,6265, así que no se usa.

### 3. Simón — Modelado y evaluación técnica (2:50–4:40)

- Partición 70/30 estratificada con semilla 20; los hiperparámetros se eligen con validación cruzada de 5
  folds solo en entrenamiento. La prueba se usa una sola vez.
- Líneas base: clase mayoritaria (F1 macro 0,35) y árbol de profundidad 5 (0,627 en CV). Alternativa:
  Random Forest con 12 combinaciones probadas; gana en CV con 0,6395.
- En prueba (9.515 artículos): F1 macro 0,6485, recall popular 0,6791, ROC-AUC 0,69. Supera al árbol
  (0,633) pero **no cumple el criterio**: le faltan 0,0015 en F1 macro y 0,021 en recall.
- Matriz de confusión: detecta 3.448 de 5.077 populares y deja fuera 1.629.
- Fuga: sin IDs ni URL compartidas. Encontramos 103 artículos de prueba sin texto con un gemelo exacto
  en entrenamiento; sin ellos el F1 macro queda en 0,649, así que no inflan el resultado.

### 4. Carlita — Demostración del dashboard (4:40–7:40)

Mostrar la URL en la barra del navegador al empezar.

1. **Pestaña 1, contexto y controles (≈ 1 min).** Leer el contexto y la fuente. Mover el **slider** de
   límite de shares de 10.000 a 3.000: cambian el histograma, el número de artículos y la mediana.
   Cambiar el **selector** a "Fin de semana" y luego a "Día de semana": el porcentaje de populares pasa de
   ~71 % a ~51 %. Explicar la línea punteada del umbral de 1.400 y leer el hallazgo con su implicación.
2. **Pestaña 2, resultados (≈ 45 s).** Métricas del modelo en prueba (coinciden con el Cuaderno 3, celda
   14), gráfico de barras, matriz de confusión con su lectura (falsos negativos = populares no
   priorizados) y la tabla del criterio de éxito marcando "No alcanzado".
3. **Pestaña 3, nuevo registro (≈ 1 min 15 s).**
   - Formulario: dejar los valores por defecto, elegir canal "world" y día "wednesday" → predecir
     (**No popular**, probabilidad 34,4 %). Cambiar solo el día a "saturday" → predecir (**Popular**,
     57,1 %). Comentar que el mismo borrador cambia de clase solo por el día programado, coherente con el
     hallazgo de la pestaña 1.
   - CSV: cargar `registros_validos.csv` → tabla con 3 predicciones y probabilidades.
   - Errores: cargar `registros_invalidos.csv` → tres mensajes claros (valor negativo, texto en una columna
     numérica, dos canales) y la app sigue funcionando. Si sobra tiempo, `registro_incompleto.csv`
     (falta una columna).

### 5. Benjamín — Evaluación, decisión y límites (7:40–9:30)

- Contraste con el criterio: recall 0,679 vs 0,70 y F1 macro 0,6485 vs 0,65 → **no se cumple**; se informa
  sin mover el umbral ni reentrenar sobre la prueba.
- Qué explica el modelo: el canal (world y entertainment) y el día de publicación son lo que más pesa;
  los artículos de sábado y domingo son populares en ~69–75 % de los casos frente a ~49–55 % entre semana
  (Cuaderno 1, celda 14).
- Decisión que puede informar: el editor jefe puede usar la probabilidad para ordenar la cola de promoción
  y reservar espacio de fin de semana, como apoyo y no como decisión automática.
- Antes de aplicarlo: un piloto A/B de algunas semanas con artículos recientes del propio medio, porque el
  patrón es descriptivo y no causal.
- Limitaciones: un solo medio y datos de 2013–2015; sin el texto original ni datos de promoción; la
  disponibilidad previa de algunas variables se basa en su definición; la señal es débil (ROC-AUC 0,69).
- Revisión con IA (pendiente hasta redactar el informe): mencionar una observación de la IA y qué hicimos con
  ella (tomarla de la tabla 8.3 del Anexo B del informe).
- Cierre: "El modelo mejora a la línea base, no llega a la meta que fijamos y por eso lo proponemos solo
  como apoyo para priorizar, con un piloto antes de usarlo."

## Checklist después de grabar

- [ ] Duración total ≤ 10:00 (ideal ≤ 9:40).
- [ ] Cada integrante habla al menos 1:00 de contenido sustantivo.
- [ ] Se ven pregunta, método, hallazgo, decisión, utilidad y limitaciones.
- [ ] La demo muestra los dos controles cambiando gráficos o indicadores, la lectura de un gráfico, un
      registro nuevo y un error manejado.
- [ ] El enlace del video se abre en una ventana de incógnito sin pedir permisos.
- [ ] El enlace quedó en la portada del informe.
