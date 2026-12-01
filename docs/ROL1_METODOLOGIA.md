# Rol 1 — metodología, decisiones anteriores al modelado

Antes de cualquier entrenamiento, el 1 de diciembre de 2026 se fijan como propuesta pendiente de ratificación grupal: recall positivo >= 0.70 y F1 macro >= 0.65; optimización por F1 macro. Recall positivo mide detección de artículos potencialmente populares y F1 macro equilibra ambas clases. No modificar para acomodar resultados. Umbral fijo: is_popular = 1 si shares >= 1400; no es universal. La documentación .names UCI cita este corte en el trabajo previo.

Contexto: medio digital con recursos de promoción limitados; usuario editor jefe o responsable editorial; decisión priorizar recursos según popularidad potencial. Pregunta: ¿se puede clasificar popularidad esperada a partir de atributos editoriales, multimedia, temáticos y lingüísticos disponibles antes de publicación? Clasificación binaria supervisada. Predicción no prueba calidad, causalidad ni efecto de promoción.

Muestreo DEV: 80% estratificado, sin reemplazo, random_state 7319; conservar identificador de fila fuente y URL como metadatos, sin eliminar filas. La muestra definitiva requiere número de grupo. El EDA describe la población completa sin usarlo para ajustar transformaciones ni seleccionar variables del modelo. No imputar, escalar, filtrar atípicos ni aplicar PCA globalmente. La calidad se evalúa descriptivamente, IQR no demuestra error. Rol 2 decide preparación definitiva y PCA.

Fuentes comprobadas antes del modelado: guía CRISP-DM 1.0, figuras 4 y 5, páginas 16–18 y 20–22 (tareas Determine Business Objectives, Assess Situation, Determine Data Mining Goals, Describe Data, Explore Data y Verify Data Quality).[2] Ficha UCI y archivo .names original suministrado en la descarga oficial.[1] Resultados DEV no son evidencia oficial.

La ficha y el archivo .names indican 39.797 registros y 58 atributos predictivos.[1] El CSV descargado contiene efectivamente 39.644 filas y 61 columnas (58 predictoras, dos metadatos y shares). El estudio citado en .names emplea el corte 1400; no es universal.[1] Ficha UCI: Fernandes, Vinagre, Cortez y Sernadela (2015), DOI 10.24432/C5NS3V, licencia CC BY 4.0.[1] El archivo .names nombra tres creadores, diferencia conservada como evidencia. El CSV original contiene espacios en los nombres de 60 columnas; se eliminan únicamente al cargar, sin alterar bytes originales.

## Sources

[1] https://archive.ics.uci.edu/dataset/332/online+news+popularity — UCI Online News Popularity
[2] https://www.cs.unibo.it/~danilo.montesi/CBD/Beatriz/1107356429_CrispDM1.0.pdf — CRISP-DM 1.0
