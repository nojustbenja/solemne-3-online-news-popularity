# Reglas de trabajo — Rol 3

Trabajar localmente en feat/rol-3-modelado; no modificar main, publicar ni descartar cambios existentes. Consultar README.md, docs/DIVISION_TRABAJO.md, docs/ROL3_METODOLOGIA.md, docs/ROL3_INTEGRACION.md, docs/ROL3_ESTADO.md y src/config.py al comenzar.

Alcance ampliado: Rol 1 (negocio, EDA y muestra, requisitos 1.1–2.7) y Rol 3 (modelado y evaluación 4.1–5.3); no implementar los roles 2, 4 o 5. Consultar docs/ROL1_METODOLOGIA.md y docs/ROL1_ESTADO.md. Registrar avance por bloques en ROL3_ESTADO.md y ROL1_ESTADO.md. No fabricar resultados ni presentar DEV como oficial; no modificar el umbral de 1400 ni los criterios de éxito según resultados. Separar muestra, train, CV y test; ajustar transformaciones solo en entrenamiento/fold; seleccionar por CV, nunca por test. Auditar fuga temporal y duplicados, documentar lo no comprobado. Nunca cargar joblib no confiable.

Priorizar dependencias disponibles, ejecución local y experimentos acotados; no repetir entrenamientos sin cambio de configuración. Terminar al verificar pruebas, notebook y artefactos o registrar exactamente el bloqueo, comandos y próximo paso. Mantener DEV y OFFICIAL en rutas separadas y OFFICIAL bloqueado si faltan entregables.

Iteración 4: el control contra la muestra DEV y el manifiesto reproducible se corrigieron y probaron, pero NO ejecutar entrenamiento OFFICIAL hasta obtener preparación Rol 2 real, criterio ratificado por el grupo y demás entregables. Grupo y semilla oficial: 20; 7319 solo reproduce DEV histórico. No sobrescribir resultados DEV ni confundir aprobación humana con hashes o campos declarados. Consultar `docs/DECISIONES_METODOLOGICAS.md`, `docs/ROL3_AUDITORIA_PARTICIONES_RESULTADOS.md` y `docs/ROL2_CONTRATO_INTEGRACION.md` antes de la integración.
