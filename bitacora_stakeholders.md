# Bitácora de interacciones con el stakeholder

Proyecto Caudal-COL, Grupo 6, MINE-4101 (2026-20). La organización de referencia del caso de uso es XM S.A. E.S.P.; **no fue posible establecer contacto con XM**. El stakeholder que validó el problema, los KPIs y los resultados fue un **ingeniero ambiental, doctor en hidrología**, que corresponde al usuario de validación definido en el primer reporte (hidrólogo o profesional ambiental).

## Resumen

| # | Fecha | Medio | Participantes del equipo | Tema | Acuerdo principal |
|---|---|---|---|---|---|
| 1 | 24 sep 2026 | Google Meet | Juan Sebastián Rodríguez, Andrés Felipe Méndez, Rafael Yecid Porras, Juan David Guzmán | Definición del problema, usuarios y KPIs | Definición de fuentes de datos, validación del problema y dinámica de grupo |
| 2 | 15 oct 2026 | Google Meet | Juan Sebastián Rodríguez | Enfoque analítico, limpieza y validación | Revisión de aspectos a tener en cuenta para la primera entrega |
| 3 | 28 nov 2026 (fecha por confirmar) | Google Meet | Juan David Guzmán | Resultados del modelo | El modelo se considera aceptable; el equipo completa después el LSTM y las versiones v2 y v3 |

## Cómo influyó cada interacción en el enfoque analítico

El enfoque analítico parte de una pregunta central: ¿un modelo regional estima el caudal diario en cuencas sin estación con un error lo bastante bajo para calcular aportes a embalses? Esa pregunta se divide en tres subpreguntas:
- **P1:** ¿el modelo es confiable en cuencas con estación?
- **P2:** ¿sigue siéndolo en cuencas sin estación?
- **P3:** ¿el LSTM agrega valor frente a la regresión lineal y al Random Forest?

Cada interacción ajustó una parte de ese enfoque:

| Interacción | Componente del enfoque | Qué se definió o ajustó |
|---|---|---|
| 1. Definición | Problema, datos y KPIs | Se adoptó CAMELS-COL como fuente única, unida por el código IDEAM de la estación, y se validó el diccionario de datos. Se confirmó que el problema relevante son las cuencas sin estación y su efecto en los aportes a embalses. Eso dio origen a P2 y a los KPIs de volumen mensual (KPI 1) y de crecientes (KPI 2) |
| 2. Enfoque y preparación | Calidad de los datos y estrategia de validación | Se confirmó el tratamiento de los hallazgos de calidad: recalcular la evapotranspiración con Hargreaves y descartar cuencas con banderas no corregibles (se conservan 248 de 346). También se confirmó la validación doble: temporal (60/20/20 cronológico dentro de cada cuenca) para P1 y espacial (5 folds de cuencas completas, sin separar cuencas anidadas) para P2 |
| 3. Resultados | Evaluación de P1 a P3 y alcance del modelo | El stakeholder consideró aceptable el desempeño (NSE mediano de 0,37 con estación y 0,21 sin estación), aunque no alcanza las metas de 0,70 y 0,50. Después de la reunión, el equipo completó el LSTM, evaluó P3 con bootstrap pareado y probó las versiones v2 y v3. Ninguna mueve el resultado de forma útil, y el gradient boosting v1 se mantiene como modelo final del producto. El equipo propone revisar las metas: NSE cercano a 0,5 con estación y a 0,3 sin estación |

## Interacción 1. Definición de la problemática y del producto

- **Qué se presentó:** qué enfoque podría tener el problema de las cuencas sin estación de aforo y su efecto en la estimación de aportes a embalses, los usuarios y sus dolores y los KPIs propuestos.
- **Acuerdos:** definición de fuentes de datos, validación del problema y dinámica de grupo. Se confirmó la fuente de datos y cómo se accedería a ella para el desarrollo del proyecto. Se revisaron las fuentes con su diccionario de datos y se validó la comprensión de los términos con el stakeholder.

## Interacción 2. Enfoque analítico y preparación de los datos

- **Qué se presentó:** hallazgos iniciales para la primera entrega: hallazgos de calidad (evapotranspiración 2,7 veces la de Hargreaves, 55 cuencas con más caudal que lluvia), banderas de descarte (248 de 346 cuencas conservadas) y validación temporal y espacial.
- **Acuerdos:** confirmación del abordaje del problema sobre las soluciones propuestas. El equipo planteó el alcance de la primera entrega y se sugirió revisar, para la segunda, los resultados del ejercicio.

## Interacción 3. Presentación de resultados del modelo

- **Qué se presentó:** el repositorio del proyecto, recorrido directamente con el stakeholder, con la comparación de los modelos propuestos (Ridge, Random Forest y gradient boosting) y su desempeño en cuencas con y sin estación.
- **Retroalimentación:**
  - El ejercicio le pareció muy bueno y los resultados, interesantes.
  - Consideró que el desempeño del modelo es aceptable.
  - Sobre el LSTM, se le explicó que estaba fuera del alcance del curso. El equipo intentó ejecutarlo, pero el entrenamiento no terminó de correr para la presentación.
- **Acuerdos y decisiones posteriores del equipo:**
  1. Presentar los resultados como un modelo aceptable que no alcanza las metas de NSE del primer reporte. Una conclusión válida es que, con un modelo tabular y la lluvia satelital disponible, no fue posible llegar a esas metas.
  2. En las conclusiones y la sustentación, explicar a fondo la limpieza, la corrección de la evapotranspiración (Hargreaves), las banderas de descarte y los modelos probados.
  3. Alinear el notebook de modelado con las subpreguntas P1, P2 y P3 de la versión 2 del primer reporte, y terminar el entrenamiento del LSTM para responder P3 como estaba planteada.
  4. Probar mejoras del modelo, con los mismos folds y el mismo protocolo:
     - **v1:** los datos de la preparación, con el protocolo actual.
     - **v2:** se cambian el objetivo y las variables para atacar los picos recortados y el poco uso de la lluvia del día.
     - **v3:** un modelo preentrenado con ajuste fino.
- **Resultado de esas decisiones:**
  - **LSTM (v1).** Se entrenó con 4 configuraciones. Queda en un NSE de 0,349 con estación y 0,174 sin estación, y no agrega valor frente al Random Forest.
  - **v2.** Ninguno de los ocho cambios mejora más de 0,002 en validación espacial. En prueba, la mejor variante queda en 0,374 y 0,216.
  - **v3.** El LSTM preentrenado y ajustado por región mejora un poco con estación (0,382) y empeora sin estación (0,170).
  - **Modelo final del producto.** Se mantiene el gradient boosting v1, el mejor en cuencas sin estación entre los modelos de la v1 (NSE 0,373 y 0,207).

**Conclusión:** la evidencia apunta a que el límite está en los datos de entrada y no en el modelo. Esa explicación no está demostrada: falta el experimento de control con el caudal del día anterior como entrada.

## Pendientes de verificación por el equipo

- Confirmar la fecha de la interacción 3 (28 de noviembre de 2026) y quiénes participaron en cada reunión.
- Confirmar que la retroalimentación del stakeholder está transcrita con fidelidad, en especial el juicio de "aceptable" de la interacción 3.
- Registrar, si existen, los intentos de contacto con XM y sus fechas.
