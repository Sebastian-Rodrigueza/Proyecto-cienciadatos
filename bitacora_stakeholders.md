# Bitácora de interacciones con el stakeholder

Proyecto Caudal-COL, Grupo 6, MINE-4101 (2026-20), ítem 12 de la entrega final.

**Organización y stakeholder.** La organización de referencia del caso de uso es XM S.A. E.S.P.; no fue posible establecer contacto con XM. El stakeholder que validó el problema, los KPIs y los resultados fue un **ingeniero ambiental, doctor en hidrología**, que corresponde al usuario de validación definido en el primer reporte (hidrólogo o profesional ambiental que completa series y calibra modelos).

**Cómo leer este documento.** Las tres interacciones siguen las fases de ASUM-DM del curso: definición del problema y de los KPIs, enfoque analítico con calidad y validación de los datos, y resultados del modelado. En cada una se separan tres cosas: lo que se presentó y lo que se recibió (según el registro del equipo), las decisiones técnicas que se tomaron y los artefactos del repositorio donde quedó la decisión.

## Resumen

| # | Fecha y medio | Equipo | Fase | Tema | Decisión técnica principal |
|---|---|---|---|---|---|
| 1 | 24 sep 2026, Google Meet | Juan Sebastián Rodríguez, Andrés Felipe Méndez, Rafael Yecid Porras, Juan David Guzmán | Entendimiento del negocio | Problema, usuarios y KPIs | CAMELS-COL v3 como fuente única; el problema relevante son las cuencas sin estación (origen de P2, KPI 1 y KPI 2) |
| 2 | 15 oct 2026, Google Meet | Juan Sebastián Rodríguez | Enfoque analítico y calidad de los datos | Limpieza y validación | Tratamiento de calidad (Hargreaves, 248 de 346 cuencas) y validación doble: temporal para P1 y espacial para P2 |
| 3 | 28 nov 2026 (fecha por confirmar), Google Meet | Juan David Guzmán | Modelado y evaluación | Resultados del modelo | Modelo aceptable pero por debajo de las metas; se completan el LSTM, el bootstrap de P3 y las versiones v2 y v3 |

## Interacción 1. Definición del problema, los usuarios y los KPIs (24 de septiembre)

**Qué se presentó.** El enfoque del problema de las cuencas sin estación de aforo y su efecto en la estimación de aportes a embalses; los usuarios, sus procesos y sus dolores; y los KPIs propuestos.

**Qué se acordó.**
- La fuente de datos y la forma de acceder a ella (CAMELS-COL v3, descargada de Zenodo y unida por `gauge_id`, el código IDEAM de la estación).
- La validez del problema: el caso relevante son las cuencas sin estación, no solo la precisión donde ya hay medición.
- La comprensión de los términos con el diccionario de datos.

**Decisiones técnicas que salen de aquí.**
1. **P2** se formula como una pregunta propia: el modelo debe estimar en cuencas que nunca vio, lo que exige una validación espacial y que el modelo no use caudal de días anteriores.
2. **KPI 1:** error de volumen mensual, EVM = Σ|V est. − V obs.| / ΣV obs. por cuenca, con meta de que el 70 % de las cuencas no vistas tenga EVM ≤ 15 %.
3. **KPI 2:** alerta de creciente = caudal estimado sobre el percentil 95 de la cuenca, con recall ≥ 0,70 y precisión ≥ 0,50.
4. **KPI 3** (costo por cuenca cubierta) y el valor esperado del KPI 2 quedan sujetos a costos que el sector debe validar.

**Artefactos.** `explorar_camels_col.ipynb`, `diccionario_datos.md`, `proyecto fase 1 (v2).pdf`.

## Interacción 2. Enfoque analítico, calidad y validación (15 de octubre)

**Qué se presentó.** Los hallazgos de calidad de la primera entrega: evapotranspiración MSWX 2,7 veces la de Hargreaves, 55 cuencas con más caudal que lluvia, 18.281 vacíos de fechas y las banderas de descarte (248 de 346 cuencas conservadas), junto con el diseño de la validación temporal y espacial.

**Qué se acordó.** Confirmación del abordaje frente a las soluciones propuestas. El equipo planteó el alcance de la primera entrega y se sugirió revisar los resultados del ejercicio para la segunda.

**Decisiones técnicas que salen de aquí.**
1. **Forzantes:** recalcular la evapotranspiración con Hargreaves (FAO-56) y no usar la de MSWX.
2. **Selección de cuencas:** seis banderas de descarte; entre ellas, caudal mayor que la lluvia (55 cuencas), que indica lluvia satelital subestimada o delimitación errónea. Quedan 248 cuencas.
3. **Validación temporal (P1):** partición 60/20/20 cronológica dentro de cada cuenca, con la prueba usada una sola vez.
4. **Validación espacial (P2):** cinco particiones por cuencas completas, con las anidadas siempre juntas, para que ninguna cuenca de prueba esté conectada con una de entrenamiento.
5. **Cambio frente a la primera entrega:** la prueba fija 2016 a 2022 se abandona porque 61 de las 248 cuencas quedaban con menos de un año de caudal para evaluar.

**Artefactos.** `codigo/limpiar_series.py`, `codigo/aplicar_banderas.py`, `notebooks/limpieza_series.ipynb`, `notebooks/preparacion_datos.ipynb`, `notebooks/validacion_particion.ipynb`.

## Interacción 3. Resultados del modelado (28 de noviembre, fecha por confirmar)

**Qué se presentó.** El repositorio del proyecto, recorrido con el stakeholder, con la comparación de los modelos entonces disponibles (Ridge, Random Forest y gradient boosting) y su desempeño en cuencas con y sin estación.

**Qué se recibió.**
- El ejercicio le pareció muy bueno y los resultados, interesantes.
- Consideró aceptable el desempeño del modelo.
- Sobre el LSTM se le explicó que estaba fuera del alcance del curso; el equipo había intentado ejecutarlo, pero el entrenamiento no terminó a tiempo para la presentación.

**Decisiones técnicas que salen de aquí.**
1. **Presentación de resultados:** como un modelo aceptable que no alcanza las metas de NSE del primer reporte, con la limpieza, la corrección de la evapotranspiración, las banderas y los modelos probados explicados a fondo.
2. **Alineación con la rúbrica:** el modelado se reorganiza en torno a P1, P2 y P3 de la versión 2 del primer reporte, y se termina el LSTM para responder P3 como estaba planteada.
3. **Tres versiones con el mismo protocolo (mismos folds):**
   - **v1:** los datos de la preparación; Ridge, Random Forest, gradient boosting y LSTM en Keras, con 32 configuraciones de hiperparámetros.
   - **v2:** ocho cambios sobre el gradient boosting (objetivo en raíz y en logaritmo, lluvia reciente, sin evapotranspiración, pesos por inverso de la varianza y de la desviación por cuenca, más capacidad y un modelo por región) para atacar los picos recortados y el poco uso de la lluvia del día.
   - **v3:** LSTM en PyTorch sobre GPU, preentrenado con todas las cuencas y ajustado por región, con pérdida NSE*.

**Resultados de esas decisiones** (mediana de NSE por cuenca en prueba):

| Versión | Modelo | Con estación (meta 0,70) | Sin estación (meta 0,50) |
|---|---|---|---|
| v1 | Ridge (línea base) | 0,200 | 0,124 |
| v1 | Random Forest | 0,365 | 0,205 |
| v1 | **Gradient boosting (modelo final)** | 0,373 | 0,207 |
| v1 | LSTM (Keras, CPU) | 0,349 | 0,174 |
| v2 | Gradient boosting con pesos por cuenca | 0,374 | 0,216 |
| v3 | LSTM global | 0,370 | 0,177 |
| v3 | LSTM ajustado por región | 0,382 | 0,170 |

- **P3 con bootstrap pareado:** el LSTM mejora a Ridge en 0,160 con estación (IC 95 %: 0,127 a 0,197) y en 0,038 sin estación (0,013 a 0,065), por debajo de los 0,10 exigidos; frente al Random Forest no mejora (−0,012 con estación, IC −0,023 a −0,003).
- **v2:** ningún cambio supera en más de 0,002 el NSE de validación espacial de la v1; la mejor variante (pesos por varianza) queda en 0,374 y 0,216 en prueba, con una diferencia frente a la v1 que no se distingue de cero sin estación.
- **v3:** el ajuste por región mejora 0,016 con estación y empeora sin estación.
- **Modelo final del producto:** gradient boosting v1, el más simple dentro del margen de 0,02 del mejor en validación espacial. La aplicación permite consultar también la v2 y la v3.

**Artefactos.** `notebooks/modelado.ipynb`, `notebooks/modelado_v2.ipynb`, `notebooks/modelado_v3.ipynb`, `codigo/modelado*.py`, `codigo/lstm.py`, `codigo/lstm_torch.py`, `app/`.

## Evolución del enfoque analítico

| Decisión | Interacción | Dónde quedó |
|---|---|---|
| P1, P2 y P3 como subpreguntas con metas medibles | 1 | `proyecto fase 1 (v2).pdf`, `notebooks/modelado.ipynb` |
| KPI 1 (EVM mensual) y KPI 2 (alertas sobre el percentil 95) | 1 | `codigo/modelado.py` (`evm_documento`), `app/` (volumen mensual y alertas) |
| Hargreaves en lugar de la evapotranspiración de MSWX | 2 | `codigo/limpiar_series.py` |
| Seis banderas de descarte, 248 de 346 cuencas | 2 | `codigo/aplicar_banderas.py` |
| Validación temporal 60/20/20 y espacial en 5 particiones | 2 | `notebooks/validacion_particion.ipynb` |
| Versiones v2 y v3 con el mismo protocolo | 3 | `notebooks/modelado_v2.ipynb`, `notebooks/modelado_v3.ipynb` |
| Revisar las metas: NSE cercano a 0,5 con estación y a 0,3 sin estación, para un modelo sin caudal de días anteriores | 3 | `conclusiones.md` |

**Conclusión técnica.** La evidencia apunta a que el límite está en los datos de entrada (lluvia satelital, cuencas intervenidas y ausencia de caudal de días anteriores) y no en el algoritmo: tres familias de modelos y diez variantes quedan dentro de un rango estrecho de NSE. Esa explicación no está demostrada; falta el experimento de control con el caudal del día anterior como entrada.

## Pendientes de verificación por el equipo

- Confirmar la fecha de la interacción 3 (28 de noviembre de 2026) y quiénes participaron en cada reunión.
- Confirmar que la retroalimentación del stakeholder está transcrita con fidelidad, en especial el juicio de «aceptable» de la interacción 3.
- Confirmar qué se presentó exactamente en cada reunión; las decisiones técnicas de cada bloque se derivan de ese registro y de los artefactos del repositorio.
- Registrar, si existen, los intentos de contacto con XM y sus fechas.
