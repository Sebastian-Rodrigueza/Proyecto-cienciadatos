# Conclusiones

## Resumen ejecutivo

Fuentes: 
- `notebooks/modelado.ipynb` (v1),
- `modelado_v2.ipynb` (v2) y
- `modelado_v3.ipynb` (v3).
  
Selección del modelo:

**Modelo final del producto: gradient boosting v1** (`salidas/modelos/modelo_final.joblib`). Es el más simple dentro del margen de 0,02 del mejor en validación espacial; la v2 y la v3 no mejoran de forma comprobada y la aplicación permite consultarlas.

**Pregunta central:** ¿un modelo regional entrenado con CAMELS-COL estima el caudal diario en cuencas sin estación con un error lo bastante bajo para calcular aportes a embalses?

**No, con los datos disponibles, pero el modelo sí realiza una aproximación que no se descarta para aplicarlo cuando se tengan datos complementarios.**
- Cuatro enfoques distintos llegan al mismo techo: gradient boosting, ajustes de objetivo y variables, LSTM, y LSTM
  preentrenado con ajuste por región.
- Ese techo es un NSE mediano de 0,35 a 0,38 en cuencas con estación y de 0,17 a 0,22 en cuencas sin estación.
- La evidencia apunta a que el límite está en la información de entrada (la lluvia satelital y las cuencas con caudal
  intervenido) y no en el algoritmo.

## A. ¿Se cumplieron los objetivos del proyecto?

| Objetivo | Estado | Evidencia |
|---|---|---|
| General: producto de datos que estime el caudal medio diario, también sin estación, para apoyar la estimación de aportes a embalses | Parcial | El producto existe y funciona (modelo, API REST y aplicación web), pero la estimación no es lo bastante confiable para apoyar aportes a embalses: NSE mediano de 0,21 sin estación frente a una meta de 0,50, y solo el 2,8 % de las cuencas sin estación con error de volumen mensual ≤ 15 % |
| 1. Documentar y explorar las 346 cuencas, con un reporte de calidad por región | Cumplido | Primer reporte y `limpieza_series.ipynb`: se conservan 248 cuencas tras seis banderas de calidad |
| 2. Entrenar y comparar una regresión lineal, un Random Forest y un LSTM, con y sin estación | Cumplido en construcción; las metas de desempeño no se alcanzan | v1: Ridge, Random Forest, gradient boosting y LSTM, con 32 configuraciones. v2: ocho variantes del gradient boosting. v3: LSTM preentrenado en GPU y ajustado por región |
| 3. Prototipo con modelo, API REST y aplicación web, validado con un profesional del sector | Parcial | El modelo final está listo (`modelo_final.joblib`), y la API REST y la aplicación web están construidas y probadas en local (`app/`). Quedan pendientes la prueba de las imágenes de Docker y los costos del KPI 3. El stakeholder consideró el modelo aceptable (28 de noviembre) |

| Subpregunta | Meta | Resultado (gradient boosting v1) | ¿Cumple? |
|---|---|---|---|
| P1. Cuencas con estación | NSE y KGE medianos ≥ 0,70 | NSE 0,373 (IC 95 %: 0,323 a 0,399); KGE 0,499 | No |
| P2. Cuencas sin estación | NSE mediano ≥ 0,50 | NSE 0,207 (IC 95 %: 0,131 a 0,249); entre 0,200 y 0,212 según la semilla de los folds | No |
| P3. ¿El LSTM agrega valor? | IC 95 % excluye 0 y mejora mediana ≥ 0,10 | Frente a Ridge: +0,160 con estación (cumple) y +0,038 sin estación (no llega a 0,10). Frente a Random Forest: −0,012 y −0,022, sin valor agregado | Solo frente a Ridge con estación |
| P3. ¿El modelo escogido agrega valor? | Mismo criterio | Frente a Ridge: +0,164 con estación (IC 0,142 a 0,210, cumple) y +0,058 sin estación (IC 0,024 a 0,083, no cumple). Frente a Random Forest y al LSTM no se distingue de cero | Solo frente a Ridge con estación |

**Cuántas cuencas cumplen (gradient boosting v1):** con estación, solo 25 de 248 (10 %) alcanzan un NSE ≥ 0,70 y 23 tienen NSE negativo; sin estación, 40 de 248 (16 %) alcanzan un NSE ≥ 0,50 y 72 tienen NSE negativo, es decir, el modelo es peor que usar el caudal medio de la cuenca.

**Resultados por región:**
- El Orinoco llega a un NSE de 0,69 con estación y de 0,53 sin estación.
- El Magdalena-Cauca y el Caribe quedan cerca de 0,30 con estación.
- Sin estación, el Caribe y el Amazonas no se distinguen de cero: sus intervalos incluyen valores negativos.
- El NSE crece con el área de la cuenca: ρ de Spearman = 0,51 con estación y 0,30 sin estación.

**Versiones v2 y v3:**
- **v2:** ninguno de los ocho cambios mejoró el resultado de forma útil. Se probaron el objetivo en raíz o en logaritmo, cinco variables de lluvia reciente, quitar la ETP, pesos por cuenca, más capacidad y un modelo por región. La mejor variante, con pesos por cuenca, gana 0,006 de NSE mediano.
- **v3:** el LSTM preentrenado y ajustado por región es el mejor con estación (NSE 0,382 y KGE 0,518), pero solo 0,016 por encima del gradient boosting, y queda el resultado da un resultado más bajo en cuencas sin estación (0,170).

## B. ¿Cuáles fueron las mayores dificultades?

1. **Calidad de los forzantes:** La evapotranspiración de MSWX es 2,7 veces la de Hargreaves y hubo que recalcularla. En 55 cuencas sale más agua de la que llueve, lo que indica lluvia satelital subestimada, y se excluyeron. Eso deja fuera justo a las cuencas más húmedas (Amazonas, Pacífico y Orinoco).
2. **Registros incompletos:** Hay 18.281 vacíos de fechas, caudales congelados y picos aislados. De las 346 cuencas originales, 286 tienen datos en al menos el 80 % de los días en 1990 y solo 123 en 2022, de modo que el período de prueba es el menos poblado; por eso la prueba fija 2016–2022 del primer reporte se cambió por una partición cronológica dentro de cada cuenca.
3. **Sesgo regional:** El 53 % de las cuencas está en Magdalena-Cauca. El Amazonas tiene 11 cuencas evaluables y el Pacífico 20, por lo que sus métricas tienen intervalos muy amplios.
4. **Validación honesta en cuencas sin estación:** Las cuencas anidadas obligaron a armar los folds por grupos de cuencas conectadas. Partir los días al azar habría inflado el NSE de 0,41 a 0,60.
5. **Costo computacional y alcance:** El LSTM no se vio en el curso, pero se analizó y referenció para tomarlo como insumo del ejercicio por su potencial validez dentro del ejercicio. Tomó unas 12 horas en CPU con solo 4 configuraciones, y la v3 necesitó GPU.
6. **Métricas.** El NSE no tiene cota inferior: unas pocas cuencas con caudal muy bajo y poco variable dan NSE muy negativos (−92 con estación y hasta −1.372 sin estación). Por eso se reportan medianas e intervalos por bootstrap, en lugar de pruebas t.

## C. ¿Cómo se impactarían los KPIs con usuarios reales?

| KPI | Meta | Resultado (gradient boosting v1) | Impacto esperado |
|---|---|---|---|
| KPI 1. Error de volumen mensual (EVM) | ≥ 70 % de las cuencas sin estación con EVM ≤ 15 % | 2,8 % de las cuencas sin estación (EVM mediano de 33 %). En cuencas con estación: 13,0 % (EVM mediano de 24 %) | **La estimación mensual no es utilizable todavía** para planear aportes a embalses. Sirve para describir la estacionalidad, no para cuantificar volúmenes |
| KPI 2. Detección de crecientes | recall ≥ 0,70, precisión ≥ 0,50 y valor esperado > 0 | Medianas por cuenca: recall 0,17 y precisión 0,50. La precisión cumple la meta solo en apariencia: con estación, 12 cuencas tienen precisión 1 y 17 tienen precisión 0; sumando todas las cuencas, el recall es 0,18 y la precisión 0,48 con estación, y 0,24 y 0,31 sin estación. Bajando el umbral al 60 %, el recall mediano sube a 0,76 pero la precisión cae a 0,22. | Detecta 1 de cada 6 crecientes. **No es apto para alertas**, que además son competencia del IDEAM |
| KPI 3. Costo por cuenca cubierta | Menor que el de instalar una estación o calibrar por cuenca | No calculado. Solo 40 de las 248 cuencas sin estación alcanzan un NSE ≥ 0,50 | Con el desempeño actual, el costo por cuenca cubierta se estima que sería alto. De momento no hay cómo calcularlo para definir qué tanto |

## D. ¿Qué condiciones deberían tener los datos para obtener mejores resultados?

La v2 y la v3 mostraron que cambiar el modelo no cierra la brecha. Lo que más puede ayudar son mejores datos:
- **Mejor lluvia:** combinar CHIRPS con pluviómetros del IDEAM, o usar lluvia de mayor resolución en zonas de montaña. La lluvia acumulada es la entrada que más pesa en el modelo.
- **Más estaciones y registros más continuos** en el Caribe, el Amazonas y el Pacífico. La completitud en los datos y los problemas de calidad identificados podrían aportar si logran ser resueltos.
- **Información de regulación y captaciones** (embalses, distritos de riego, acueductos). Con ella, una bandera de caudal muy bajo podría detectar cuencas intervenidas.
- **Licencias:** reemplazar la temperatura y la ETP de MSWX para permitir un uso comercial por parte de XM, para lograr un mejor enfoque y la explotación de los datos.

## E. ¿El mejor modelo es suficiente para resolver el problema?

**No para el uso operativo planteado, sí como prototipo y como línea base.** El modelo final es el gradient boosting v1.
- **Para qué sirve:** describir el régimen estacional en cuencas grandes, en especial en la Orinoquía, y comparar cuencas entre sí.
- **Para qué no sirve todavía:** cuantificar volúmenes mensuales, alertar crecientes ni estimar el caudal diario en cuencas sin estación.
- **Por qué:** recorta los picos, sobreestima los estiajes y responde a la humedad acumulada, más que al aguacero del día. En la cuenca típica, el caudal que se supera el 1 % del tiempo queda en el 73 % del observado y el estiaje (el superado el 95 % del tiempo), 29 % por encima; en los días sobre el percentil 95 de cada cuenca estima en mediana el 59 % del caudal medido, y en los de caudal bajo (bajo el percentil 25), entre el 145 % (con estación) y el 169 % (sin estación). La correlación mediana con el caudal medido es de 0,66 con estación y 0,61 sin estación, pero la variabilidad estimada es el 72 % de la real: acierta el momento y falla el tamaño.

**Próximos pasos:**
1. Conseguir los datos de lluvia de mejor calidad (pluviómetros del IDEAM) y reentrenar con el mismo protocolo.
2. Agregar estaciones en las regiones con pocas cuencas para lograr obtener más información que sirva para el entrenamiento del modelo.
3. Crear una bandera para cuencas con caudal muy bajo y revisar las cuencas intervenidas.
4. Probar una regionalización en dos etapas: primero el caudal medio de la cuenca y luego su variación diaria.
5. Revisar las metas con el stakeholder cuando se logre obtener una mejora en los datos recibidos. Para un modelo sin caudal de días anteriores, unas metas realistas serían un NSE cercano a 0,5 en cuencas con estación y a 0,3 sin estación.
