# Declaración de uso de inteligencia artificial

## Herramienta

Claude Code (Anthropic), usado como asistente desde la terminal y VS Code. Escribió y ejecutó código en el equipo, y redactó textos, siempre a partir de lo que el equipo pidió.

## Partes en las que se usó

| Parte | Uso de IA | Revisión del equipo |
|---|---|---|
| Primera entrega (exploración y reporte) | Notebook de exploración, diccionario de datos, propuesta de las pruebas estadísticas (t de Welch, chi-cuadrado, Spearman, PCA) y redacción del reporte. | El equipo ejecutó el código, contrastó los hallazgos con los archivos originales y las cifras de contexto con sus fuentes, y aprobó el texto. |
| Modelos v1, v2 y v3 (`codigo/`, `notebooks/modelado*.ipynb`) | Código del LSTM (Keras en CPU y PyTorch en GPU), de las ocho variantes de la v2, del preentrenamiento con ajuste fino por región de la v3, de la evaluación (P1 a P3, KPIs, gráficas) y ejecución de los entrenamientos. | El equipo definió el protocolo de validación y las metas, y las cifras de los documentos se contrastaron con las salidas de los notebooks. |
| Producto de datos (`app/`) | API REST (FastAPI), aplicación web (Streamlit con una página HTML), Dockerfile, pruebas de la API y el script que arma los datos de la aplicación. | El equipo revisó la aplicación; las pruebas de la API pasan y la ejecución local funciona. Las imágenes de Docker no se han construido ni probado. |
| Reporte ejecutivo, diapositivas y guion (`documentos/`) | Redacción del reporte, de las gráficas de diagnóstico, de las diapositivas técnicas y del guion de 10 minutos por orador, con cifras tomadas de las salidas de los modelos. | El equipo revisa y aprueba los textos antes de entregar. |
| Bitácora y conclusiones | Estructura de la bitácora a partir de las notas del equipo y revisión de las conclusiones contra las salidas de los modelos y los objetivos, con corrección de cifras inconsistentes. | El equipo aportó las sesiones con el stakeholder y las conclusiones; la fecha de la tercera sesión sigue por confirmar. |

## Prompts más relevantes

Los cuatro prompts más extensos y de mayor complejidad, con un fragmento del código que generó la IA en cada caso. Están transcritos con la ortografía corregida; el material pegado en el prompt (criterios, retroalimentación, rúbrica) va tal cual.

### 1. Limpieza de todas las cuencas y banderas de descarte

> Espera la limpieza de todas las cuencas y necesito que partamos del dataset inicial. Es la escorrentía: eliminar esas cuencas, corregir en todo el dataset la ETP y las filas NA en el calendario que no había. Ya tengo criterio de las banderas:
>
> - f_q_gt_p: el caudal es mayor que la precipitación (q greater than p). Esta sí la comprobé: coincide exactamente con runoff_ratio > 1.
> - f_regime_mismatch: el régimen del caudal (cuándo sube y cuándo baja en el año) no coincide con el de la lluvia.
> - f_flatline: el caudal se queda en una línea plana, con el mismo valor muchos días seguidos.
> - f_nested_inconsistent: la cuenca está dentro de otra y los caudales no cuadran; por ejemplo, la de abajo lleva menos agua que la de arriba.
> - f_delineation: el contorno de la cuenca, o sea su área, está mal trazado.
> - f_twin_mismatch: hay dos estaciones casi en el mismo punto y sus datos no coinciden.
>
> Pero espera, vamos por pasos. Se cortó; responde con calma y contundencia.

Fragmento generado (`codigo/aplicar_banderas.py`):

```python
d["f_q_gt_p"] = d.runoff_ratio > 1
d["f_flatline"] = d.pct_rachas7 >= FLAT_PCT
```

### 2. Corrección de la primera entrega y KPIs de negocio

> Corrijamos lo que dices:
>
> - Conectar el proyecto con una organización real. Hoy XM aparece solo como referencia. Busquen un contacto en XM, una generadora o el IDEAM que valide el problema y el uso de las estimaciones, o definan la organización con la que de verdad trabajan.
> - Definir KPIs de negocio. NSE y KGE miden el modelo, no el impacto. Propongan indicadores como el error en el aporte de agua a un embalse o las crecientes detectadas a tiempo.
> - Profundizar las conclusiones. Expliquen qué significa cada hallazgo para quien usaría el producto y propongan una acción concreta para cada uno: vacíos largos, región Orinoco y corrección de la lluvia satelital.
> - Complementar el análisis exploratorio con una gráfica de cómo se distribuyen en el tiempo los datos faltantes, y expliquen cómo la poca información del Orinoco afecta la validación.
>
> Esto me lo corrigen, pero ya hicimos una parte en el documento v2. Revisa lo que tenemos, tanto de la entrega 1 como de la 2, y arregla el análisis principal de la entrega 1. Creemos otro notebook del 20 % inicial. Ahí limpiamos unas cosas con escorrentía y quitamos unos años; dime qué hicimos y explícalo dentro del 20 % de la segunda entrega.

Fragmento generado (`codigo/modelado.py`, KPI 1: error de volumen mensual):

```python
d = pred.assign(mes=pred.Fecha.dt.to_period("M"))
t = d.groupby(["gauge_id", "mes"]).agg(obs=("q", "sum"), est=(col, "sum"), n=("q", "size"))
t = t[(t.n >= min_dias) & (t.obs > 0)].assign(err=lambda x: (x.est - x.obs).abs())
g = t.groupby("gauge_id")
return (g.err.sum() / g.obs.sum()).rename("EVM")
```

### 3. Preparación de los datos

> [Texto de la rúbrica] Describir el proceso y mostrar evidencia de los datos preparados previos al entrenamiento de los modelos y/o a la construcción del dashboard. No olvide detallar los diferentes procesos de transformación implementados como creación de nuevas características, codificación de variables categóricas, normalización, imputación de datos faltantes, estandarización, entre otros. Se recomienda realizar un diagrama de bloques funcional con los diferentes procesos implementados.
>
> Esto es lo que pide, pero estás dejando muchas cosas fuera y superficiales. Guíate del notebook de limpieza, que está muy bien, y usa las métricas y gráficas de las actividades.

Fragmento generado (`codigo/preparar_datos.py`, características de la serie):

```python
out["q"] = s.Caudal * 86.4 / area                      # mm/día; NaN en los días no ok
out["P"] = s.Precipitacion
for w in VENTANAS_P:                                    # exige la ventana completa: sin NaN dentro
    out[f"P{w}"] = s.Precipitacion.rolling(w, min_periods=w).sum()
out["ETP30"] = s.ETP_.rolling(30, min_periods=30).mean()
```

### 4. Versiones v1, v2 y v3 de los modelos

> Vamos a hacer v1, v2 y v3: v1 con los datos normales, y v2 con algún ajuste del modelo o de las variables para tratar de mejorar el modelo y que nos cumpla la métrica; esas v1 y v2, y además una posible v3, para que usemos algún modelo preentrenado y hacer ajuste fino para mejorar y tener varias respuestas. Ten presente por ahora crear el notebook.

Fragmento generado (`codigo/modelado_v2.py`, variantes probadas sobre el gradient boosting):

```python
"objetivo raíz de q": {"t": "raíz de q", "extra": False, "quitar": []},
"objetivo log(1+q)": {"t": "log(1+q)", "extra": False, "quitar": []},
"+ lluvia reciente": {"t": "q", "extra": True, "quitar": []},
"sin ETP ni ETP30": {"t": "q", "extra": False, "quitar": ["ETP", "ETP30"]},
"pesos 1/varianza por cuenca": {"t": "q", "extra": False, "quitar": [], "peso": 2},
"un modelo por región": {"t": "q", "extra": False, "quitar": [], "region": True},
```

## Flujo de trabajo

1. El equipo definió el problema, los objetivos, las preguntas (P1, P2 y P3) y las metas.
2. La IA propuso y escribió código y textos; el equipo los probó, ajustó o descartó.
3. Las cifras de los documentos salen de la ejecución de los notebooks y scripts del repositorio o de fuentes citadas, y se contrastaron con las salidas antes de incluirlas.
4. La IA puede equivocarse: durante la revisión final se corrigieron cifras desactualizadas y definiciones imprecisas.
