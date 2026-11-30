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

Los cuatro de mayor dificultad técnica, cada uno con un fragmento del código que generó la IA.

### 1. Limpieza de las series

**Prompt:** "Limpia las series de las 346 cuencas con reglas y fuentes, y justifícalas con lo visto en clase y las actividades."

**Fragmento generado** (marca de días congelados y de picos aislados):

```python
racha = ((q != q.shift()) | q.isna()).cumsum()
largo = q.groupby(racha).transform("size")
frozen = q.notna() & (largo >= FROZEN_MIN)
vecino_max = np.fmax(q.shift(), q.shift(-1))
spike = q.notna() & q.shift().notna() & q.shift(-1).notna() & (vecino_max > 0) & (q > SPIKE_RATIO * vecino_max) & ~frozen
```

### 2. Validación

**Prompt:** "La validación tiene que quedar tal cual el documento v2, con las correcciones que me dieron."

**Fragmento generado** (validación espacial: las cuencas conectadas no se separan entre entrenamiento y prueba):

```python
def folds_espaciales(grupo, region, k=N_FOLDS, semilla=SEMILLA):
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=semilla)
    fold = pd.Series(-1, index=grupo.index, name="fold")
    for i, (_, ev) in enumerate(sgkf.split(np.zeros(len(grupo)), region.loc[grupo.index], grupo)):
        fold.iloc[ev] = i
    return fold
```

### 3. Modelo v3

**Prompt:** "Haz la v3 con preentrenamiento y ajuste fino por región, y usa la GPU."

**Fragmento generado** (pérdida NSE* del LSTM: cada cuenca pesa 1/(desviación + 0,1)²):

```python
def pesos_cuenca(datos, idx):
    y, b = datos.y[torch.as_tensor(idx, device=DEV)], datos.b_t[torch.as_tensor(idx, device=DEV)]
    sd = pd.Series(y.cpu().numpy()).groupby(b.cpu().numpy()).std().fillna(0)
    w = pd.Series(b.cpu().numpy()).map((sd + 0.1) ** -2).to_numpy("float32")
    return torch.tensor(w / w.mean(), device=DEV)
```

### 4. Aplicación

**Prompt:** "Crea la aplicación: debe mostrar el mapa de las cuencas, el caudal estimado y el observado también como si la cuenca no tuviera estación, el volumen mensual y las alertas de creciente, con NSE y KGE por separado del error, y permitir comparar los modelos v1, v2 y v3."

**Fragmento generado** (API: alerta de creciente sobre el percentil 95 de la cuenca):

```python
s = s.assign(creciente=s.q_obs > u, alerta=s.q_est > k * u)
vp, fp, fn = int((s.creciente & s.alerta).sum()), int((~s.creciente & s.alerta).sum()), int((s.creciente & ~s.alerta).sum())
res = {"umbral_p95": u, "k": k, "verdaderos_positivos": vp, "falsas_alarmas": fp, "no_detectadas": fn,
       "recall": vp / (vp + fn) if vp + fn else None, "precision": vp / (vp + fp) if vp + fp else None}
```

## Flujo de trabajo

1. El equipo definió el problema, los objetivos, las preguntas (P1, P2 y P3) y las metas.
2. La IA propuso y escribió código y textos; el equipo los probó, ajustó o descartó.
3. Las cifras de los documentos salen de la ejecución de los notebooks y scripts del repositorio o de fuentes citadas, y se contrastaron con las salidas antes de incluirlas.
4. La IA puede equivocarse: durante la revisión final se corrigieron cifras desactualizadas y definiciones imprecisas.
