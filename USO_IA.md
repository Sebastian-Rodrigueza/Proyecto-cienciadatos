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

Los cuatro prompts más extensos y de mayor complejidad, con el código que generó la IA en cada caso (funciones completas del repositorio). Están transcritos con la ortografía corregida; el material pegado en el prompt (criterios, retroalimentación, rúbrica) va tal cual.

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

Código generado (`codigo/limpiar_series.py` y `codigo/aplicar_banderas.py`):

```python
def radiacion_extraterrestre(lat, doy):
    """Ra en MJ/m2/día (FAO-56, ecuación 21)."""
    phi = np.radians(lat)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    d = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(d), -1, 1))
    return 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(d) + np.cos(phi) * np.cos(d) * np.sin(ws))


def hargreaves(df, lat):
    tmean = (df.Temperatura_minima + df.Temperatura_maxima) / 2
    rango = (df.Temperatura_maxima - df.Temperatura_minima).clip(lower=0)
    ra = radiacion_extraterrestre(lat, df.Fecha.dt.dayofyear.values)
    return (0.0023 * (tmean + 17.8) * np.sqrt(rango) * 0.408 * ra).clip(lower=0)


def marcar_caudal(q):
    """Devuelve (estado, caudal_limpio) para una serie de caudal ya con calendario continuo."""
    estado = pd.Series("ok", index=q.index)
    estado[q.isna()] = "no_data"
    # rachas de valores iguales (NaN corta la racha)
    racha = ((q != q.shift()) | q.isna()).cumsum()
    largo = q.groupby(racha).transform("size")
    frozen = q.notna() & (largo >= FROZEN_MIN)
    # picos: día aislado muy por encima de sus dos vecinos
    vecino_max = np.fmax(q.shift(), q.shift(-1))
    spike = q.notna() & q.shift().notna() & q.shift(-1).notna() & (vecino_max > 0) & (q > SPIKE_RATIO * vecino_max) & ~frozen
    estado[frozen] = "frozen"
    estado[spike] = "spike"
    return estado, q.where(estado == "ok")


def calcular_bandas_propias():
    """f_q_gt_p y f_flatline para las 346 cuencas, desde las series crudas."""
    info = pd.read_csv(BASE / "Camels col/02_CAMELS_COL_Catchment_information.csv", sep=";", encoding="latin-1")
    fis = pd.read_csv(BASE / "Camels col/10_CAMELS_COL_Physiograpic_characteristics.csv", sep=";")
    fis.columns = fis.columns.str.strip()
    area = fis.set_index("gauge_id")["area"]
    firmas = pd.read_csv(BASE / "Camels col/09_CAMELS_COL_Hydrological_signatures.csv", sep=",").set_index("gauge_id")
    filas = []
    for gid in info.gauge_id:
        s = pd.read_csv(RAW / f"Hydromet_data_{gid}.txt", sep="\t")
        s["Fecha"] = pd.to_datetime(s["Fecha"], format="%d/%m/%Y")
        s = s.set_index("Fecha").reindex(pd.date_range(s.Fecha.min(), s.Fecha.max()))
        q_mm = s.Caudal * 86.4 / area[gid]
        # coeficiente de escorrentía con los días que tienen caudal y lluvia
        ok = s.Caudal.notna() & s.Precipitacion.notna()
        coef = q_mm[ok].mean() / s.Precipitacion[ok].mean()
        filas.append(dict(gauge_id=str(gid), area=area[gid], coef_serie=coef, runoff_ratio=firmas.runoff_ratio[gid],
                          pct_rachas7=pct_en_rachas(s.Caudal)))
    d = pd.DataFrame(filas)
    d["f_q_gt_p"] = d.runoff_ratio > 1
    d["f_flatline"] = d.pct_rachas7 >= FLAT_PCT
    return d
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

Código generado (`codigo/modelado.py`, umbral de creciente, recall y precisión, y error de volumen mensual):

```python
def umbral_creciente(X, cuantil=0.95):
    """Percentil 95 del caudal observado de cada cuenca en el periodo de entrenamiento."""
    return X[X.particion == "entrenamiento"].groupby("gauge_id").q.quantile(cuantil).rename("umbral")


def crecientes(pred, col, umbral):
    """Recall y precisión por cuenca en los días de creciente (caudal sobre el umbral de la cuenca)."""
    d = pred.join(umbral, on="gauge_id")
    obs, est = d.q > d.umbral, d[col] > d.umbral
    g = pd.DataFrame({"gauge_id": d.gauge_id, "vp": obs & est, "obs": obs, "est": est}).groupby("gauge_id").sum()
    return pd.DataFrame({"recall": g.vp / g.obs.replace(0, np.nan), "precision": g.vp / g.est.replace(0, np.nan),
                         "dias_creciente": g.obs})


def error_volumen_mensual(pred, col, min_dias=25):
    """Mediana por cuenca de |volumen mensual estimado / observado − 1|, en meses con al menos `min_dias` días."""
    d = pred.assign(mes=pred.Fecha.dt.to_period("M"))
    m = d.groupby(["gauge_id", "mes"]).agg(obs=("q", "sum"), est=(col, "sum"), n=("q", "size"))
    m = m[(m.n >= min_dias) & (m.obs > 0)]
    return (m.est / m.obs - 1).abs().groupby("gauge_id").median().rename("error_volumen")


def evm_documento(pred, col, min_dias=25):
    """Error de volumen mensual del documento (Tabla 1): EVM = Σ|V est − V obs| / Σ V obs por cuenca, sobre los meses con al
    menos `min_dias` días con dato. Con caudal específico el cociente es el mismo que con el volumen, porque el área es fija."""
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

Código generado (`codigo/preparar_datos.py`, variables de la serie y partición 60/20/20 de cada cuenca):

```python
def variables_serie(gid, area):
    """Variables de entrada y caudal específico de una cuenca, sobre el calendario diario continuo."""
    s = pd.read_csv(SERIES / f"Hydromet_data_{gid}.txt", sep="\t")
    s["Fecha"] = pd.to_datetime(s["Fecha"], format="%d/%m/%Y")
    out = pd.DataFrame({"Fecha": s.Fecha})
    out["q"] = s.Caudal * 86.4 / area                      # mm/día; NaN en los días no ok
    out["P"] = s.Precipitacion
    for w in VENTANAS_P:                                    # exige la ventana completa: sin NaN dentro
        out[f"P{w}"] = s.Precipitacion.rolling(w, min_periods=w).sum()
    out["Tmean"] = (s.Temperatura_minima + s.Temperatura_maxima) / 2
    out["Trango"] = s.Temperatura_maxima - s.Temperatura_minima
    out["ETP"] = s.ETP_
    out["ETP30"] = s.ETP_.rolling(30, min_periods=30).mean()
    doy = s.Fecha.dt.dayofyear
    out["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    out["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    out["sin2_doy"] = np.sin(4 * np.pi * doy / 365.25)      # segundo armónico: regímenes con dos temporadas de lluvia
    out["cos2_doy"] = np.cos(4 * np.pi * doy / 365.25)
    out["ok"] = (s.Caudal_estado == "ok").values
    return out


def filas_cuenca(gid, area):
    """Filas utilizables de una cuenca (caudal ok y variables completas) con su partición 60/20/20 cronológica."""
    v = variables_serie(gid, area)
    dias_ok = v.loc[v.ok, "Fecha"].sort_values().reset_index(drop=True)
    f1, f2 = dias_ok.iloc[int(P_TRAIN * len(dias_ok))], dias_ok.iloc[int((P_TRAIN + P_VAL) * len(dias_ok))]
    n_ok = len(dias_ok)
    v = v[v.ok & v[DINAMICAS].notna().all(axis=1)].drop(columns="ok")
    v["particion"] = np.where(v.Fecha < f1, "entrenamiento", np.where(v.Fecha < f2, "validacion", "prueba"))
    v.insert(0, "gauge_id", gid)
    v.attrs["dias_ok"] = n_ok
    return v
```

### 4. Versiones v1, v2 y v3 de los modelos

> Vamos a hacer v1, v2 y v3: v1 con los datos normales, y v2 con algún ajuste del modelo o de las variables para tratar de mejorar el modelo y que nos cumpla la métrica; esas v1 y v2, y además una posible v3, para que usemos algún modelo preentrenado y hacer ajuste fino para mejorar y tener varias respuestas. Ten presente por ahora crear el notebook.

Código generado (`codigo/modelado_v2.py`, variables nuevas de lluvia reciente, pesos por cuenca y ajuste de la v2):

```python
def variables_extra(gid):
    """Lluvia reciente de una cuenca sobre el calendario continuo (la misma serie limpia de la v1)."""
    s = pd.read_csv(pdat.SERIES / f"Hydromet_data_{gid}.txt", sep="\t")
    p = s.Precipitacion
    return pd.DataFrame({
        "gauge_id": gid,
        "Fecha": pd.to_datetime(s["Fecha"], format="%d/%m/%Y"),
        "P_dia_ant": p.shift(1),                                   # lluvia de ayer
        "P_2dias_ant": p.shift(2),                                 # lluvia de antier
        "Pmax3": p.rolling(3, min_periods=3).max(),                # el mayor aguacero de los últimos 3 días
        "P14": p.rolling(14, min_periods=14).sum(),                # humedad de dos semanas
        # índice de precipitación antecedente: API_t = P_t + 0,95 · API_{t-1}; el hueco cuenta como 0 solo en el pasado
        # lejano, porque una fila de la v1 exige 90 días completos y 0,95^90 deja menos del 1 % de peso atrás
        "API95": lfilter([1.0], [1.0, -0.95], p.fillna(0).to_numpy()),
    })


def agregar_extra(X):
    """`X` con las variables nuevas; las filas siguen siendo las mismas que usa la v1."""
    ex = pd.concat([variables_extra(g) for g in X.gauge_id.unique()], ignore_index=True)
    ex[EXTRA] = ex[EXTRA].astype("float32")
    n = len(X)
    X = X.merge(ex, on=["gauge_id", "Fecha"], how="left")
    assert len(X) == n, "el cruce no debe cambiar el número de filas"
    return X


def pesos(tr, potencia):
    """Peso de cada fila: 1/varianza^(potencia/2) del caudal de su cuenca (potencia 2 = 1/varianza, 1 = 1/desviación).

    La varianza se calcula con las filas de `tr` de cada cuenca y se acota por abajo con su percentil 10 para que las
    cuencas de caudal casi nulo (con NSE de −100) no reciban un peso desmedido. Los pesos tienen media 1."""
    var = tr.groupby("gauge_id").q.var()
    var = var.clip(lower=var.quantile(0.10))
    w = tr.gauge_id.map(var) ** (-potencia / 2)
    return (w / w.mean()).to_numpy()


def ajustar(m, tr, cols, variante):
    """Entrena `m` con las filas `tr`, con pesos por cuenca si la variante los pide."""
    if variante.get("peso"):
        return m.fit(tr[cols], tr.q, modelo__sample_weight=pesos(tr, variante["peso"]))
    return m.fit(tr[cols], tr.q)
```

## Flujo de trabajo

### 1. División de responsabilidades

- **El equipo decidió:** el problema y la organización de referencia, los objetivos, las preguntas P1, P2 y P3 con sus metas (NSE y KGE ≥ 0,70 con estación, NSE ≥ 0,50 sin estación, mejora ≥ 0,10 con intervalo de confianza que excluya cero), los KPIs de negocio, las banderas de descarte, el protocolo de validación y la elección del modelo final.
- **La IA propuso y escribió:** código de preparación, validación y modelado, la aplicación, y los textos del reporte, la bitácora, las conclusiones, las diapositivas y el guion. No eligió el modelo final ni las metas.
- **Cómo se trabajó:** Claude Code se usó como agente en el equipo: leyó el repositorio y los documentos de la entrega, escribió y ejecutó scripts y notebooks, lanzó entrenamientos largos en segundo plano y devolvió las salidas para que el equipo las revisara antes de seguir.

### 2. Etapas técnicas con apoyo de IA

1. **Datos y limpieza.** Reindexado de cada serie a calendario diario continuo, recálculo de la evapotranspiración con la ecuación de Hargreaves (FAO-56), marcado de días congelados (30 o más valores iguales) y de picos aislados (más de 10 veces el mayor de los dos días vecinos), y seis banderas de descarte. El resultado se comparó contra la limpieza previa del equipo hasta que coincidieron las 248 cuencas conservadas.
2. **Preparación.** Caudal específico en mm/día, lluvia acumulada de 3 a 90 días, estacionalidad con dos armónicos, 53 atributos estáticos con logaritmo en los asimétricos y una tubería de preprocesamiento guardada, sin caudal de días anteriores como entrada para que el modelo sirva en cuencas sin estación.
3. **Validación.** Partición cronológica 60/20/20 dentro de cada cuenca para P1 y validación cruzada espacial de cinco particiones por grupos de cuencas anidadas para P2, con verificación de las distribuciones (KS y PSI), prueba usada una sola vez y bootstrap pareado por conglomerados de cuencas anidadas para P3.
4. **Modelado.** v1 con Ridge, Random Forest, gradient boosting y un LSTM en Keras (32 configuraciones de hiperparámetros); v2 con ocho variantes sobre el gradient boosting; v3 con un LSTM en PyTorch sobre GPU, preentrenado con todas las cuencas y ajustado por región. Las tres versiones usan los mismos folds y el mismo protocolo, y los entrenamientos largos corrieron en segundo plano con registro en vivo.
5. **Evaluación.** NSE, KGE, RMSE y MAE por cuenca resumidos con la mediana, KPI 1 (error de volumen mensual), KPI 2 (recall y precisión sobre el percentil 95), y las gráficas vistas en el curso: matrices de confusión, residuos, gráfico Q-Q y pruebas entre modelos.
6. **Producto.** API REST en FastAPI, aplicación en Streamlit con una página HTML, contenedores Docker y seis pruebas automáticas de la API.
7. **Documentos.** Reporte ejecutivo, bitácora, conclusiones, diapositivas y guion, con las cifras tomadas de las salidas de los modelos.

### 3. Verificación

- **Cifras:** las de los documentos se tomaron de las salidas de los notebooks y scripts del repositorio (`kpis.csv`, `p3_bootstrap_pareado.csv`, `nse_por_region_ic.csv`, entre otras) o de fuentes citadas, y se recalcularon de forma independiente a partir de las estimaciones por cuenca cuando un número se iba a citar en las conclusiones.
- **Código:** la API y la aplicación se probaron en local; las seis pruebas pasan y cada consulta responde en unos 0,2 s. Las diapositivas se validaron con el verificador de PowerPoint y se revisaron renderizadas, una por una. Las imágenes de Docker no se han construido ni probado.
- **Reproducibilidad:** los scripts guardan sus resultados en `salidas/`, usan semillas fijas, y los pasos se ejecutan en el orden indicado en el README.

### 4. Errores de la IA detectados y corregidos

- Una diapositiva decía que la API tenía 11 rutas; tiene 15.
- La mejora de la v2 sobre la v1 sin estación estaba en 0,007; la mediana de las diferencias por cuenca es 0,006.
- Las conclusiones decían que el NSE crece con el área (ρ = 0,51) sin aclarar que vale solo con estación; sin estación es 0,30.
- La precisión mediana de crecientes de 0,50 parecía cumplir la meta, pero 12 cuencas tienen precisión 1 y 17 tienen precisión 0; sumando las cuencas, la precisión es 0,48 con estación y 0,31 sin estación.
- Las crecientes "al 73 % de lo observado" correspondían al caudal superado el 1 % del tiempo, no a los días sobre el percentil 95 (59 %); se dejaron las dos definiciones.
- Una versión de la declaración de uso de IA omitía el código de los modelos y la aplicación, y fue completada.

### 5. Límites

- La explicación de por qué el modelo no cumple las metas (información de entrada insuficiente: lluvia satelital y ausencia de caudal pasado) es la más consistente con la evidencia, pero no está demostrada: falta el experimento de control con el caudal del día anterior.
- La IA puede equivocarse y redactar con más seguridad de la que tienen los datos; por eso cada cifra y cada afirmación se contrasta con las salidas antes de incluirla.
- Las decisiones de alcance, de metas y de modelo final son del equipo.
