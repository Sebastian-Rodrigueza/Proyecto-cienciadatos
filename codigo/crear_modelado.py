"""Genera notebooks/modelado.ipynb (ítem 10: construcción y evaluación del modelo).

Uso (desde la raíz del repositorio): python codigo/modelado.py (entrena, tarda alrededor de una hora) y luego
python codigo/crear_modelado.py. El notebook solo lee lo que dejó modelado.py en salidas/modelos/.
"""
from pathlib import Path

import nbformat as nbf

BASE = Path(__file__).resolve().parent.parent
DESTINO = BASE / "notebooks/modelado.ipynb"

CELDAS = [
    ("md", r"""# Construcción y evaluación del modelo (entrega final, ítem 10)

La rúbrica pide entrenar **al menos tres algoritmos con distintos conjuntos de hiperparámetros**, reportar la evaluación cuantitativa con las métricas del enfoque analítico, complementarla con una evaluación cualitativa y proponer oportunidades de mejora.

Se sigue el protocolo definido en `validacion_particion.ipynb` (ítem 9), sin cambiarlo después de ver resultados:

| Paso | Datos | Criterio |
|---|---|---|
| 1. Hiperparámetros | entrenamiento (hasta 2.000 días por cuenca) → validación | NSE mediano por cuenca |
| 2. Algoritmo | validación cruzada espacial (5 folds) sobre el periodo de validación | NSE mediano espacial; a menos de 0,02 del mejor, el más simple |
| 3. Prueba, una vez | entrenamiento + validación → prueba | P1, P2 y P3 y KPIs 1 y 2 del documento de la fase 1 (v2) |

**Algoritmos.** Regresión lineal con regularización (Ridge), Random Forest y gradient boosting (`HistGradientBoostingRegressor`), todos dentro de un `Pipeline` con el preprocesamiento de la Práctica 6. El **LSTM regional** (`codigo/lstm.py`) se entrena con el mismo protocolo: ventanas de 365 días de lluvia, temperaturas, ETP y estacionalidad más los atributos de la cuenca, sin caudal observado; 4 configuraciones (64 o 128 unidades, dropout de 0,2 o 0,4), 10 épocas de 60.000 secuencias y la pérdida NSE* por cuenca. Es una técnica que no se vio en clase (hay que informarlo a los docentes) y tomó unas 12 horas en CPU, así que se probó con pocas configuraciones.

**Reproducir.** `python codigo/modelado.py` entrena todo y guarda en `salidas/modelos/` (alrededor de una hora); este notebook solo lee esos resultados.

| Sección | Qué se hace |
|---|---|
| 1 | Búsqueda de hiperparámetros |
| 2 | Selección del algoritmo |
| 3 | Evaluación en prueba: P1, P2, P3 y KPIs 1 y 2 |
| 4 | Evaluación cualitativa |
| 5 | Oportunidades de mejora |
| 6 | Lo que pide el ítem 10 |"""),

    ("md", "## 0. Configuración del entorno"),
    ("code", r"""import json
import sys
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.inspection import permutation_importance

pd.set_option("display.max_columns", None)
sns.set_theme(style="whitegrid")
RAIZ = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(RAIZ / "codigo"))
import modelado as mo
import preparar_datos as pdat
import validacion as val

OUT = mo.SALIDA
assert (OUT / "eleccion.json").exists(), "Falta salidas/modelos/: ejecute `python codigo/modelado.py`"
ORDEN = ["Magdalena-Cauca", "Orinoco", "Caribe", "Pacífico", "Amazonas"]
ALG = list(mo.ALGORITMOS)
COLOR_A = {"Ridge": "#888888", "Gradient boosting": "#2a78d6", "Random Forest": "#1baf7a"}

eleccion = json.load(open(OUT / "eleccion.json"))
ELEGIDO = eleccion["elegido"]
busq = pd.read_csv(OUT / "busqueda.csv")
sel = pd.read_csv(OUT / "seleccion_espacial.csv", dtype={"gauge_id": str})
pt = mo.leer_predicciones("prediccion_prueba_temporal.csv.gz")
pe = {s: mo.leer_predicciones(f"prediccion_prueba_espacial_s{s}.csv.gz") for s in eleccion["semillas_p6"]}
S0 = eleccion["semillas_p6"][0]

# LSTM (codigo/lstm.py): cuarto algoritmo, con las mismas filas de prueba y de selección
LSTM_ARCHIVOS = ["lstm_prediccion_prueba_temporal.csv.gz", f"lstm_prediccion_prueba_espacial_s{S0}.csv.gz",
                 "lstm_seleccion_espacial.csv", "lstm_busqueda.csv"]
LSTM_OK = all((OUT / f).exists() for f in LSTM_ARCHIVOS)
if LSTM_OK:
    leer_l = lambda f: pd.read_csv(OUT / f, dtype={"gauge_id": str}, parse_dates=["Fecha"])
    n0 = len(pt)
    pt = pt.merge(leer_l(LSTM_ARCHIVOS[0])[["gauge_id", "Fecha", "LSTM"]], on=["gauge_id", "Fecha"], how="left")
    pe[S0] = pe[S0].merge(leer_l(LSTM_ARCHIVOS[1])[["gauge_id", "Fecha", "LSTM"]], on=["gauge_id", "Fecha"], how="left")
    assert len(pt) == n0 and pt.LSTM.notna().all() and pe[S0].LSTM.notna().all(), "el LSTM debe cubrir las mismas filas"
    lb = pd.read_csv(OUT / "lstm_busqueda.csv")
    busq = pd.concat([busq, pd.DataFrame({
        "algoritmo": "LSTM", "parametros": [json.dumps({"unidades": int(r.unidades), "dropout": float(r.dropout)}) for r in lb.itertuples()],
        "NSE_mediano": lb.NSE_mediano, "KGE_mediano": lb.KGE_mediano, "cuencas_NSE_positivo": np.nan, "segundos": lb.minutos * 60})], ignore_index=True)
    sel = pd.concat([sel, pd.read_csv(OUT / "lstm_seleccion_espacial.csv", dtype={"gauge_id": str}).assign(algoritmo="LSTM")], ignore_index=True)
    ALG = ALG + ["LSTM"]; COLOR_A["LSTM"] = "#d62728"

est, X, col_num, col_cat = mo.preparar()
region = est.region
folds = pd.read_csv(RAIZ / "salidas/particion/folds_espaciales.csv", dtype={"gauge_id": str}).set_index("gauge_id")
print(f"Algoritmo escogido: {ELEGIDO}   predicciones de prueba: {len(pt):,} días de {pt.gauge_id.nunique()} cuencas   algoritmos: {ALG}")"""),

    ("md", r"""## 1. Búsqueda de hiperparámetros
Cada configuración se entrena con hasta 2.000 días por cuenca del periodo de entrenamiento (unas 495.000 filas) y se califica con la mediana del NSE por cuenca en validación. El Random Forest usa 100 árboles en la búsqueda; el número de árboles no se ajusta porque más árboles solo reducen la varianza."""),
    ("code", r"""grillas = pd.DataFrame([{"algoritmo": a, "hiperparámetros": "; ".join(f"{k} ∈ {v}" for k, v in g.items()),
                         "configuraciones": int(np.prod([len(v) for v in g.values()]))} for a, (_, g) in mo.ALGORITMOS.items()]).set_index("algoritmo")
grillas["minutos de entrenamiento"] = (busq.groupby("algoritmo").segundos.sum() / 60).round(1)
display(grillas)

b = busq.copy(); b["params"] = b.parametros.map(json.loads)
for a in ALG:
    t = pd.concat([b[b.algoritmo == a].params.apply(pd.Series), b[b.algoritmo == a][["NSE_mediano", "KGE_mediano", "cuencas_NSE_positivo", "segundos"]]], axis=1)
    print(f"\n{a}"); display(t.sort_values("NSE_mediano", ascending=False).round(3).head(8))

fig, ax = plt.subplots(figsize=(7, 3))
for i, a in enumerate(ALG):
    y = busq[busq.algoritmo == a].NSE_mediano
    ax.scatter(np.full(len(y), i) + np.random.default_rng(0).uniform(-.12, .12, len(y)), y, color=COLOR_A[a], s=22)
ax.set(xticks=range(len(ALG)), xticklabels=ALG, ylabel="NSE mediano en validación", title="Cada punto es una configuración")
fig.tight_layout(); fig.savefig(OUT / "fig_busqueda.png", dpi=200); plt.show()"""),
    ("md", "### 1a. Efecto de cada hiperparámetro\nNSE mediano promedio de las configuraciones con cada valor (los demás hiperparámetros varían)."),
    ("code", r"""for a in ["Gradient boosting", "Random Forest"]:
    t = pd.concat([b[b.algoritmo == a].params.apply(pd.Series), b[b.algoritmo == a].NSE_mediano], axis=1)
    efecto = pd.concat({h: t.groupby(h, dropna=False).NSE_mediano.mean() for h in t.columns if h != "NSE_mediano"})
    print(a); display(efecto.round(3).to_frame("NSE mediano promedio"))"""),
    ("md", r"""**Lectura.** El salto grande está entre familias, no entre hiperparámetros. Ridge da 0,254 con cualquier `alpha`: con casi 500.000 filas la regularización no cambia nada, y lo que lo limita es que la relación entre lluvia y caudal no es lineal. Los dos modelos de árboles suben a 0,42–0,44, unos 0,18 más. Dentro de cada familia las 16 configuraciones de gradient boosting quedan entre 0,419 y 0,436 y las 8 de Random Forest entre 0,420 y 0,435: **mover los hiperparámetros cambia el NSE mediano en menos de 0,02**. Las tendencias son coherentes aunque pequeñas: en gradient boosting ayudan hojas más grandes (`min_samples_leaf` = 200) y más regularización; en Random Forest ayuda usar un tercio de las variables por división, y la profundidad máxima no importa. Las mejores configuraciones son gradient boosting con `learning_rate` 0,05, 127 hojas, `min_samples_leaf` 200 y `l2_regularization` 1, y Random Forest sin límite de profundidad, `max_features` 0,33 y `min_samples_leaf` 5. Random Forest cuesta más del doble: 17 minutos de búsqueda contra 8."""),

    ("md", r"""## 2. Selección del algoritmo
La mejor configuración de cada algoritmo pasa por la validación cruzada espacial: se entrena con el periodo de entrenamiento de las cuencas de 4 folds y se evalúa el periodo de validación de las cuencas del fold que quedó fuera. Gana el mayor NSE mediano espacial; si otro algoritmo queda a menos de 0,02, se prefiere el más simple (Ridge < gradient boosting < Random Forest, por tamaño del modelo y costo de predecir)."""),
    ("code", r"""tv = busq.sort_values("NSE_mediano", ascending=False).drop_duplicates("algoritmo").set_index("algoritmo")
res = pd.DataFrame({"configuración": tv.parametros, "NSE mediano temporal (validación)": tv.NSE_mediano,
                    "NSE mediano espacial (validación)": sel.groupby("algoritmo").NSE.median(),
                    "KGE mediano espacial": sel.groupby("algoritmo").KGE.median(),
                    "cuencas con NSE espacial > 0": sel.groupby("algoritmo").NSE.apply(lambda s: int((s > 0).sum()))}).loc[ALG]
display(res.round(3))
reg_sel = sel.join(region, on="gauge_id").pivot_table(index="region", columns="algoritmo", values="NSE", aggfunc="median").loc[ORDEN, ALG]
display(reg_sel.round(3).rename_axis(columns="NSE mediano espacial por región"))
print(f"Escogido: {ELEGIDO}")

fig, ax = plt.subplots(figsize=(7, 3))
sns.boxplot(data=sel, x="algoritmo", y="NSE", order=ALG, hue="algoritmo", palette=COLOR_A, showfliers=False, legend=False, ax=ax)
ax.axhline(0, color="#555", lw=.6); ax.set(ylim=(-1, 1), ylabel="NSE por cuenca", xlabel="", title="Cuencas no vistas, periodo de validación")
fig.tight_layout(); fig.savefig(OUT / "fig_seleccion.png", dpi=200); plt.show()"""),
    ("md", r"""**Lectura.** En cuencas no vistas Random Forest queda en 0,291 y gradient boosting en 0,289: una diferencia de 0,002, muy por debajo del margen de 0,02 fijado de antemano. Por la regla de desempate gana el más simple, **gradient boosting**, que además entrena unas 3,5 veces más rápido (118 s contra 410 s con todos los datos de entrenamiento + validación). No es una victoria clara: Random Forest tiene 6 cuencas más con NSE espacial positivo (187 contra 181) y es mejor en el Pacífico (0,31 contra 0,23). Los tres algoritmos pierden entre 0,04 y 0,15 de NSE al pasar de cuencas vistas a cuencas no vistas, así que buena parte del error en cuencas nuevas es de transferencia y no de ajuste. Por región, el Orinoco es la más fácil (0,59) y el Caribe la más difícil: ahí gradient boosting (0,05) queda por debajo de Ridge (0,14), igual que en el Amazonas (0,22 contra 0,26), aunque este último tiene solo 11 cuencas.

El **LSTM** queda en 0,236 en la misma validación espacial, 0,05 por debajo de los dos algoritmos de árboles; como la regla pide al menos 0,02 de ventaja para preferir un modelo más complejo, no desplaza a Gradient boosting. Su mejor configuración fue de 128 unidades y dropout de 0,2 (NSE de validación 0,432)."""),

    ("md", r"""## 3. Evaluación en prueba (una sola vez)
Con la elección congelada, cada algoritmo se reentrena con entrenamiento + validación y se predice el periodo de prueba. Se reportan los tres para la comparación P3; la elección no cambia.

### 3a. Cuencas con estación (P1: NSE y KGE medianos ≥ 0,70)"""),
    ("code", r"""mt = mo.metricas(pt, ALG)
tab = pd.concat({a: val.resumir(mt.loc[a], region) for a in ALG}, axis=1).loc[ORDEN + ["Nacional"]]
display(tab.round(3))
mt.reset_index().to_csv(OUT / "metricas_prueba_temporal.csv", index=False)"""),
    ("md", "### 3b. Cuencas sin estación (P2: NSE mediano ≥ 0,50)\nValidación cruzada espacial sobre el periodo de prueba, con los folds del ítem 9 y con las dos semillas siguientes mejor equilibradas (solo el modelo escogido)."),
    ("code", r"""me = mo.metricas(pe[S0], ALG)
tab_e = pd.concat({a: val.resumir(me.loc[a], region) for a in ALG}, axis=1).loc[ORDEN + ["Nacional"]]
display(tab_e.round(3))
sem = pd.Series({s: pdat.metricas_por_cuenca(p.gauge_id, p.q, p[ELEGIDO]).NSE.median() for s, p in pe.items()}, name=f"NSE mediano espacial ({ELEGIDO})")
display(sem.rename_axis("semilla de los folds").round(3).to_frame())
sin_vecinas = folds.index[folds.aguas_arriba < .05]
print(f"{ELEGIDO}: NSE mediano espacial {me.loc[ELEGIDO].NSE.median():.3f} en las 248 cuencas; "
      f"{me.loc[ELEGIDO].NSE.loc[sin_vecinas].median():.3f} en las {len(sin_vecinas)} sin cuencas de entrenamiento aguas arriba; "
      f"rango entre semillas {sem.min():.3f}–{sem.max():.3f}")
me.reset_index().to_csv(OUT / "metricas_prueba_espacial.csv", index=False)"""),
    ("md", r"""### 3c. ¿Mejora a los modelos de referencia? (P3: el intervalo del 95 % excluye 0 y la mejora mediana es ≥ 0,10)
P3 del documento compara el LSTM con la regresión lineal y el Random Forest. Se calcula para el LSTM contra la regresión lineal y el Random Forest, y para el modelo escogido contra los demás: para cada cuenca se calcula la diferencia de NSE con otro algoritmo evaluado en los mismos días, y se remuestrean esas diferencias con **bootstrap pareado** (10.000 repeticiones; las cuencas anidadas se sortean juntas). Esta prueba no supone normalidad ni se rompe con los pocos NSE de −200 de las cuencas con caudal muy bajo y poco variable en la prueba, que sí dominaban una prueba t."""),
    ("code", r"""grupo = folds.grupo
print("Cuencas con NSE < −10 en prueba:", {a: list(mt.loc[a].NSE[mt.loc[a].NSE < -10].round(1).items()) for a in ALG})
filas_p3 = []
for etiqueta, m_ in (("P1: cuencas vistas", mt), ("P2: cuencas no vistas", me)):
    for otro in [a for a in ALG if a != ELEGIDO]:
        filas_p3.append(val.bootstrap_pareado(m_.loc[ELEGIDO].NSE, m_.loc[otro].NSE, grupo).rename((etiqueta, f"{ELEGIDO} − {otro}")))
if LSTM_OK:                                  # P3 tal como la plantea el documento: el LSTM frente a la lineal y al Random Forest
    for etiqueta, m_ in (("P1: cuencas vistas", mt), ("P2: cuencas no vistas", me)):
        for otro in ("Ridge", "Random Forest"):
            filas_p3.append(val.bootstrap_pareado(m_.loc["LSTM"].NSE, m_.loc[otro].NSE, grupo).rename((etiqueta, f"LSTM − {otro}")))
p3 = pd.DataFrame(filas_p3)
p3.index.names = ["evaluación", "comparación"]
display(p3.round(3))
p3.to_csv(OUT / "p3_bootstrap_pareado.csv")"""),
    ("md", "### 3d. Desempeño por región, con intervalo del 95 % (P1 y P2)\nMediana del NSE por región y nacional; el intervalo se obtiene remuestreando cuencas (las anidadas juntas). Con pocas cuencas, como en el Amazonas (11) y el Pacífico (20), el intervalo es amplio y la mediana regional es frágil."),
    ("code", r"""ic_t = val.resumir_ic(mt.loc[ELEGIDO], region, grupo).loc[ORDEN + ["Nacional"]]
ic_e = val.resumir_ic(me.loc[ELEGIDO], region, grupo).loc[ORDEN + ["Nacional"]]
display(pd.concat({"P1: cuencas vistas": ic_t, "P2: cuencas no vistas": ic_e}, axis=1).round(3))
pd.concat({"P1": ic_t, "P2": ic_e}, axis=1).to_csv(OUT / "nse_por_region_ic.csv")"""),
    ("md", r"""### 3e. KPI 2: crecientes (recall ≥ 0,70 y precisión ≥ 0,50) y KPI 1: volumen mensual
Un día es de creciente si el caudal supera el percentil 95 del periodo de entrenamiento de su cuenca. Recall: de los días de creciente observados, qué parte el modelo también pone sobre el umbral. Precisión: de los días que el modelo pone sobre el umbral, qué parte fue creciente. El error de volumen mensual (KPI 1) es, como en el documento, $EVM = \sum|V_{est} - V_{obs}| / \sum V_{obs}$ por cuenca, sumando los meses con al menos 25 días con dato; con el caudal específico el cociente es el mismo que con el volumen. El KPI cuenta el porcentaje de cuencas con $EVM \le 15\,\%$."""),
    ("code", r"""umbral = mo.umbral_creciente(X)
filas_c = []
for a in ALG:
    c = mo.crecientes(pt, a, umbral); v = mo.evm_documento(pt, a)
    filas_c.append({"algoritmo": a, "recall mediano": c.recall.median(), "precisión mediana": c.precision.median(),
                    "cuencas con recall ≥ 0,70": int((c.recall >= .7).sum()), "error de volumen mensual mediano": v.median(),
                    "% de cuencas con error de volumen ≤ 15 %": 100 * (v <= .15).mean()})
display(pd.DataFrame(filas_c).set_index("algoritmo").round(3))
evm_no_vistas = {a: mo.evm_documento(pe[S0], a) for a in ALG}
display(pd.DataFrame({"% de cuencas no vistas con EVM ≤ 15 % (KPI 1, meta ≥ 70 %)": {a: 100 * (v <= .15).mean() for a, v in evm_no_vistas.items()},
                      "EVM mediano, cuencas no vistas": {a: v.median() for a, v in evm_no_vistas.items()}}).round(3))
print(f"Días de creciente en prueba: {int(mo.crecientes(pt, ELEGIDO, umbral).dias_creciente.sum()):,}")"""),
    ("md", "### 3f. Resumen de KPIs"),
    ("code", r"""c_el = mo.crecientes(pt, ELEGIDO, umbral)
v_el = mo.evm_documento(pt, ELEGIDO)
r_ridge, r_rf = (p3.loc[("P1: cuencas vistas", f"{ELEGIDO} − {o}")] for o in ("Ridge", "Random Forest"))
q_ridge, q_rf = (p3.loc[("P2: cuencas no vistas", f"{ELEGIDO} − {o}")] for o in ("Ridge", "Random Forest"))
kpi = pd.DataFrame([
    ("P1: NSE mediano, cuencas con estación", "≥ 0,70", mt.loc[ELEGIDO].NSE.median(), mt.loc[ELEGIDO].NSE.median() >= .7),
    ("P1: KGE mediano, cuencas con estación", "≥ 0,70", mt.loc[ELEGIDO].KGE.median(), mt.loc[ELEGIDO].KGE.median() >= .7),
    ("P2: NSE mediano, cuencas sin estación", "≥ 0,50", me.loc[ELEGIDO].NSE.median(), me.loc[ELEGIDO].NSE.median() >= .5),
    ("P3: mejora mediana frente a Ridge (cuencas vistas)", "IC > 0 y ≥ 0,10", r_ridge["mejora mediana"], bool(r_ridge.cumple)),
    ("P3: mejora mediana frente a Random Forest (cuencas vistas)", "IC > 0 y ≥ 0,10", r_rf["mejora mediana"], bool(r_rf.cumple)),
    ("P3: mejora mediana frente a Ridge (cuencas no vistas)", "IC > 0 y ≥ 0,10", q_ridge["mejora mediana"], bool(q_ridge.cumple)),
    ("P3: mejora mediana frente a Random Forest (cuencas no vistas)", "IC > 0 y ≥ 0,10", q_rf["mejora mediana"], bool(q_rf.cumple)),
    ("KPI 1: % de cuencas no vistas con EVM ≤ 15 %", "≥ 70 %", 100 * (evm_no_vistas[ELEGIDO] <= .15).mean(), (evm_no_vistas[ELEGIDO] <= .15).mean() >= .7),
    ("KPI 1: % de cuencas vistas con EVM ≤ 15 % (referencia)", "—", 100 * (v_el <= .15).mean(), None),
    ("KPI 2: recall mediano de crecientes", "≥ 0,70", c_el.recall.median(), c_el.recall.median() >= .7),
    ("KPI 2: precisión mediana de crecientes", "≥ 0,50", c_el.precision.median(), c_el.precision.median() >= .5),
    ("KPI 2: valor esperado (Provost)", "> 0", float("nan"), None),
], columns=["KPI", "meta", "resultado", "¿cumple?"]).set_index("KPI")
kpi["¿cumple?"] = kpi["¿cumple?"].map({True: "sí", False: "no", None: "sin meta"})
kpi.loc["KPI 2: valor esperado (Provost)", "¿cumple?"] = "sin costos"
display(kpi.round(3))
kpi.to_csv(OUT / "kpis.csv")"""),
    ("md", r"""**Lectura.** El modelo mejora a la regresión lineal, pero no llega a las metas absolutas del documento.

- **P1 no se cumple.** En cuencas con estación el NSE mediano en prueba es 0,373 (IC 95 %: 0,323 a 0,399) y el KGE mediano 0,499, lejos de 0,70. Solo el Orinoco se acerca (NSE 0,687); el Pacífico llega a 0,50 y el Magdalena-Cauca y el Caribe se quedan cerca de 0,33 y 0,30. Es mejor que predecir el promedio en casi todas las cuencas, pero no reproduce bien la variación diaria.
- **P2 no se cumple.** En cuencas sin estación el NSE mediano es 0,207 (IC 95 %: 0,131 a 0,249), contra la meta de 0,50. Es estable ante los folds (0,200 a 0,212 con tres semillas) y casi igual en las 190 cuencas sin cuencas de entrenamiento aguas arriba (0,198), así que no se explica por cuencas anidadas. Por región, el Orinoco llega a 0,529, pero con un intervalo de 0,24 a 0,68; el Caribe (0,156, intervalo de −0,16 a 0,32) y el Amazonas (0,132, con solo 11 cuencas e intervalo de −0,37 a 0,69) no se distinguen de cero.
- **P3, el LSTM frente a la regresión lineal y al Random Forest.** Frente a la regresión lineal, el LSTM mejora 0,160 el NSE por cuenca en cuencas vistas (IC 95 %: 0,127 a 0,197) y cumple el criterio, pero en cuencas no vistas mejora 0,038 (IC de 0,013 a 0,065): el intervalo excluye 0, aunque no llega a la mejora de 0,10 exigida. **Frente al Random Forest no agrega valor:** en cuencas vistas queda peor (−0,012, IC de −0,023 a −0,003) y en no vistas no se distingue (−0,022, IC de −0,056 a 0,011). El Gradient boosting tampoco se distingue del LSTM (0,004 y 0,016, con intervalos que incluyen 0), y frente a la regresión lineal mejora 0,164 en vistas (IC de 0,142 a 0,210) y 0,058 en no vistas (IC de 0,024 a 0,083).
- **El LSTM no supera a los modelos de árboles.** NSE mediano de 0,349 en cuencas vistas (Gradient boosting 0,373) y de 0,174 en no vistas (0,207), y 0,236 contra 0,289 en la validación espacial con que se escoge el algoritmo. Tiene el KGE más alto en cuencas vistas (0,500) y el menor RMSE (1,69 mm/día). Se probaron solo 4 configuraciones y 10 épocas, así que el resultado no descarta que un entrenamiento más largo lo mejore unas centésimas; lo que sí muestra es que cambiar de arquitectura no cierra la brecha con las metas.
- **KPI 1.** Con la definición del documento (EVM = Σ|V est − V obs| / Σ V obs por cuenca), solo el 2,8 % de las cuencas no vistas queda con un error de volumen mensual de 15 % o menos, contra la meta de 70 % (13,0 % en cuencas vistas; el LSTM, 1,6 %). Para planear aportes a embalses, la estimación mensual de estos modelos no es utilizable todavía.
- **KPI 2.** La precisión mediana de las alertas de creciente es 0,50, en el límite de la meta, pero el recall mediano es 0,17 contra 0,70: el modelo casi nunca pasa el umbral de creciente porque se queda corto en los picos (sección 4). El valor esperado de Provost no se calculó, porque el documento todavía no tiene los costos.

Las dos cuencas con NSE menor a −90 (24017820 y 16057050) no cambian estos resultados porque se usan medianas y el bootstrap; la sección 5 explica por qué dan valores tan extremos."""),

    ("md", r"""## 4. Evaluación cualitativa
### 4a. Hidrogramas
Tres cuencas del periodo de prueba: la del percentil 10, la mediana y la del percentil 90 del NSE del modelo escogido. Se muestran los últimos 730 días con datos; los huecos de la serie quedan en blanco."""),
    ("code", r"""nse_el = mt.loc[ELEGIDO].NSE.dropna().sort_values()
casos = {f"p{int(q * 100)}": nse_el.index[int(q * (len(nse_el) - 1))] for q in (.1, .5, .9)}
fig, ax = plt.subplots(3, 1, figsize=(12, 8))
for a_, (et, g) in zip(ax, casos.items()):
    d = pt[pt.gauge_id == g].set_index("Fecha").sort_index()
    d = d.iloc[-730:].asfreq("D")
    a_.plot(d.index, d.q, color="#222", lw=1, label="observado")
    a_.plot(d.index, d[ELEGIDO], color=COLOR_A[ELEGIDO], lw=1, label=ELEGIDO)
    a_.plot(d.index, d["Ridge"], color=COLOR_A["Ridge"], lw=.8, ls="--", label="Ridge")
    a_.set(ylabel="q [mm/día]", title=f"Cuenca {g} ({region[g]}), {et} del NSE: NSE = {nse_el[g]:.2f}")
ax[0].legend(frameon=False, ncol=3)
fig.tight_layout(); fig.savefig(OUT / "fig_hidrogramas.png", dpi=200); plt.show()"""),
    ("md", r"""### 4b. Caudales altos y bajos
Para cada cuenca se compara la curva de duración de caudales estimada con la observada: el cociente estimado / observado en el caudal que se supera el 1 %, 5 %, 50 % y 95 % del tiempo. Un cociente menor que 1 indica que el modelo se queda corto."""),
    ("code", r"""PROB = {"Q1 (crecientes)": .99, "Q5": .95, "Q50 (mediana)": .5, "Q95 (estiaje)": .05}
dur = []
for g, d in pt.groupby("gauge_id"):
    for et, p in PROB.items():
        o = d.q.quantile(p)
        dur.append({"gauge_id": g, "caudal": et, **{a: d[a].quantile(p) / o if o > 0 else np.nan for a in ALG}})
dur = pd.DataFrame(dur)
display(dur.groupby("caudal", sort=False)[ALG].median().round(3).rename_axis("cociente estimado / observado (mediana entre cuencas)"))
print("% de días de prueba con caudal estimado negativo:", {a: round(float(100 * (pt[a] < 0).mean()), 2) for a in ALG})

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
m = pt.sample(200_000, random_state=0)
ax[0].hexbin(np.log10(m.q.clip(lower=1e-2)), np.log10(m[ELEGIDO].clip(lower=1e-2)), gridsize=70, bins="log", cmap="Blues")
ax[0].plot([-2, 2.5], [-2, 2.5], color="#d62728", lw=1)
ax[0].set(xlabel="log10 q observado [mm/día]", ylabel=f"log10 q estimado ({ELEGIDO})", title="Observado contra estimado (prueba)")
g = casos["p50"]; d = pt[pt.gauge_id == g]
for col, c, et in [("q", "#222", "observado"), (ELEGIDO, COLOR_A[ELEGIDO], ELEGIDO), ("Ridge", COLOR_A["Ridge"], "Ridge")]:
    x = np.sort(d[col].to_numpy())[::-1]; ax[1].plot(100 * np.arange(1, len(x) + 1) / len(x), x, color=c, label=et)
ax[1].set(yscale="log", xlabel="% del tiempo que se supera", ylabel="q [mm/día]", title=f"Curva de duración, cuenca mediana ({g})"); ax[1].legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig_observado_estimado.png", dpi=200); plt.show()"""),
    ("md", "### 4c. Régimen mensual por región\nCaudal específico medio de cada mes en el periodo de prueba: observado contra estimado."),
    ("code", r"""r = pt.assign(region=pt.gauge_id.map(region), mes=pt.Fecha.dt.month).groupby(["region", "mes"])[["q", ELEGIDO, "Ridge"]].mean()
fig, ax = plt.subplots(1, 5, figsize=(16, 3), sharey=False)
for a_, reg in zip(ax, ORDEN):
    x = r.loc[reg]
    a_.plot(x.index, x.q, "o-", color="#222", label="observado", ms=3); a_.plot(x.index, x[ELEGIDO], "o-", color=COLOR_A[ELEGIDO], label=ELEGIDO, ms=3)
    a_.plot(x.index, x["Ridge"], "--", color=COLOR_A["Ridge"], label="Ridge"); a_.set(title=reg, xticks=[1, 4, 7, 10], xlabel="mes")
ax[0].set_ylabel("q medio [mm/día]")
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.02))
fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(OUT / "fig_regimen_mensual.png", dpi=200, bbox_inches="tight"); plt.show()"""),
    ("md", "### 4d. Dónde funciona mejor el modelo"),
    ("code", r"""poli = val.poligonos(list(est.index)).join(mt.loc[ELEGIDO].NSE.rename("NSE_temporal")).join(me.loc[ELEGIDO].NSE.rename("NSE_espacial"))
poli = poli.sort_values("area_km2", ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 5.5))
for a_, col, t in [(ax[0], "NSE_temporal", "Cuencas con estación (prueba)"), (ax[1], "NSE_espacial", "Cuencas sin estación (prueba)")]:
    poli.plot(ax=a_, column=poli[col].clip(-0.5, 1), cmap="RdYlGn", vmin=-0.5, vmax=1, edgecolor="#333", lw=.2, legend=True, legend_kwds={"shrink": .6, "label": "NSE"})
    a_.set(title=t); a_.set_axis_off()
fig.tight_layout(); fig.savefig(OUT / "fig_mapa_nse.png", dpi=200); plt.show()
atr = est[["aridez", "log_area", "mean_ele", "forest_perc"]].join(mt.loc[ELEGIDO].NSE)
display(atr.corr(method="spearman").NSE.drop("NSE").round(3).to_frame("ρ de Spearman con el NSE (prueba)"))"""),
    ("md", "### 4e. Qué variables usa el modelo\nImportancia por permutación en 30.000 días de prueba: cuánto baja el $R^2$ al desordenar cada variable."),
    ("code", r"""fin = joblib.load(OUT / "modelo_final.joblib")
cols = fin["columnas"]
mu = X[X.particion == "prueba"].sample(30_000, random_state=0)
imp = permutation_importance(fin["modelo"], mu[cols], mu.q, n_repeats=3, random_state=0, n_jobs=1)
imp = pd.Series(imp.importances_mean, index=cols).sort_values(ascending=False)
tipo = np.where(imp.index.isin(pdat.DINAMICAS), "de la serie (diaria)", "de la cuenca (estática)")
print(f"Suma de importancias: de la serie {imp[tipo == 'de la serie (diaria)'].sum():.3f}; de la cuenca {imp[tipo != 'de la serie (diaria)'].sum():.3f}")
fig, ax = plt.subplots(figsize=(7, 5))
top = imp.head(15)[::-1]
ax.barh(top.index, top.values, color=["#2a78d6" if v in pdat.DINAMICAS else "#eb6834" for v in top.index])
ax.set(xlabel="Caída del R² al permutar", title=f"Las 15 variables más importantes ({ELEGIDO})")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#2a78d6"), plt.Rectangle((0, 0), 1, 1, color="#eb6834")], labels=["de la serie", "de la cuenca"], frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "fig_importancia.png", dpi=200); plt.show()"""),
    ("md", r"""**Lectura.** Las cuatro vistas cuentan lo mismo: **el modelo reproduce el régimen pero aplana los extremos.**

- **Hidrogramas.** En la cuenca del percentil 90 (Amazonas, NSE 0,69) sigue bien el ciclo anual y se queda corto en el pico de mitad de año. En la mediana (Magdalena-Cauca, NSE 0,37) acierta cuándo ocurren los eventos, pero los picos observados de 15–17 mm/día quedan en unos 8. En la del percentil 10 (Magdalena-Cauca, NSE 0,01) sobreestima de forma sostenida en la segunda temporada de lluvias de 2006, 2007 y 2010, mientras deja pasar picos aislados de más de 15 mm/día. La serie tiene huecos largos, así que la prueba de esa cuenca cubre pocos años.
- **Curvas de duración.** En la cuenca típica, el caudal que se supera el 1 % del tiempo queda en 73 % del observado y el del 5 % en 84 %, mientras que el estiaje (Q95) queda 29 % por encima. El modelo comprime la distribución hacia el medio. Ridge además produce caudales negativos en el 4,8 % de los días; gradient boosting casi nunca (0,06 %).
- **Régimen mensual.** El modelo capta el régimen bimodal andino (Magdalena-Cauca, Caribe, Pacífico) y el unimodal de los Llanos y la Amazonía, pero queda por debajo en los meses más húmedos: alrededor de un 10 % en el pico de junio y julio del Orinoco y el Amazonas.
- **Mapas.** Funciona mejor en las cuencas grandes de la Orinoquía y la Amazonía y peor en las pequeñas de la cordillera y del Caribe. El NSE crece con el área (ρ de Spearman = 0,51) y baja un poco con la aridez (−0,17). En cuencas no vistas el contraste se acentúa: varias cuencas andinas y del Caribe quedan con NSE negativo.
- **Importancia.** Las variables más usadas son la lluvia acumulada de 30 y 90 días (P30 y P90) y la de 7 días. La lluvia del mismo día (P) casi no se usa (0,007). Eso explica los picos recortados: el modelo aprende la humedad de fondo de la cuenca, no la respuesta a un aguacero. Los atributos de la cuenca suman 0,107 de importancia contra 0,467 de las variables diarias; con tan poco peso en lo que distingue a una cuenca de otra, la transferencia a cuencas no vistas es débil."""),

    ("md", r"""### 4f. Los algoritmos lado a lado: KPI y métricas ampliadas
Además de NSE y KGE, se miran sus componentes: el KGE combina la correlación $r$, la razón de variabilidades $\alpha = \sigma_{est}/\sigma_{obs}$ (menor que 1: el modelo aplana la serie) y la razón de medias $\beta = \mu_{est}/\mu_{obs}$ (sesgo). Se agregan el NSE sobre el logaritmo del caudal (pesa los estiajes en vez de las crecientes) y el sesgo porcentual PBIAS. Todas son medianas entre las 248 cuencas."""),
    ("code", r"""def comp_kge(o, e):
    r = np.corrcoef(o, e)[0, 1] if o.std() > 0 and e.std() > 0 else np.nan
    return r, e.std() / o.std(), e.mean() / o.mean()

def metricas_ext(pred, algs):
    filas = []
    for g, d in pred.groupby("gauge_id"):
        o = d.q.to_numpy(float); lo = np.log(o + .01)
        for a in algs:
            e = d[a].to_numpy(float); le = np.log(np.clip(e, 0, None) + .01)
            r, alfa, beta = comp_kge(o, e)
            filas.append(dict(gauge_id=g, algoritmo=a, r=r, alfa=alfa, beta=beta, PBIAS=100 * (e.sum() - o.sum()) / o.sum(),
                              logNSE=1 - ((lo - le) ** 2).sum() / ((lo - lo.mean()) ** 2).sum()))
    return pd.DataFrame(filas)

ext_t, ext_e = metricas_ext(pt, ALG), metricas_ext(pe[S0], ALG)
resumen = pd.concat({"P1: cuencas vistas": pd.concat([mt.groupby("algoritmo")[["NSE", "KGE", "RMSE", "MAE"]].median(), ext_t.groupby("algoritmo")[["logNSE", "r", "alfa", "beta", "PBIAS"]].median()], axis=1),
                     "P2: cuencas no vistas": pd.concat([me.groupby("algoritmo")[["NSE", "KGE", "RMSE", "MAE"]].median(), ext_e.groupby("algoritmo")[["logNSE", "r", "alfa", "beta", "PBIAS"]].median()], axis=1)}, axis=1).loc[ALG]
display(resumen.round(3))
resumen.to_csv(OUT / "metricas_ampliadas.csv")

filas_k = {}
for a in ALG:
    cr, ev = mo.crecientes(pt, a, umbral), mo.evm_documento(pe[S0], a)
    filas_k[a] = {"P1: NSE mediano (≥ 0,70)": mt.loc[a].NSE.median(), "P1: KGE mediano (≥ 0,70)": mt.loc[a].KGE.median(),
                  "P2: NSE mediano (≥ 0,50)": me.loc[a].NSE.median(), "KPI 1: % no vistas con EVM ≤ 15 % (≥ 70 %)": 100 * (ev <= .15).mean(),
                  "KPI 2: recall (≥ 0,70)": cr.recall.median(), "KPI 2: precisión (≥ 0,50)": cr.precision.median()}
kpi_alg = pd.DataFrame(filas_k)
display(kpi_alg.round(3))
kpi_alg.to_csv(OUT / "kpis_por_algoritmo.csv")"""),
    ("md", "### 4g. Distribución del NSE por cuenca\nLa mediana esconde cuántas cuencas quedan bien o mal. Las curvas acumuladas muestran la fracción de cuencas con NSE menor o igual a cada valor (más a la derecha es mejor); la línea punteada es la meta."),
    ("code", r"""fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for a_, m_, t, meta in ((ax[0], mt, "P1: cuencas vistas", .7), (ax[1], me, "P2: cuencas no vistas", .5)):
    for a in ALG:
        v = np.sort(m_.loc[a].NSE.dropna().clip(-1, 1))
        a_.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=COLOR_A[a], label=f"{a} (mediana {np.median(m_.loc[a].NSE.dropna()):.2f})")
    a_.axvline(meta, color="#555", ls=":"); a_.axvline(0, color="#aaa", lw=.6)
    a_.set(xlim=(-1, 1), xlabel="NSE por cuenca (recortado a −1)", title=t); a_.legend(fontsize=8, loc="upper left")
ax[0].set_ylabel("fracción de cuencas con NSE ≤ x")
fig.tight_layout(); fig.savefig(OUT / "fig_ecdf_nse.png", dpi=200); plt.show()
for a in ALG:
    print(f"{a:18s} cuencas con NSE > 0: {int((mt.loc[a].NSE > 0).sum())} vistas, {int((me.loc[a].NSE > 0).sum())} no vistas;  "
          f"NSE ≥ meta: {int((mt.loc[a].NSE >= .7).sum())} vistas (0,70), {int((me.loc[a].NSE >= .5).sum())} no vistas (0,50)")"""),
    ("code", r"""d = pd.concat({"P1: cuencas vistas": mt, "P2: cuencas no vistas": me}, names=["evaluación", "algoritmo", "gauge_id"]).reset_index()
d["region"] = d.gauge_id.map(region)
fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for a_, (t, g) in zip(ax, d.groupby("evaluación")):
    sns.boxplot(data=g, x="region", y="NSE", hue="algoritmo", order=ORDEN, hue_order=ALG, palette=COLOR_A, showfliers=False, ax=a_)
    a_.axhline(0, color="#555", lw=.6); a_.set(ylim=(-1, 1), title=t, xlabel=""); a_.tick_params(axis="x", rotation=20)
ax[0].legend(fontsize=8); ax[1].get_legend().remove()
fig.tight_layout(); fig.savefig(OUT / "fig_nse_region_algoritmo.png", dpi=200); plt.show()"""),
    ("md", "### 4h. Observado contra estimado\nCada punto es un día de prueba (muestra de 150.000), en escala logarítmica para ver crecientes y estiajes. La diagonal es el modelo perfecto."),
    ("code", r"""m_ = pt.sample(150_000, random_state=0)
fig, ax = plt.subplots(1, len(ALG), figsize=(3.6 * len(ALG), 3.8), sharex=True, sharey=True)
for a_, a in zip(np.atleast_1d(ax), ALG):
    h = a_.hexbin(np.log10(m_.q + .01), np.log10(m_[a].clip(lower=0) + .01), gridsize=60, bins="log", cmap="viridis", mincnt=1)
    a_.plot([-2, 2.2], [-2, 2.2], color="#d62728", lw=1); a_.set(title=a, xlabel="log10(observado + 0,01) [mm/día]")
np.atleast_1d(ax)[0].set_ylabel("log10(estimado + 0,01) [mm/día]")
fig.tight_layout(); fig.savefig(OUT / "fig_observado_estimado_log.png", dpi=200); plt.show()"""),
    ("md", "### 4i. Sesgo según el nivel del caudal\nPara cada cuenca se ordenan los días de prueba por caudal observado y se compara lo estimado con lo observado en cada tramo (suma estimada / suma observada; 1 es sin sesgo). La mediana entre cuencas muestra dónde se equivoca cada algoritmo: por debajo de 1 en los caudales altos es el recorte de los picos."),
    ("code", r"""CORTES = [0, .1, .25, .5, .75, .9, .95, .99, 1.0]
ETIQ = ["0–10 %", "10–25", "25–50", "50–75", "75–90", "90–95", "95–99", "99–100 %"]
def sesgo_nivel(pred, a):
    col = []
    for g, d in pred.groupby("gauge_id"):
        c = pd.cut(d.q.rank(pct=True, method="first"), CORTES, include_lowest=True, labels=False)
        t = d.assign(c=c).groupby("c").agg(o=("q", "sum"), e=(a, "sum"))
        col.append((t.e / t.o).rename(g))
    return pd.concat(col, axis=1).median(axis=1)
sn = pd.DataFrame({a: sesgo_nivel(pt, a) for a in ALG}); sn.index = ETIQ
display(sn.round(3).rename_axis("tramo del caudal observado (de menor a mayor)"))
fig, ax = plt.subplots(figsize=(7.5, 3.4))
for a in ALG:
    ax.plot(ETIQ, sn[a], marker="o", color=COLOR_A[a], label=a)
ax.axhline(1, color="#555", lw=.8); ax.set(ylabel="estimado / observado (mediana entre cuencas)", title="Cuencas vistas, periodo de prueba"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig_sesgo_por_nivel.png", dpi=200); plt.show()"""),
    ("md", "### 4j. Componentes del KGE: correlación, variabilidad y sesgo\n$r$ cerca de 1 es buena fase; $\\alpha < 1$ es una serie aplanada; $\\beta \\ne 1$ es sesgo de volumen."),
    ("code", r"""fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a_, c, t, ref in zip(ax, ["r", "alfa", "beta"], ["correlación r", "variabilidad α = σ est / σ obs", "sesgo β = μ est / μ obs"], [1, 1, 1]):
    sns.boxplot(data=pd.concat({"P1: vistas": ext_t, "P2: no vistas": ext_e}, names=["ev"]).reset_index(level=0), x="algoritmo", y=c, hue="ev", order=ALG,
                showfliers=False, palette=["#2a78d6", "#eda100"], ax=a_)
    a_.axhline(ref, color="#555", lw=.8); a_.set(title=t, xlabel="", ylabel=""); a_.tick_params(axis="x", rotation=25)
    if a_ is not ax[0]: a_.get_legend().remove()
fig.tight_layout(); fig.savefig(OUT / "fig_componentes_kge.png", dpi=200); plt.show()"""),
    ("md", "### 4k. Detección de crecientes\nUna creciente es un día con caudal sobre el percentil 95 de entrenamiento de su cuenca. Se cuenta el estimado dividido entre ese umbral como puntaje: las curvas ROC y de precisión–recall (todas las cuencas juntas) muestran cuánto separa cada algoritmo; el barrido de umbral de alerta (alerta si estimado > k · umbral) muestra si bajar el umbral permite alcanzar el recall de 0,70 y a qué precisión."),
    ("code", r"""from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
d0 = pt.join(umbral, on="gauge_id"); obs = (d0.q > d0.umbral).to_numpy()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
filas_auc = {}
for a in ALG:
    sc = (d0[a] / d0.umbral).to_numpy()
    fpr, tpr, _ = roc_curve(obs, sc); pr, rc, _ = precision_recall_curve(obs, sc)
    ax[0].plot(fpr, tpr, color=COLOR_A[a], label=a); ax[1].plot(rc, pr, color=COLOR_A[a], label=a)
    filas_auc[a] = {"AUC ROC": roc_auc_score(obs, sc), "AUC precisión–recall": average_precision_score(obs, sc)}
ax[0].plot([0, 1], [0, 1], color="#aaa", ls=":"); ax[0].set(xlabel="falsas alarmas (1 − especificidad)", ylabel="recall", title="ROC")
ax[1].axhline(obs.mean(), color="#aaa", ls=":"); ax[1].axvline(.7, color="#555", ls=":"); ax[1].axhline(.5, color="#555", ls=":")
ax[1].set(xlabel="recall", ylabel="precisión", title="Precisión–recall (puntos: metas 0,70 y 0,50)"); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig_roc_pr_crecientes.png", dpi=200); plt.show()
display(pd.DataFrame(filas_auc).T.round(3))

def barrido(pred, a, ks):
    d = pred.join(umbral, on="gauge_id"); o = d.q > d.umbral; out = []
    for k in ks:
        e = d[a] > k * d.umbral
        g = pd.DataFrame({"gauge_id": d.gauge_id, "vp": o & e, "o": o, "e": e}).groupby("gauge_id").sum()
        out.append(dict(k=k, recall=(g.vp / g.o.replace(0, np.nan)).median(), precision=(g.vp / g.e.replace(0, np.nan)).median()))
    return pd.DataFrame(out).set_index("k")
KS = [.3, .4, .5, .6, .7, .8, .9, 1.0, 1.1]
bar = {a: barrido(pt, a, KS) for a in ALG}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True)
for a in ALG:
    ax[0].plot(KS, bar[a].recall, marker="o", color=COLOR_A[a], label=a); ax[1].plot(KS, bar[a].precision, marker="o", color=COLOR_A[a], label=a)
ax[0].axhline(.7, color="#555", ls=":"); ax[1].axhline(.5, color="#555", ls=":")
ax[0].set(xlabel="k (alerta si estimado > k · umbral)", ylabel="recall mediano", title="Recall"); ax[1].set(xlabel="k (alerta si estimado > k · umbral)", ylabel="precisión mediana", title="Precisión"); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig_barrido_umbral_alerta.png", dpi=200); plt.show()
display(pd.concat({a: bar[a] for a in ALG}, axis=1).round(3))"""),
    ("md", "### 4l. Estacionalidad y estabilidad\nNSE por mes del año (mediana entre cuencas): en qué temporada falla cada algoritmo. Y la estabilidad entre los 5 folds espaciales: si un fold arrastra el resultado."),
    ("code", r"""def nse_mes(pred, a):
    d = pred.assign(mes=pred.Fecha.dt.month)
    f = lambda g: 1 - ((g.q - g[a]) ** 2).sum() / ((g.q - g.q.mean()) ** 2).sum() if g.q.std() > 0 else np.nan
    return d.groupby(["gauge_id", "mes"]).apply(f, include_groups=False).unstack().median()
nm = pd.DataFrame({a: nse_mes(pt, a) for a in ALG})
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
for a in ALG:
    ax[0].plot(nm.index, nm[a], marker="o", color=COLOR_A[a], label=a)
ax[0].axhline(0, color="#555", lw=.6); ax[0].set(xlabel="mes", ylabel="NSE mediano por cuenca y mes", title="P1: estacionalidad", xticks=range(1, 13)); ax[0].legend(fontsize=8)
fo = me.reset_index().assign(fold=lambda t: t.gauge_id.map(folds.fold))
sns.boxplot(data=fo, x="fold", y="NSE", hue="algoritmo", hue_order=ALG, palette=COLOR_A, showfliers=False, ax=ax[1])
ax[1].axhline(0, color="#555", lw=.6); ax[1].set(ylim=(-1, 1), title="P2: NSE por fold espacial", xlabel="fold"); ax[1].get_legend().remove()
fig.tight_layout(); fig.savefig(OUT / "fig_estacionalidad_folds.png", dpi=200); plt.show()
display(fo.groupby(["fold", "algoritmo"]).NSE.median().unstack()[ALG].round(3).rename_axis("NSE mediano por fold (cuencas no vistas)"))"""),
    ("md", "### 4m. De qué depende el NSE de una cuenca\nNSE de cada cuenca (algoritmo escogido, cuencas vistas) contra el tamaño, la aridez, la altitud y la cobertura de bosque, con la correlación de Spearman. Y la brecha entre cuencas vistas y no vistas."),
    ("code", r"""e = est.join(mt.loc[ELEGIDO].NSE.rename("NSE")).join(me.loc[ELEGIDO].NSE.rename("NSE_no_vista"))
fig, ax = plt.subplots(1, 5, figsize=(17, 3.4))
for a_, c in zip(ax[:4], ["log_area", "aridez", "mean_ele", "forest_perc"]):
    a_.scatter(e[c], e.NSE.clip(-1, 1), s=9, alpha=.6, color="#2a78d6")
    rho = stats.spearmanr(e[c], e.NSE, nan_policy="omit")
    a_.set(xlabel=c, title=f"ρ = {rho.statistic:.2f}", ylim=(-1.05, 1.05)); a_.axhline(0, color="#555", lw=.6)
ax[0].set_ylabel("NSE por cuenca (vistas)")
for r_ in ORDEN:
    k = e[e.region == r_]; ax[4].scatter(k.NSE.clip(-1, 1), k.NSE_no_vista.clip(-1, 1), s=12, alpha=.7, label=r_, color=COLOR.get(r_) if "COLOR" in globals() else None)
ax[4].plot([-1, 1], [-1, 1], color="#555", lw=.8); ax[4].set(xlabel="NSE cuenca vista", ylabel="NSE cuenca no vista", title="Brecha de generalización"); ax[4].legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "fig_nse_vs_atributos.png", dpi=200); plt.show()
print(f"Mediana de la brecha NSE vista − no vista ({ELEGIDO}): {(e.NSE - e.NSE_no_vista).median():.3f}; en {int((e.NSE_no_vista > e.NSE).sum())} cuencas la no vista es mejor")"""),
    ("md", r"""### 4n. Matrices de confusión de las alertas de creciente (Práctica 2)
Aunque el caudal es un problema de regresión, la alerta de creciente es una **clasificación**: cada día es "creciente" (caudal observado sobre el percentil 95 de entrenamiento de su cuenca) o no, y el modelo emite "alerta" o "sin alerta" con el mismo umbral. La matriz cruza lo observado (filas) con lo estimado (columnas); cada fila suma 100 %. La celda de abajo a la derecha es el **recall** (crecientes detectadas) y la de arriba a la derecha son las **falsas alarmas**. Los conteos juntan las 248 cuencas, por eso las cifras difieren de las medianas por cuenca del KPI 2."""),
    ("code", r"""from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
d0 = pt.join(umbral, on="gauge_id"); obs_c = (d0.q > d0.umbral).to_numpy()
fig, ax = plt.subplots(1, len(ALG), figsize=(3.6 * len(ALG), 3.5))
filas_cm = {}
for a_, a in zip(np.atleast_1d(ax), ALG):
    est_c = (d0[a] > d0.umbral).to_numpy()
    cm = confusion_matrix(obs_c, est_c); pc = cm / cm.sum(1, keepdims=True)
    sns.heatmap(pc, annot=np.array([[f"{100 * pc[i, j]:.0f} %\n{cm[i, j]:,}".replace(",", ".") for j in range(2)] for i in range(2)]), fmt="", cmap="Blues", vmin=0, vmax=1,
                cbar=False, ax=a_, xticklabels=["sin alerta", "alerta"], yticklabels=["sin creciente", "creciente"], linewidths=1)
    a_.set(title=a, xlabel="estimado", ylabel="observado" if a == ALG[0] else "")
    vp, fp, fn, vn = cm[1, 1], cm[0, 1], cm[1, 0], cm[0, 0]
    filas_cm[a] = {"recall": vp / (vp + fn), "precisión": vp / (vp + fp), "F1": f1_score(obs_c, est_c), "falsas alarmas (% de días sin creciente)": 100 * fp / (fp + vn), "exactitud": (vp + vn) / cm.sum()}
fig.tight_layout(); fig.savefig(OUT / "fig_matrices_confusion_alertas.png", dpi=200); plt.show()
display(pd.DataFrame(filas_cm).T.round(3).rename_axis("todas las cuencas juntas (umbral = percentil 95)"))"""),
    ("md", r"""### 4o. Matriz de confusión por categorías de caudal
Se divide el caudal de cada cuenca en **cuatro categorías** con sus propios percentiles de entrenamiento: estiaje (menor al p25), normal (p25 a p75), alto (p75 a p95) y creciente (mayor al p95). Se compara la categoría observada con la estimada. Lo que cae en la diagonal es acierto; las celdas debajo de la diagonal son subestimaciones (el modelo dice una categoría más baja que la real), y las de arriba, sobrestimaciones. Se agregan la exactitud y el coeficiente kappa de Cohen, que descuenta el acierto por azar."""),
    ("code", r"""qt = X[X.particion == "entrenamiento"].groupby("gauge_id").q.quantile([.25, .75, .95]).unstack()
qt.columns = ["q25", "q75", "q95"]; d1 = pt.join(qt, on="gauge_id")
cat = lambda s: ((s > d1.q25).astype(int) + (s > d1.q75).astype(int) + (s > d1.q95).astype(int)).to_numpy()
NOMBRES = ["estiaje", "normal", "alto", "creciente"]; c_obs = cat(d1.q)
fig, ax = plt.subplots(1, len(ALG), figsize=(3.9 * len(ALG), 3.8)); filas_k4 = {}
for a_, a in zip(np.atleast_1d(ax), ALG):
    c_est = cat(d1[a]); cm = confusion_matrix(c_obs, c_est, labels=range(4)); pc = cm / cm.sum(1, keepdims=True)
    sns.heatmap(pc, annot=np.array([[f"{100 * pc[i, j]:.0f} %" for j in range(4)] for i in range(4)]), fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=a_,
                xticklabels=NOMBRES, yticklabels=NOMBRES, linewidths=1)
    a_.set(title=a, xlabel="categoría estimada", ylabel="categoría observada" if a == ALG[0] else ""); a_.tick_params(axis="x", rotation=30)
    filas_k4[a] = {"exactitud": float((c_obs == c_est).mean()), "kappa de Cohen": cohen_kappa_score(c_obs, c_est),
                   "subestima (categoría más baja)": float((c_est < c_obs).mean()), "sobrestima (categoría más alta)": float((c_est > c_obs).mean())}
fig.tight_layout(); fig.savefig(OUT / "fig_matrices_confusion_categorias.png", dpi=200); plt.show()
display(pd.DataFrame(filas_k4).T.round(3).rename_axis("cuatro categorías de caudal, todas las cuencas"))"""),
    ("md", r"""### 4p. Residuos: valores reales contra predichos, residuos contra predichos y gráfico Q-Q (Práctica 1)
Para el modelo escogido: el residuo es lo estimado menos lo observado. Si el modelo estuviera bien especificado, los residuos no dependerían de lo predicho y se parecerían a una normal; el gráfico Q-Q compara sus cuantiles con los de una normal (la diagonal es una normal perfecta)."""),
    ("code", r"""m_ = pt.sample(150_000, random_state=1); res = (m_[ELEGIDO] - m_.q).to_numpy()
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].hexbin(m_.q.clip(upper=40), m_[ELEGIDO].clip(lower=0, upper=40), gridsize=55, bins="log", cmap="viridis", mincnt=1); ax[0].plot([0, 40], [0, 40], color="#d62728", lw=1)
ax[0].set(xlabel="observado [mm/día]", ylabel="estimado [mm/día]", title="Valores reales contra predichos")
ax[1].hexbin(m_[ELEGIDO].clip(lower=0, upper=40), np.clip(res, -30, 30), gridsize=55, bins="log", cmap="viridis", mincnt=1); ax[1].axhline(0, color="#d62728", lw=1)
ax[1].set(xlabel="estimado [mm/día]", ylabel="residuo (estimado − observado)", title="Residuos contra predichos")
(osm, osr), (pend, orig, r) = stats.probplot(res, dist="norm")
ax[2].scatter(osm[::50], osr[::50], s=4, alpha=.5, color="#2a78d6"); ax[2].plot(osm, pend * osm + orig, color="#d62728", lw=1)
ax[2].set(xlabel="cuantiles teóricos de una normal", ylabel="cuantiles de los residuos", title="Gráfico Q-Q de los residuos", ylim=(-15, 15))
fig.tight_layout(); fig.savefig(OUT / "fig_residuos.png", dpi=200); plt.show()
print(f"{ELEGIDO}: residuo medio {res.mean():.3f} mm/día, mediano {np.median(res):.3f}; asimetría {stats.skew(res):.2f}; curtosis en exceso {stats.kurtosis(res):.1f}; "
      f"el {100 * (np.abs(res) > 3 * res.std()).mean():.1f} % de los residuos pasa de 3 desviaciones (en una normal sería 0,3 %)")"""),
    ("md", r"""### 4q. ¿Los algoritmos aciertan distinto en las alertas? Prueba de McNemar (Práctica 4)
Se compara, día a día, si cada algoritmo **acierta** la alerta (alerta cuando hay creciente y sin alerta cuando no la hay). McNemar solo mira los días en que uno acierta y el otro falla: si los dos fallan o aciertan por igual, el p-valor es alto. Los días consecutivos no son independientes, así que los p-valores son optimistas; sirven de referencia y no de prueba definitiva."""),
    ("code", r"""ok_alerta = {a: ((d0[a] > d0.umbral).to_numpy() == obs_c) for a in ALG}
filas_mc = []
for otro in [a for a in ALG if a != ELEGIDO]:
    n10 = int((ok_alerta[ELEGIDO] & ~ok_alerta[otro]).sum()); n01 = int((~ok_alerta[ELEGIDO] & ok_alerta[otro]).sum())
    filas_mc.append({"comparación": f"{ELEGIDO} contra {otro}", "solo acierta el primero": n10, "solo acierta el segundo": n01,
                     "p (McNemar exacto)": stats.binomtest(min(n10, n01), n10 + n01, .5).pvalue if n10 + n01 else np.nan})
display(pd.DataFrame(filas_mc).set_index("comparación").round(4))"""),
    ("md", r"""**Lectura de 4n a 4q.** Las matrices, los residuos y la prueba de McNemar cuentan lo mismo que el resto de la sección 4: **el modelo reproduce el régimen pero aplana los extremos**.

- **Alertas de creciente (4n).** De cada 100 crecientes, el Gradient boosting detecta 18 y deja pasar 82. Las falsas alarmas son pocas (1,4 % de los días sin creciente), así que cuando avisa acierta casi la mitad de las veces (precisión 0,48). La exactitud de 93 % engaña: solo el 6,8 % de los días es creciente, y un modelo que nunca alertara acertaría el 93,2 %. El F1 es bajo en los cuatro (0,23 a 0,27, con el LSTM arriba); Ridge tiene el mismo recall que el LSTM, pero con más del doble de falsas alarmas (3,2 %), que es lo que lo separa de los demás.
- **Categorías de caudal (4o).** El Gradient boosting acierta la categoría en el 59 % de los días (kappa de 0,35: acuerdo moderado a bajo, con Random Forest en 0,35 y el LSTM en 0,34). Los errores son simétricos y cercanos a las categorías vecinas: subestima el 19 % de los días y sobrestima el 22 %. Lo que más falla son los extremos: de los días de **estiaje**, casi la mitad (48 %) los clasifica como normales, y de las **crecientes**, solo el 18 % las acierta, el 61 % las pasa a "alto" y el 20 % a "normal".
- **Residuos (4p).** El residuo medio es −0,21 mm/día (se queda corto en promedio, por los picos) y el mediano +0,09 (en el día típico sobrestima un poco): el modelo sobrestima lo bajo y subestima lo alto. Los errores crecen con el caudal estimado (el abanico del segundo gráfico) y las colas son muy pesadas: asimetría de −9,5, curtosis en exceso de 291, y el 1,4 % de los residuos pasa de 3 desviaciones (en una normal sería el 0,3 %). El gráfico Q-Q se aparta de la diagonal en las dos colas, sobre todo en la inferior, la de las subestimaciones grandes. Por eso los residuos no son normales y por eso las comparaciones entre modelos usan bootstrap y no pruebas t.
- **McNemar (4q).** Frente a Ridge, el Gradient boosting acierta más alertas de forma clara (12.269 días en que solo él acierta, contra 4.970). Frente al Random Forest y al LSTM la diferencia es mínima y va en contra: el Random Forest acierta 332 días más de 460.000 y el LSTM 345 más. Con tantos días el p-valor sale pequeño aunque la diferencia casi no importa en la práctica, y los días consecutivos no son independientes. En detectar crecientes, los tres modelos no lineales son equivalentes: el orden por NSE no se sostiene para las alertas."""),
    ("md", r"""## 5. Oportunidades de mejora
Ordenadas por el problema que atacan; las primeras son las de menor costo.

1. **Picos recortados y estiajes sobreestimados.** Entrenar sobre $\log(q + \varepsilon)$ o $\sqrt{q}$ en lugar de $q$, o ponderar más los días altos en la pérdida. El caudal tiene cola pesada y el error cuadrático empuja las predicciones hacia el medio, que es lo que muestran las curvas de duración. Con la transformación logarítmica tampoco habría caudales negativos.
2. **Respuesta a eventos de lluvia.** Agregar entradas que describan aguaceros y no solo acumulados: lluvia de los dos o tres días anteriores por separado, máximo de 3 días, intensidad, y un índice de humedad antecedente con decaimiento ajustado al tiempo de respuesta de la cuenca (que depende del área y la pendiente). Hoy la lluvia del día casi no se usa, y de eso depende el recall de crecientes (KPI 2).
3. **Cuencas no vistas (P2).** El modelo usa poco los atributos estáticos. Hay dos caminos: predecir el caudal normalizado por la media de largo plazo de la cuenca y estimar esa media aparte a partir de los atributos (regionalización en dos etapas), o entrenar modelos por región, donde el Orinoco ya funciona bien. El Caribe y el Amazonas tienen pocas cuencas (44 y 11) y necesitan más estaciones.
4. **Cuencas con caudal muy bajo.** Las cuencas 24017820 y 16057050 devuelven como caudal solo el 6 % y el 4 % de la lluvia (la mediana de las 248 es 56 %; la siguiente cuenca llega a 17 %). En el periodo de prueba su caudal medio es de 0,14 y 0,10 mm/día con desviaciones de 0,06 y 0,12, y entre el 16 % y el 28 % de sus días repiten el valor del día anterior (4 % en la mediana). No son caudales constantes: tienen poca variación en la prueba, y un error de 0,5 mm/día, normal para el modelo, da NSE de −100 o peor. Puede ser regulación, extracciones o una estación de baja resolución. Ninguna de las seis banderas de la limpieza las marca: `f_q_gt_p` quita el caudal excesivo, no el escaso, y `f_flatline` exige rachas de 7 o más días idénticos. Conviene evaluar una bandera de caudal muy bajo (por ejemplo, caudal/lluvia < 10 %) y revisar las dos cuencas antes de decidir si se sacan; mientras tanto los KPI se reportan con la mediana y el bootstrap, que no dependen de dos casos, junto con el KGE.
5. **Modelo secuencial.** El LSTM no mejoró a los de árboles con 4 configuraciones y 10 épocas (NSE de 0,349 en cuencas vistas y 0,174 en no vistas). En la literatura de CAMELS-US, las redes recurrentes alcanzan NSE medianos cercanos a 0,7 con miles de cuencas y entrenamientos mucho más largos. Un entrenamiento más largo con parada temprana, un ensamble de semillas y entradas de lluvia de otra fuente podrían sumar unas centésimas; es poco probable que por sí solos lleguen a la meta.
6. **Metas de los KPIs.** Las metas de P1 y P2 (0,70 y 0,50) venían de esos modelos secuenciales. Para un modelo tabular sin caudal rezagado, como este, metas más realistas serían NSE alrededor de 0,5 en cuencas con estación y 0,3 sin estación. Conviene revisarlas con el cliente antes de decidir si el modelo sirve para el producto de datos.
7. **Búsqueda de hiperparámetros.** Como los hiperparámetros movieron el NSE menos de 0,02, el esfuerzo rinde más en variables y en la transformación del objetivo que en grillas más grandes."""),
    ("md", r"""## 6. Lo que pide el ítem 10

| Lo que pide la rúbrica | Dónde |
|---|---|
| Al menos tres algoritmos | Ridge, Random Forest, gradient boosting y LSTM (sección 1) |
| Diferentes conjuntos de hiperparámetros | 32 configuraciones: 28 de los modelos clásicos y 4 del LSTM (sección 1) |
| Evaluación cuantitativa con las métricas del enfoque analítico | NSE, KGE, RMSE y MAE por cuenca; P1, P2, P3 y KPIs 1 y 2 (sección 3) |
| Evaluación cualitativa complementaria | hidrogramas, curvas de duración, régimen mensual, mapas e importancia de variables (sección 4) |
| Oportunidades de mejora | sección 5 |

El modelo escogido, entrenado con entrenamiento + validación de las 248 cuencas, está en `salidas/modelos/modelo_final.joblib` (con la lista de columnas) para el producto de datos (ítem 11)."""),
]


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if t == "md" else nbf.v4.new_code_cell(s) for t, s in CELDAS]
    nb.metadata = {"kernelspec": {"display_name": "Proyecto (CAMELS-COL)", "language": "python", "name": "proyecto"},
                   "language_info": {"name": "python"}}
    nbf.write(nb, DESTINO)
    print(f"Escrito {DESTINO.relative_to(BASE)} ({len(nb.cells)} celdas)")


if __name__ == "__main__":
    main()
