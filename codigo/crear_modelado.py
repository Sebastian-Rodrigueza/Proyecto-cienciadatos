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
| 3. Prueba, una vez | entrenamiento + validación → prueba | P1, P2 y P3 de la Tabla 4 del primer reporte, con IC 95 % por bootstrap |

**Algoritmos.** Regresión lineal con regularización (Ridge), Random Forest y gradient boosting (`HistGradientBoostingRegressor`), todos dentro de un `Pipeline` con el preprocesamiento de la Práctica 6. El primer reporte propone regresión lineal, Random Forest y un LSTM regional. El LSTM **no se entrena**: no se vio en clase y no hay aprobación de los docentes. Su lugar como tercer algoritmo lo toma el gradient boosting, y P3 se responde para el modelo escogido frente a la regresión lineal y al Random Forest; la comparación con el LSTM queda pendiente.

**Reproducir.** `python codigo/modelado.py` entrena todo y guarda en `salidas/modelos/` (alrededor de una hora); este notebook solo lee esos resultados.

| Sección | Qué se hace |
|---|---|
| 1 | Búsqueda de hiperparámetros |
| 2 | Selección del algoritmo |
| 3 | Evaluación en prueba: P1, P2, P3 y KPIs 1 a 3 |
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
pe = {s: mo.leer_predicciones(f"prediccion_prueba_espacial_s{s}.csv.gz") for s in eleccion["semillas_p2"]}
S0 = eleccion["semillas_p2"][0]
ps = mo.leer_predicciones("prediccion_prueba_espacial_sistemas.csv.gz")

est, X, col_num, col_cat = mo.preparar()
region = est.region
folds = pd.read_csv(RAIZ / "salidas/particion/folds_espaciales.csv", dtype={"gauge_id": str}).set_index("gauge_id")
grupo = folds.grupo
print(f"Algoritmo escogido: {ELEGIDO}   predicciones de prueba: {len(pt):,} días de {pt.gauge_id.nunique()} cuencas")"""),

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
nse_sel = sel.pivot_table(index="gauge_id", columns="algoritmo", values="NSE")
display(pd.DataFrame([val.bootstrap_pareado(nse_sel[ELEGIDO], nse_sel[o], grupo).drop("cumple").rename(f"{ELEGIDO} − {o}")
                      for o in ALG if o != ELEGIDO]).round(3).rename_axis("diferencia de NSE espacial por cuenca (validación)"))

fig, ax = plt.subplots(figsize=(7, 3))
sns.boxplot(data=sel, x="algoritmo", y="NSE", order=ALG, hue="algoritmo", palette=COLOR_A, showfliers=False, legend=False, ax=ax)
ax.axhline(0, color="#555", lw=.6); ax.set(ylim=(-1, 1), ylabel="NSE por cuenca", xlabel="", title="Cuencas no vistas, periodo de validación")
fig.tight_layout(); fig.savefig(OUT / "fig_seleccion.png", dpi=200); plt.show()"""),
    ("md", r"""**Lectura.** En cuencas no vistas Random Forest queda en 0,291 y gradient boosting en 0,289: una diferencia de 0,002, muy por debajo del margen de 0,02 fijado de antemano. Por la regla de desempate gana el más simple, **gradient boosting**, que además entrena unas 3,5 veces más rápido (118 s contra 410 s con todos los datos de entrenamiento + validación). El bootstrap pareado confirma el empate: cuenca por cuenca, la diferencia con Random Forest es 0,003 (IC 95 %: −0,007 a 0,010), mientras que frente a Ridge gradient boosting mejora 0,08 (0,045 a 0,10). No es una victoria clara: Random Forest tiene 6 cuencas más con NSE espacial positivo (187 contra 181) y es mejor en el Pacífico (0,31 contra 0,23). Los tres algoritmos pierden entre 0,04 y 0,15 de NSE al pasar de cuencas vistas a cuencas no vistas, así que buena parte del error en cuencas nuevas es de transferencia y no de ajuste. Por región, el Orinoco es la más fácil (0,59) y el Caribe la más difícil: ahí gradient boosting (0,05) queda por debajo de Ridge (0,14), igual que en el Amazonas (0,22 contra 0,26), aunque este último tiene solo 11 cuencas."""),

    ("md", r"""## 3. Evaluación en prueba (una sola vez)
Con la elección congelada, cada algoritmo se reentrena con entrenamiento + validación y se predice el periodo de prueba. Se reportan los tres porque P3 los compara; la elección no cambia. Las preguntas y criterios son los de la Tabla 4 del primer reporte, y cada mediana va con su intervalo de confianza del 95 % por bootstrap, remuestreando grupos de cuencas anidadas (`val.resumir_ic` y `val.bootstrap_pareado`, sección 5b del ítem 9).

### 3a. P1: ¿el modelo es confiable en cuencas con estación?
Criterio: NSE y KGE medianos ≥ 0,70, y KPIs 1 y 2 en meta."""),
    ("code", r"""mt = mo.metricas(pt, ALG)
tab = pd.concat({a: val.resumir(mt.loc[a], region) for a in ALG}, axis=1).loc[ORDEN + ["Nacional"]]
display(tab.round(3))
ic_t = pd.concat({m_: val.resumir_ic(mt.loc[ELEGIDO], region, grupo, metrica=m_) for m_ in ("NSE", "KGE")}, axis=1).loc[ORDEN + ["Nacional"]]
display(ic_t.round(3).rename_axis(f"{ELEGIDO}, cuencas con estación"))
mt.reset_index().to_csv(OUT / "metricas_prueba_temporal.csv", index=False)"""),
    ("md", r"""**KPIs 1 y 2 en cuencas con estación.** KPI 1: $EVM = \sum|V_{est} - V_{obs}| / \sum V_{obs}$ por cuenca, sobre los meses con al menos 25 días con dato; meta: EVM ≤ 15 % en al menos el 70 % de las cuencas. KPI 2: una alerta es un día con caudal estimado sobre el percentil 95 de la cuenca (calculado con el caudal observado del periodo de entrenamiento); metas: recall ≥ 0,70 y precisión ≥ 0,50. Frente a no usar el modelo, con beneficio $B$ por creciente detectada y costo $C$ por falsa alarma, $VE = VP \cdot B - FP \cdot C$ es positivo si $C/B < VP/FP$; mientras no haya costos validados se reporta esa razón de equilibrio."""),
    ("code", r"""umbral = mo.umbral_creciente(X)

def kpis_1_2(pred, a):
    e, c = mo.evm(pred, a), mo.crecientes(pred, a, umbral)
    eq = (c.vp / c.fp.replace(0, np.nan)).fillna(np.inf)
    return {"EVM mediano": e.median(), "% de cuencas con EVM ≤ 15 %": 100 * (e <= .15).mean(),
            "recall mediano": c.recall.median(), "precisión mediana": c.precision.median(),
            "C/B de equilibrio (mediana por cuenca)": eq.median(), "C/B de equilibrio (toda la red)": c.vp.sum() / c.fp.sum()}

k_t = pd.DataFrame({a: kpis_1_2(pt, a) for a in ALG}).T
display(k_t.round(3).rename_axis("cuencas con estación"))
print(f"Días de creciente observados en prueba: {int(mo.crecientes(pt, ELEGIDO, umbral).dias_creciente.sum()):,}")"""),
    ("md", r"""### 3b. P2: ¿sigue siéndolo en cuencas sin estación?
Criterio: NSE mediano ≥ 0,50, también por región. Validación cruzada espacial sobre el periodo de prueba con los folds del ítem 9 ($u$ = 0,2), que es la estimación principal, y con folds de **sistemas de ríos completos**, que no dejan ninguna área compartida entre entrenamiento y evaluación y dan la cota inferior (sección 3e del ítem 9). Además, el modelo escogido se repite con las dos semillas de folds siguientes mejor equilibradas."""),
    ("code", r"""me = mo.metricas(pe[S0], ALG)
ms = mo.metricas(ps, [ELEGIDO]).loc[ELEGIDO]
tab_e = pd.concat({a: val.resumir(me.loc[a], region) for a in ALG}, axis=1).loc[ORDEN + ["Nacional"]]
display(tab_e.round(3))
rango = pd.concat({"u = 0,2 (principal)": val.resumir_ic(me.loc[ELEGIDO], region, grupo),
                   "sistemas completos (cota inferior)": val.resumir_ic(ms, region, grupo)}, axis=1).loc[ORDEN + ["Nacional"]]
display(rango.round(3).rename_axis(f"NSE de {ELEGIDO}, cuencas sin estación"))
sem = pd.Series({s: pdat.metricas_por_cuenca(p.gauge_id, p.q, p[ELEGIDO]).NSE.median() for s, p in pe.items()}, name=f"NSE mediano espacial ({ELEGIDO})")
display(sem.rename_axis("semilla de los folds").round(3).to_frame())
sin_vecinas = folds.index[folds.aguas_arriba < .05]
print(f"NSE mediano en las {len(sin_vecinas)} cuencas sin cuencas de entrenamiento aguas arriba: {me.loc[ELEGIDO].NSE.loc[sin_vecinas].median():.3f}")

k_e = pd.DataFrame({**{a: kpis_1_2(pe[S0], a) for a in ALG}, f"{ELEGIDO}, sistemas completos": kpis_1_2(ps, ELEGIDO)}).T
k_e["cuencas con NSE ≥ 0,5 (denominador del KPI 3)"] = [int((me.loc[a].NSE >= .5).sum()) for a in ALG] + [int((ms.NSE >= .5).sum())]
display(k_e.round(3).rename_axis("cuencas sin estación"))
me.reset_index().to_csv(OUT / "metricas_prueba_espacial.csv", index=False)
ms.reset_index().to_csv(OUT / "metricas_prueba_espacial_sistemas.csv", index=False)"""),
    ("md", r"""### 3c. P3: ¿el modelo escogido agrega valor frente a la regresión lineal y al Random Forest?
Criterio: bootstrap pareado de la diferencia de NSE por cuenca; el IC 95 % de la mejora mediana excluye 0 y la mejora mediana es ≥ 0,10. En el primer reporte P3 compara el LSTM; como el LSTM no se entrena (sección 0), aquí se responde para el modelo escogido, y la comparación con el LSTM queda pendiente."""),
    ("code", r"""p3 = pd.DataFrame([val.bootstrap_pareado(m.loc[ELEGIDO].NSE, m.loc[o].NSE, grupo).rename(f"{caso}: {ELEGIDO} − {o}")
                   for caso, m in (("con estación", mt), ("sin estación", me)) for o in ALG if o != ELEGIDO])
display(p3.round(3))"""),
    ("md", "### 3d. Resumen de criterios"),
    ("code", r"""def ic(t):
    return f"{t.mediana:.2f} (IC {t.IC95_inf:.2f} a {t.IC95_sup:.2f})"

nt, kt, ne = ic_t.loc["Nacional", "NSE"], ic_t.loc["Nacional", "KGE"], rango.loc["Nacional", "u = 0,2 (principal)"]
ns_ = rango.loc["Nacional", "sistemas completos (cota inferior)"]
reg_ok = [r for r in ORDEN if rango.loc[r, ("u = 0,2 (principal)", "mediana")] >= .5]
filas_r = [
    ("P1", "NSE mediano, cuencas con estación", "≥ 0,70", ic(nt), nt.mediana >= .7),
    ("P1", "KGE mediano, cuencas con estación", "≥ 0,70", ic(kt), kt.mediana >= .7),
    ("P1", "KPI 1: % de cuencas con EVM ≤ 15 %", "≥ 70 %", f"{k_t.loc[ELEGIDO, '% de cuencas con EVM ≤ 15 %']:.0f} %", k_t.loc[ELEGIDO, "% de cuencas con EVM ≤ 15 %"] >= 70),
    ("P1", "KPI 2: recall mediano", "≥ 0,70", f"{k_t.loc[ELEGIDO, 'recall mediano']:.2f}", k_t.loc[ELEGIDO, "recall mediano"] >= .7),
    ("P1", "KPI 2: precisión mediana", "≥ 0,50", f"{k_t.loc[ELEGIDO, 'precisión mediana']:.2f}", k_t.loc[ELEGIDO, "precisión mediana"] >= .5),
    ("P1", "KPI 2: valor esperado", "> 0", f"> 0 si C/B < {k_t.loc[ELEGIDO, 'C/B de equilibrio (toda la red)']:.2f}", "depende de C/B"),
    ("P2", "NSE mediano, cuencas sin estación (u = 0,2)", "≥ 0,50", ic(ne), ne.mediana >= .5),
    ("P2", "NSE mediano, sistemas completos (cota inferior)", "≥ 0,50", ic(ns_), ns_.mediana >= .5),
    ("P2", "regiones con NSE mediano ≥ 0,50", "todas", f"{len(reg_ok)} de 5 ({', '.join(reg_ok) or 'ninguna'})", len(reg_ok) == 5),
    ("P2", "KPI 1: % de cuencas no vistas con EVM ≤ 15 %", "≥ 70 %", f"{k_e.loc[ELEGIDO, '% de cuencas con EVM ≤ 15 %']:.0f} %", k_e.loc[ELEGIDO, "% de cuencas con EVM ≤ 15 %"] >= 70),
    ("P2", "KPI 3: cuencas no vistas con NSE ≥ 0,5 (denominador)", "costos por validar", f"{k_e.loc[ELEGIDO, 'cuencas con NSE ≥ 0,5 (denominador del KPI 3)']} de 248", "pendiente"),
] + [("P3", f"mejora mediana {i.split(': ')[0]} frente a {i.split(' − ')[1]}", "IC excluye 0 y ≥ 0,10",
      f"{r['mejora mediana']:.2f} (IC {r.IC95_inf:.2f} a {r.IC95_sup:.2f})", r.cumple) for i, r in p3.iterrows()]
crit = pd.DataFrame(filas_r, columns=["pregunta", "criterio", "meta", "resultado", "¿cumple?"])
crit["¿cumple?"] = crit["¿cumple?"].map(lambda v: {True: "sí", False: "no"}.get(v, v) if isinstance(v, (bool, np.bool_)) else v)
display(crit.set_index(["pregunta", "criterio"]))
crit.to_csv(OUT / "criterios_p1_p3.csv", index=False)"""),
    ("md", r"""**Lectura.** El modelo escogido supera claramente a la regresión lineal en cuencas con estación, pero no cumple las metas del primer reporte para P1 ni para P2.

- **P1 no se cumple.** En cuencas con estación el NSE mediano en prueba es 0,37 (IC 95 %: 0,32 a 0,40) y el KGE 0,50 (0,46 a 0,55): los intervalos completos quedan lejos de 0,70. Por región, solo el Orinoco se acerca (NSE 0,69; IC 0,39 a 0,75) y el Pacífico llega a 0,50; el Magdalena-Cauca y el Caribe quedan en 0,33 y 0,30, con intervalos que no pasan de 0,38. Los KPIs de negocio tampoco llegan: solo el 13 % de las cuencas tiene un error de volumen mensual de 15 % o menos (meta: 70 %; EVM mediano 24 %), y el recall de crecientes es 0,17 (meta: 0,70), con una precisión de 0,50 que sí está en la meta. En toda la red hay 0,91 crecientes detectadas por cada falsa alarma, así que el valor esperado de las alertas es positivo solo si una falsa alarma cuesta menos que el 91 % de lo que vale detectar una creciente.
- **P2 no se cumple.** En cuencas sin estación el NSE mediano es 0,21 (IC 0,13 a 0,25) con los folds principales y 0,16 (0,09 a 0,22) con sistemas de ríos completos, la cota inferior. El resultado es estable entre semillas de folds (0,20 a 0,21). Solo el Orinoco pasa de 0,50 (0,53; IC 0,24 a 0,68); en el Caribe y el Amazonas los intervalos incluyen valores negativos. El KPI 1 en cuencas no vistas, donde lo define el primer reporte, queda en 3 % de cuencas con EVM ≤ 15 %. Para el KPI 3, 40 de las 248 cuencas no vistas tienen NSE ≥ 0,5 (36 con sistemas completos): ese es el denominador del costo por cuenca cubierta, que espera los costos del profesional del sector.
- **P3 se cumple solo frente a la regresión lineal en cuencas con estación.** Ahí el modelo mejora el NSE en una mediana de 0,16 por cuenca (IC 0,14 a 0,21; mejora el 92 % de las cuencas). En cuencas sin estación la mejora es real pero menor: 0,06 (IC 0,02 a 0,08), por debajo de 0,10. Frente al Random Forest no hay diferencia en ningún caso (−0,002 y 0,005, con intervalos que incluyen 0): los dos modelos de árboles son intercambiables, y gradient boosting se prefiere por simplicidad (sección 2). La mediana remuestreada no se ve afectada por las dos cuencas con caudal casi constante (24017820 y 16057050, con NSE de −92 y −35), que sí distorsionarían una prueba t.

En resumen, el modelo reproduce el régimen estacional (sección 4), sobre todo en la Orinoquía, pero no alcanza la confiabilidad diaria que el primer reporte pide para calcular aportes a embalses, y menos en cuencas sin estación."""),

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

    ("md", r"""## 5. Oportunidades de mejora
Ordenadas por el problema que atacan; las primeras son las de menor costo.

1. **Picos recortados y estiajes sobreestimados.** Entrenar sobre $\log(q + \varepsilon)$ o $\sqrt{q}$ en lugar de $q$, o ponderar más los días altos en la pérdida. El caudal tiene cola pesada y el error cuadrático empuja las predicciones hacia el medio, que es lo que muestran las curvas de duración. Con la transformación logarítmica tampoco habría caudales negativos.
2. **Respuesta a eventos de lluvia.** Agregar entradas que describan aguaceros y no solo acumulados: lluvia de los dos o tres días anteriores por separado, máximo de 3 días, intensidad, y un índice de humedad antecedente con decaimiento ajustado al tiempo de respuesta de la cuenca (que depende del área y la pendiente). Hoy la lluvia del día casi no se usa, y de eso depende el recall de crecientes (KPI 2).
3. **Cuencas no vistas (P2).** El modelo usa poco los atributos estáticos. Hay dos caminos: predecir el caudal normalizado por la media de largo plazo de la cuenca y estimar esa media aparte a partir de los atributos (regionalización en dos etapas), o entrenar modelos por región, donde el Orinoco ya funciona bien. El Caribe y el Amazonas tienen pocas cuencas (44 y 11) y necesitan más estaciones.
4. **Cuencas con caudal casi constante.** Las cuencas 24017820 y 16057050 devuelven como caudal solo el 6 % y el 5 % de la lluvia, posible señal de regulación o extracciones, y ninguna de las seis banderas de la limpieza las marca. Conviene agregar una bandera para coeficientes de escorrentía muy bajos y revisarlas antes de decidir si se sacan. Para los KPIs conviene reportar también el NSE acotado o el KGE, que no se rompen con estos casos.
5. **Modelo secuencial.** En la literatura de CAMELS, las redes recurrentes (LSTM) alcanzan NSE medianos cercanos a 0,7 porque aprenden la memoria de la cuenca sin variables acumuladas hechas a mano. No se entrenó porque no se vio en el curso; queda sujeto a la aprobación del profesor.
6. **Metas de P1 y P2.** Las metas de 0,70 y 0,50 venían de esos modelos secuenciales. Para un modelo tabular sin caudal rezagado, como este, metas más realistas serían NSE alrededor de 0,5 en cuencas con estación y 0,3 sin estación. Conviene revisarlas con el cliente antes de decidir si el modelo sirve para el producto de datos.
7. **Búsqueda de hiperparámetros.** Como los hiperparámetros movieron el NSE menos de 0,02, el esfuerzo rinde más en variables y en la transformación del objetivo que en grillas más grandes."""),
    ("md", r"""## 6. Lo que pide el ítem 10

| Lo que pide la rúbrica | Dónde |
|---|---|
| Al menos tres algoritmos | Ridge, gradient boosting y Random Forest (sección 1) |
| Diferentes conjuntos de hiperparámetros | 28 configuraciones (sección 1) |
| Evaluación cuantitativa con las métricas del enfoque analítico | NSE, KGE, RMSE y MAE por cuenca; P1, P2 y P3 con IC 95 % por bootstrap y KPIs 1 a 3 (sección 3) |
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
