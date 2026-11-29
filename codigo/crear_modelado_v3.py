"""Genera notebooks/modelado_v3.ipynb (ítem 10, versión 3: preentrenamiento global y ajuste fino por región).

Uso: primero la v1 (python codigo/modelado.py y codigo/lstm.py) y la v3 con la GPU (python codigo/modelado_v3.py, entorno .venv_gpu);
después este script y jupyter nbconvert --to notebook --execute notebooks/modelado_v3.ipynb --inplace. El notebook solo lee resultados.
"""
from pathlib import Path

import nbformat as nbf

BASE = Path(__file__).resolve().parent.parent
DESTINO = BASE / "notebooks/modelado_v3.ipynb"

CELDAS = [
    ("md", r"""# Modelo v3: preentrenamiento global y ajuste fino por región (ítem 10)

La v1 usa los datos tal como salen de la preparación y la v2 prueba cambios sobre el Gradient boosting (objetivo, variables, pesos, capacidad, un modelo por región): ninguno movió el resultado. La **v3** cambia de enfoque y prueba el **aprendizaje por transferencia** dentro de CAMELS-COL, el esquema que usa la literatura de hidrología con redes recurrentes:

1. **Preentrenamiento global.** Un LSTM regional (ventanas de 365 días de lluvia, temperaturas, ETP y estacionalidad, más los atributos de la cuenca, sin caudal observado) se entrena con las cuencas de entrenamiento de todo el país.
2. **Ajuste fino por región.** El modelo global se copia una vez por región y se sigue entrenando, con tasa de aprendizaje baja y pocas épocas, solo con las cuencas de esa región. Una cuenca sin estación se estima con el modelo de su región, que se conoce por sus atributos.

No se ajusta **por cuenca**: eso exige caudal observado de la propia cuenca y el producto debe servir donde no hay estación.

| Se mantiene (como en la v1 y la v2) | Se cambia |
|---|---|
| 248 cuencas, mismas filas, mismos folds del ítem 9 | el modelo: LSTM en GPU (PyTorch), 30 épocas, 128 unidades |
| criterio: mediana del NSE por cuenca; la prueba se usa una sola vez | entrenamiento en dos etapas: global y ajustado por región |
| sin caudal rezagado como entrada | el ajuste fino se escoge en validación (tasa de aprendizaje y épocas) |

Se comparan seis modelos sobre **los mismos días y cuencas de prueba**: Ridge (línea base), Random Forest, Gradient boosting y LSTM de Keras (todos de la v1), y el **v3 global** (preentrenado, sin ajuste) y el **v3 ajustado**. Comparar el v3 global con el ajustado separa lo que aporta el ajuste fino de lo que aporta el nuevo entrenamiento en GPU."""),
    ("md", "## 0. Configuración del entorno"),
    ("code", r"""import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import cohen_kappa_score, confusion_matrix

pd.set_option("display.max_columns", None)
sns.set_theme(style="whitegrid")
RAIZ = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(RAIZ / "codigo"))
import modelado as mo
import preparar_datos as pdat
import validacion as val

OUT = RAIZ / "salidas/modelos_v3"
assert (OUT / "eleccion.json").exists(), "Falta la v3: ejecute `python codigo/modelado_v3.py` con el entorno .venv_gpu"
ORDEN = ["Magdalena-Cauca", "Orinoco", "Caribe", "Pacífico", "Amazonas"]
eleccion = json.load(open(OUT / "eleccion.json")); v1 = json.load(open(mo.SALIDA / "eleccion.json")); S0 = v1["semillas_p6"][0]
leer = lambda ruta: pd.read_csv(ruta, dtype={"gauge_id": str}, parse_dates=["Fecha"])
pt, pe = mo.leer_predicciones("prediccion_prueba_temporal.csv.gz"), mo.leer_predicciones(f"prediccion_prueba_espacial_s{S0}.csv.gz")
lt_, le_ = leer(mo.SALIDA / "lstm_prediccion_prueba_temporal.csv.gz"), leer(mo.SALIDA / f"lstm_prediccion_prueba_espacial_s{S0}.csv.gz")
t3, e3 = leer(OUT / "prediccion_prueba_temporal.csv.gz"), leer(OUT / f"prediccion_prueba_espacial_s{S0}.csv.gz")
K = ["gauge_id", "Fecha"]
def unir(a, l, b):
    d = a[K + ["q", "Ridge", "Random Forest", "Gradient boosting"]].merge(l[K + ["LSTM"]], on=K).merge(b[K + ["v3_global", "v3_ajustado"]], on=K)
    return d.rename(columns={"Gradient boosting": "Gradient boosting (v1)", "LSTM": "LSTM (v1)", "v3_global": "v3 global", "v3_ajustado": "v3 ajustado"})
ct, ce = unir(pt, lt_, t3), unir(pe, le_, e3)
assert len(ct) == len(pt) == len(t3) and len(ce) == len(pe) == len(e3), "los modelos deben cubrir las mismas filas"
ALG = ["Ridge", "Random Forest", "Gradient boosting (v1)", "LSTM (v1)", "v3 global", "v3 ajustado"]
COLOR = {"Ridge": "#8b9099", "Random Forest": "#1baf7a", "Gradient boosting (v1)": "#2a78d6", "LSTM (v1)": "#eda100", "v3 global": "#9b59b6", "v3 ajustado": "#d62728"}
est, X, col_num, col_cat = mo.preparar(); region = est.region
grupo = pd.read_csv(mo.FOLDS, dtype={"gauge_id": str}).set_index("gauge_id").grupo
umbral = mo.umbral_creciente(X)
print(f"{len(ct):,} días de prueba, {ct.gauge_id.nunique()} cuencas; modelo base: {eleccion['modelo']}; ajuste escogido: {eleccion['ajuste']}")"""),

    ("md", r"""## 1. Preentrenamiento y ajuste fino (validación)
El LSTM global se entrena con las cuencas de entrenamiento (hasta 2.000 días por cuenca, como en la v1) y se evalúa en el periodo de validación. Después se ajusta una copia por región, con las filas de entrenamiento de esa región, para cada combinación de tasa de aprendizaje y número de épocas. La primera fila es el modelo global sin ajuste. Gana el ajuste con mayor NSE mediano por cuenca en validación."""),
    ("code", r"""busq = pd.read_csv(OUT / "busqueda.csv")
busq["configuración"] = np.where(busq.epocas == 0, "sin ajuste (global)", "tasa " + busq.lr.map(lambda x: f"{x:g}".replace(".", ",")) + ", " + busq.epocas.astype(str) + " épocas")
display(busq.set_index("configuración")[["NSE_mediano", "KGE_mediano"]].round(4))
fig, ax = plt.subplots(figsize=(8, 3.2))
c = ["#9b59b6"] + ["#d62728"] * (len(busq) - 1)
ax.barh(busq["configuración"], busq.NSE_mediano, color=c); ax.invert_yaxis(); ax.set(xlabel="NSE mediano en validación (cuencas vistas)", xlim=(busq.NSE_mediano.min() - .02, busq.NSE_mediano.max() + .01))
fig.tight_layout(); fig.savefig(OUT / "fig_v3_ajuste_fino.png", dpi=200); plt.show()"""),
    ("md", r"""**Lectura.** El preentrenamiento global ya rinde un NSE mediano de 0,456 en validación (cuencas vistas), por encima de los 0,42 a 0,44 de los modelos de árboles y de los 0,43 del LSTM de Keras: entrenar 30 épocas en la GPU, en vez de 10 en CPU, mejora al LSTM. El ajuste fino por región suma poco: la mejor combinación (tasa de 0,0001 y 8 épocas) da 0,464, ocho milésimas más, y las seis combinaciones quedan entre 0,459 y 0,464, así que el resultado casi no depende de cómo se ajuste."""),

    ("md", r"""## 2. Selección en validación espacial: global frente a ajustado
Para cuencas sin estación, en cada uno de los 5 folds se preentrena con las cuencas de los otros folds, se ajusta una copia por región con las cuencas de entrenamiento de esa región (sin la cuenca evaluada) y se evalúa el periodo de validación de las cuencas del fold que quedó fuera. Regla de la v1: un modelo más complejo solo se prefiere si supera al simple por al menos 0,02 de NSE mediano."""),
    ("code", r"""sel = pd.read_csv(OUT / "seleccion_espacial.csv", dtype={"gauge_id": str})
por_fold = sel.groupby(["fold", "modelo"]).NSE.median().unstack()[["global", "ajustado"]]
por_fold.loc["todas"] = sel.groupby("modelo").NSE.median()[["global", "ajustado"]]
display(por_fold.round(3).rename_axis("NSE mediano espacial (validación)"))
g_, a_ = (sel[sel.modelo == m].set_index("gauge_id").NSE for m in ("global", "ajustado"))
display(val.bootstrap_pareado(a_, g_, grupo).to_frame("ajustado − global").T.round(3))
fig, ax = plt.subplots(figsize=(7, 3)); sns.boxplot(data=sel, x="fold", y="NSE", hue="modelo", palette={"global": "#9b59b6", "ajustado": "#d62728"}, showfliers=False, ax=ax)
ax.axhline(0, color="#555", lw=.6); ax.set(ylim=(-1, 1), title="Cuencas no vistas, periodo de validación"); fig.tight_layout(); fig.savefig(OUT / "fig_v3_seleccion.png", dpi=200); plt.show()
SEL_AJUSTADO = bool(por_fold.loc["todas", "ajustado"] - por_fold.loc["todas", "global"] >= .02)
print("regla de la v1 (ventaja de al menos 0,02):", "el ajustado reemplaza al global" if SEL_AJUSTADO else "se queda el global, que es el más simple")"""),
    ("md", r"""**Lectura.** En cuencas sin estación el ajuste fino **no ayuda de forma consistente**. De los 5 folds mejora en dos (0,246 a 0,271 y 0,176 a 0,214) y empeora en tres, con el fold 3 cayendo de 0,166 a 0,101. En todas las cuencas queda en 0,221 contra 0,218 del modelo global; la diferencia mediana por cuenca es de −0,001 (IC 95 %: −0,007 a 0,009), que no se distingue de cero y está lejos de los 0,02 que pide la regla. **Por la regla de la v1 se queda el modelo global**, que es el más simple. Una explicación probable es que, con pocas cuencas por región (de 11 a 136), ajustar el modelo con ellas lo acerca a las cuencas de entrenamiento de la región, pero no le enseña a generalizar a una cuenca que no vio."""),

    ("md", r"""## 3. Evaluación en prueba (una sola vez)
Con el ajuste ya fijado, el modelo global se preentrena con entrenamiento + validación (hasta 3.000 días por cuenca) y se ajusta una copia por región; se predice el periodo de prueba. En cuencas con estación (P1) se usan todas las cuencas; en cuencas sin estación (P2), los 5 folds del ítem 9 con la cuenca fuera del preentrenamiento y del ajuste."""),
    ("code", r"""mt, me = mo.metricas(ct, ALG), mo.metricas(ce, ALG)
def nacional(m): return pd.DataFrame({a: val.resumir(m.loc[a], region).loc["Nacional"] for a in ALG}).T[["NSE", "KGE", "RMSE", "MAE"]]
display(pd.concat({"P1: cuencas con estación": nacional(mt), "P2: cuencas sin estación": nacional(me)}, axis=1).round(3))
tr_ = lambda m: pd.DataFrame({a: val.resumir(m.loc[a], region).NSE for a in ALG}).loc[ORDEN + ["Nacional"]]
display(pd.concat({"P1: NSE mediano por región": tr_(mt), "P2: NSE mediano por región": tr_(me)}, axis=1).round(3))
ic = pd.concat({"P1": val.resumir_ic(mt.loc["v3 ajustado"], region, grupo).loc[ORDEN + ["Nacional"]], "P2": val.resumir_ic(me.loc["v3 ajustado"], region, grupo).loc[ORDEN + ["Nacional"]]}, axis=1)
display(ic.round(3).rename_axis("NSE mediano del v3 ajustado, IC 95 %"))"""),
    ("md", "### 3a. ¿Mejora a los demás? (P3: el intervalo del 95 % excluye 0 y la mejora mediana es ≥ 0,10)"),
    ("code", r"""pares = [("v3 ajustado", "v3 global"), ("v3 ajustado", "Ridge"), ("v3 ajustado", "Random Forest"), ("v3 ajustado", "Gradient boosting (v1)"), ("v3 ajustado", "LSTM (v1)"), ("v3 global", "LSTM (v1)")]
p3 = pd.DataFrame([val.bootstrap_pareado(m_.loc[a].NSE, m_.loc[b].NSE, grupo).rename((ev, f"{a} − {b}")) for ev, m_ in (("P1: cuencas vistas", mt), ("P2: cuencas no vistas", me)) for a, b in pares])
p3.index.names = ["evaluación", "comparación"]; display(p3.round(3)); p3.to_csv(OUT / "p3_v3.csv")"""),
    ("md", "### 3b. KPI de todos los modelos"),
    ("code", r"""filas_k = {}
for a in ALG:
    cr, ev = mo.crecientes(ct, a, umbral), mo.evm_documento(ce, a)
    filas_k[a] = {"P1: NSE mediano (≥ 0,70)": mt.loc[a].NSE.median(), "P1: KGE mediano (≥ 0,70)": mt.loc[a].KGE.median(), "P2: NSE mediano (≥ 0,50)": me.loc[a].NSE.median(),
                  "KPI 1: % no vistas con EVM ≤ 15 % (≥ 70 %)": 100 * (ev <= .15).mean(), "KPI 2: recall (≥ 0,70)": cr.recall.median(), "KPI 2: precisión (≥ 0,50)": cr.precision.median()}
kpi = pd.DataFrame(filas_k); display(kpi.round(3)); kpi.to_csv(OUT / "kpis_v3.csv")"""),
    ("md", r"""**Lectura.** El v3 ajustado es el mejor modelo en cuencas con estación, por poco, y no mejora en cuencas sin estación; para el producto, que debe servir donde no hay estación, sigue siendo mejor el Gradient boosting de la v1.

- **P1, cuencas con estación.** NSE mediano de 0,382 (IC 95 %: 0,343 a 0,431) y KGE de 0,518, el más alto de los seis (Gradient boosting: 0,373 y 0,499; LSTM de Keras: 0,349 y 0,500). La ventaja sobre el Gradient boosting es de 0,016 por cuenca (IC de 0,007 a 0,023): significativa, pero unas seis veces menor que el 0,10 que exige P3. El ajuste fino aporta 0,005 sobre el v3 global (IC de 0,001 a 0,009), así que casi todo lo que gana el v3 viene del entrenamiento más largo en GPU. Sigue lejos de la meta de 0,70.
- **P2, cuencas sin estación.** NSE mediano de 0,170 (IC 95 %: 0,108 a 0,282), **por debajo de los árboles** (Gradient boosting 0,207; Random Forest 0,205), aunque las diferencias (−0,004 y −0,010, con intervalos de −0,036 a 0,033 y de −0,037 a 0,019) no se distinguen de cero. El v3 global queda en 0,177 y el LSTM de Keras en 0,174. Frente a la meta de 0,50, está muy lejos. En cuencas sin estación, preentrenar y ajustar no supera a los árboles.
- **P3, el LSTM frente a la regresión lineal y al Random Forest.** Frente a la regresión lineal, el v3 ajustado mejora 0,188 en cuencas vistas (IC de 0,148 a 0,227) y cumple el criterio; en no vistas mejora 0,075 (IC de 0,026 a 0,113), que excluye 0 pero no llega a 0,10. Frente al Random Forest no agrega valor: 0,011 en vistas (IC de −0,001 a 0,016) y −0,010 en no vistas (IC de −0,037 a 0,019).
- **Por región, sin estación.** El Amazonas llega a 0,370 (la v1: 0,132 con Gradient boosting y 0,281 con el LSTM de Keras) y el Pacífico a 0,365 (0,304), pero con 11 y 20 cuencas e intervalos amplios (−0,14 a 0,69 en el Amazonas). El Caribe cae a −0,005 (Gradient boosting: 0,156): el LSTM generaliza peor en esa región.
- **KPI.** No cambian de lado: error de volumen mensual de 15 % o menos en el 2,8 % de las cuencas sin estación (meta de 70 %), recall de crecientes de 0,151 (meta de 0,70) y precisión de 0,514 (cumple el 0,50)."""),

    ("md", r"""## 4. ¿Qué hace el ajuste fino en cada región?
Diferencia de NSE por cuenca entre el modelo ajustado y el global (positiva: el ajuste ayudó). Cada punto es una cuenca; la raya es la mediana de la región, con su intervalo del 95 % por bootstrap."""),
    ("code", r"""d_t = (mt.loc["v3 ajustado"].NSE - mt.loc["v3 global"].NSE); d_e = (me.loc["v3 ajustado"].NSE - me.loc["v3 global"].NSE)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True); filas_r = []
for a_, d, tt in ((ax[0], d_t, "P1: cuencas vistas"), (ax[1], d_e, "P2: cuencas no vistas")):
    dd = d.clip(-.5, .5).rename("dNSE").to_frame().assign(region=lambda t: t.index.map(region))
    sns.stripplot(data=dd, x="region", y="dNSE", order=ORDEN, palette=["#2a78d6", "#1baf7a", "#eb6834", "#eda100", "#e87ba4"], size=4, alpha=.7, ax=a_)
    a_.axhline(0, color="#555", lw=.8); a_.set(title=tt, xlabel="", ylabel="NSE ajustado − NSE global (recortado a ±0,5)"); a_.tick_params(axis="x", rotation=20)
    for r_ in ORDEN:
        b = val.bootstrap_mediana(d[region.reindex(d.index) == r_], grupo); filas_r.append({"evaluación": tt, "región": r_, "cuencas": int(b.cuencas), "mediana": b.mediana, "IC95_inf": b.IC95_inf, "IC95_sup": b.IC95_sup})
fig.tight_layout(); fig.savefig(OUT / "fig_v3_efecto_region.png", dpi=200); plt.show()
display(pd.DataFrame(filas_r).set_index(["evaluación", "región"]).round(3))"""),
    ("md", r"""**Lectura.** El ajuste fino por región se nota en cuencas que el modelo ya vio y no se traslada a cuencas nuevas. En cuencas con estación suma entre 0,010 y 0,032 de NSE por región, y solo en el Orinoco (+0,014; IC de 0,008 a 0,022) y el Caribe (+0,012; IC de 0,005 a 0,027) el intervalo excluye 0. En cuencas sin estación los efectos van de −0,052 a +0,019 y todos los intervalos incluyen 0; el Amazonas, con solo 11 cuencas, es la región donde más se ve el riesgo del ajuste fino (−0,052)."""),

    ("md", r"""## 5. Gráficos de evaluación (Prácticas 1, 2 y 4)
### 5a. Distribución del NSE entre cuencas"""),
    ("code", r"""fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for a_, m_, tt, meta in ((ax[0], mt, "P1: cuencas con estación", .7), (ax[1], me, "P2: cuencas sin estación", .5)):
    for a in ALG:
        v = np.sort(m_.loc[a].NSE.dropna().clip(-1, 1)); a_.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=COLOR[a], lw=2.2 if a.startswith("v3") else 1.2, label=f"{a} (mediana {np.median(m_.loc[a].NSE.dropna()):.2f})")
    a_.axvline(meta, color="#555", ls=":"); a_.set(xlim=(-1, 1), xlabel="NSE por cuenca (recortado a −1)", title=tt); a_.legend(fontsize=7, loc="upper left")
ax[0].set_ylabel("fracción de cuencas con NSE ≤ x"); fig.tight_layout(); fig.savefig(OUT / "fig_v3_ecdf.png", dpi=200); plt.show()
for a in ALG: print(f"{a:24s} NSE ≥ meta: {int((mt.loc[a].NSE >= .7).sum()):3d} cuencas vistas (0,70), {int((me.loc[a].NSE >= .5).sum()):3d} no vistas (0,50)")"""),
    ("md", "### 5b. Matrices de confusión (Práctica 2): alertas de creciente y cuatro categorías de caudal"),
    ("code", r"""d0 = ct.join(umbral, on="gauge_id"); obs_c = (d0.q > d0.umbral).to_numpy()
qt = X[X.particion == "entrenamiento"].groupby("gauge_id").q.quantile([.25, .75, .95]).unstack(); qt.columns = ["q25", "q75", "q95"]; d1 = ct.join(qt, on="gauge_id")
cat = lambda s_: ((s_ > d1.q25).astype(int) + (s_ > d1.q75).astype(int) + (s_ > d1.q95).astype(int)).to_numpy()
NOMBRES = ["estiaje", "normal", "alto", "creciente"]; c_obs = cat(d1.q); MOD = ["Gradient boosting (v1)", "v3 global", "v3 ajustado"]
fig, ax = plt.subplots(2, 3, figsize=(13, 7.6)); filas_m = {}
for j, n in enumerate(MOD):
    est_c = (d0[n] > d0.umbral).to_numpy(); cm = confusion_matrix(obs_c, est_c); pc = cm / cm.sum(1, keepdims=True)
    sns.heatmap(pc, annot=np.array([[f"{100 * pc[a, b]:.0f} %\n{cm[a, b]:,}".replace(",", ".") for b in range(2)] for a in range(2)]), fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax[0, j],
                xticklabels=["sin alerta", "alerta"], yticklabels=["sin creciente", "creciente"], linewidths=1); ax[0, j].set(title=f"{n}: alertas", xlabel="estimado", ylabel="observado" if j == 0 else "")
    c_est = cat(d1[n]); cm4 = confusion_matrix(c_obs, c_est, labels=range(4)); p4 = cm4 / cm4.sum(1, keepdims=True)
    sns.heatmap(p4, annot=np.array([[f"{100 * p4[a, b]:.0f} %" for b in range(4)] for a in range(4)]), fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax[1, j], xticklabels=NOMBRES, yticklabels=NOMBRES, linewidths=1)
    ax[1, j].set(title=f"{n}: cuatro categorías", xlabel="estimado", ylabel="observado" if j == 0 else ""); ax[1, j].tick_params(axis="x", rotation=30)
    filas_m[n] = {"recall de crecientes": cm[1, 1] / cm[1].sum(), "precisión": cm[1, 1] / cm[:, 1].sum(), "F1": 2 * cm[1, 1] / (cm[1].sum() + cm[:, 1].sum()), "falsas alarmas (% sin creciente)": 100 * cm[0, 1] / cm[0].sum(),
                  "exactitud 4 categorías": float((c_obs == c_est).mean()), "kappa de Cohen": cohen_kappa_score(c_obs, c_est)}
fig.tight_layout(); fig.savefig(OUT / "fig_v3_matrices_confusion.png", dpi=200); plt.show()
display(pd.DataFrame(filas_m).T.round(3).rename_axis("cuencas vistas, todas juntas"))"""),
    ("md", "### 5c. Sesgo por nivel de caudal y residuos (Prácticas 1 y 4)"),
    ("code", r"""CORTES = [0, .1, .25, .5, .75, .9, .95, .99, 1.0]; ETIQ = ["0–10 %", "10–25", "25–50", "50–75", "75–90", "90–95", "95–99", "99–100 %"]
def sesgo_nivel(pred, a):
    col = []
    for g, d in pred.groupby("gauge_id"):
        c = pd.cut(d.q.rank(pct=True, method="first"), CORTES, include_lowest=True, labels=False); t = d.assign(c=c).groupby("c").agg(o=("q", "sum"), e=(a, "sum")); col.append((t.e / t.o).rename(g))
    return pd.concat(col, axis=1).median(axis=1)
sn = pd.DataFrame({a: sesgo_nivel(ct, a) for a in MOD + ["LSTM (v1)"]}); sn.index = ETIQ
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for a in sn.columns: ax[0].plot(ETIQ, sn[a], marker="o", color=COLOR[a], label=a)
ax[0].axhline(1, color="#555", lw=.8); ax[0].set(ylabel="estimado / observado (mediana entre cuencas)", title="Sesgo por nivel de caudal"); ax[0].legend(fontsize=7); ax[0].tick_params(axis="x", rotation=30)
m_ = ct.sample(150_000, random_state=1); res = (m_["v3 ajustado"] - m_.q).to_numpy()
ax[1].hexbin(m_["v3 ajustado"].clip(lower=0, upper=40), np.clip(res, -30, 30), gridsize=55, bins="log", cmap="viridis", mincnt=1); ax[1].axhline(0, color="#d62728", lw=1); ax[1].set(xlabel="estimado [mm/día]", ylabel="residuo", title="Residuos contra predichos (v3 ajustado)")
(osm, osr), (pend, orig, r) = stats.probplot(res, dist="norm"); ax[2].scatter(osm[::50], osr[::50], s=4, alpha=.5, color="#2a78d6"); ax[2].plot(osm, pend * osm + orig, color="#d62728", lw=1)
ax[2].set(xlabel="cuantiles de una normal", ylabel="cuantiles de los residuos", title="Gráfico Q-Q de los residuos", ylim=(-15, 15))
fig.tight_layout(); fig.savefig(OUT / "fig_v3_sesgo_residuos.png", dpi=200); plt.show(); display(sn.round(3).rename_axis("estimado / observado por tramo del caudal"))
print(f"v3 ajustado: residuo medio {res.mean():.3f} mm/día, mediano {np.median(res):.3f}; asimetría {stats.skew(res):.2f}; el {100 * (np.abs(res) > 3 * res.std()).mean():.1f} % de los residuos pasa de 3 desviaciones")"""),
    ("md", r"""**Lectura.** Los gráficos coinciden con las tablas: el v3 es, en lo esencial, otro modelo que reproduce el régimen y aplana los extremos.

- **Distribución del NSE.** En cuencas sin estación, el v3 global es el que más cuencas pasa de 0,50 (46 contra 40 del Gradient boosting), aunque su mediana es menor; las curvas de los modelos no lineales casi se superponen.
- **Matrices de confusión.** El v3 ajustado detecta el 17,4 % de las crecientes con una precisión de 0,515 (Gradient boosting: 17,8 % y 0,476) y el mismo F1 (0,260). En las cuatro categorías de caudal tiene la mejor exactitud (0,601) y el mejor kappa (0,370, contra 0,353), por poco.
- **Sesgo por nivel de caudal.** Sigue sobrestimando lo bajo (1,56 veces lo observado en el 10 % más bajo; Gradient boosting, 1,65) y subestimando lo alto (0,47 de lo observado en el 1 % más alto; Gradient boosting, 0,48).
- **Residuos.** Residuo medio de −0,27 mm/día, asimetría de −10,5 y el 1,4 % de los residuos más allá de 3 desviaciones: colas pesadas, como en los demás modelos."""),

    ("md", r"""## 6. Qué cambia de la v1 a la v3

| Versión | Qué se hizo | P1: NSE / KGE (meta 0,70) | P2: NSE (meta 0,50) |
|---|---|---|---|
| **v1**, Gradient boosting | Datos tal como salen de la preparación; protocolo del ítem 9 | 0,373 / 0,499 | 0,207 |
| **v1**, LSTM de Keras (CPU) | 10 épocas, 4 configuraciones | 0,349 / 0,500 | 0,174 |
| **v2**, Gradient boosting con pesos por cuenca | Ocho cambios de objetivo, variables, pesos, capacidad y región; ninguno mueve el resultado | 0,374 / 0,503 | 0,216 |
| **v3**, LSTM global (GPU) | Preentrenado con todas las cuencas, 30 épocas | 0,370 / 0,494 | 0,177 |
| **v3**, LSTM ajustado por región (GPU) | Más un ajuste fino por región | **0,382 / 0,518** | 0,170 |

**Conclusión.** Ninguna versión cumple las metas absolutas. Para cuencas con estación, el v3 ajustado es el mejor por una centésima de NSE; para cuencas sin estación, que es el caso del producto, los modelos de árboles (v1 y v2) siguen siendo los mejores, y el preentrenamiento y el ajuste fino por región no cambian eso. Cuatro intentos distintos (cambiar los datos de entrada de los árboles, redes más largas en GPU, preentrenamiento global y ajuste por región) llegan al mismo techo de 0,35 a 0,38 en cuencas con estación y de 0,17 a 0,22 en las que no tienen, lo que apunta a que el límite está en la información de entrada (la lluvia satelital y las cuencas con caudal intervenido), no en el modelo.

Archivos de la v3: `salidas/modelos_v3/`. Código: `codigo/modelado_v3.py` (entrenamiento, GPU) y `codigo/lstm_torch.py` (el LSTM en PyTorch)."""),
]


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if t == "md" else nbf.v4.new_code_cell(s) for t, s in CELDAS]
    nb.metadata = {"kernelspec": {"display_name": "Proyecto (CAMELS-COL)", "language": "python", "name": "proyecto"}, "language_info": {"name": "python"}}
    nbf.write(nb, DESTINO)
    print(f"Escrito {DESTINO.relative_to(BASE)} ({len(nb.cells)} celdas)")


if __name__ == "__main__":
    main()
