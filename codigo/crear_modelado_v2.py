"""Genera notebooks/modelado_v2.ipynb (ítem 10, versión 2: ajustes de variables y de objetivo sobre la v1).

Uso (desde la raíz del repositorio): primero la v1 (python codigo/modelado.py), después este script y por último
jupyter nbconvert --to notebook --execute notebooks/modelado_v2.ipynb --inplace. El notebook entrena (unos 40 minutos)
y guarda en salidas/modelos_v2/; una segunda ejecución solo lee lo guardado.
"""
from pathlib import Path

import nbformat as nbf

BASE = Path(__file__).resolve().parent.parent
DESTINO = BASE / "notebooks/modelado_v2.ipynb"

CELDAS = [
    ("md", r"""# Modelo v2: ajuste de variables y del objetivo (ítem 10)

La **v1** (`modelado.ipynb`) usa los datos tal como salen de la preparación y deja las metas de P1 y P2 lejos: NSE mediano de 0,37 en cuencas con estación y 0,21 en cuencas sin estación frente a metas de 0,70 y 0,50. Sus diagnósticos cualitativos apuntan a dos causas: el modelo **recorta los picos** (el error cuadrático sobre $q$ lo empuja al centro) y **casi no usa la lluvia del día**.

La **v2** ataca solo esas dos causas y deja todo lo demás igual para que la comparación sea limpia:

| Se mantiene (como en la v1) | Se cambia |
|---|---|
| 248 cuencas, mismas filas, mismos folds del ítem 9 | transformación del objetivo ($\sqrt{q}$ o $\log(1+q)$) |
| algoritmo y rejilla de hiperparámetros de la v1 (gradient boosting) | cinco variables de lluvia reciente |
| criterio: mediana del NSE por cuenca; la prueba se usa una sola vez | quitar la ETP |

Las variantes se comparan en **validación espacial** (cuencas no vistas), con la misma muestra de entrenamiento de la búsqueda de la v1. La ganadora se reentrena con entrenamiento + validación y se evalúa **una sola vez** en prueba. Luego se compara con la v1 con el mismo bootstrap pareado de P3.

Sin caudal rezagado como entrada, igual que en la v1: el producto debe servir donde no hay estación.

Se prueban **ocho cambios**, uno a la vez: el objetivo en √q o en log(1+q), cinco variables de lluvia reciente, quitar la ETP, pesos por cuenca (1/varianza o 1/desviación), más capacidad (1.000 iteraciones con tasa de 0,03) y un modelo independiente por región. Si dos o más superan a la base por más de 0,002, se combinan en una segunda ronda."""),
    ("md", "## 0. Configuración del entorno"),
    ("code", r"""import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

pd.set_option("display.max_columns", None)
sns.set_theme(style="whitegrid")
RAIZ = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(RAIZ / "codigo"))
import modelado as mo
import modelado_v2 as m2
import preparar_datos as pdat
import validacion as val

OUT = m2.SALIDA; OUT.mkdir(parents=True, exist_ok=True)
assert (mo.SALIDA / "eleccion.json").exists(), "Falta la v1: ejecute `python codigo/modelado.py`"
ORDEN = ["Magdalena-Cauca", "Orinoco", "Caribe", "Pacífico", "Amazonas"]
v1 = json.load(open(mo.SALIDA / "eleccion.json"))
PARAMS = v1["parametros"][m2.ALGORITMO]

est, X, col_num, col_cat = mo.preparar()
n_filas = len(X)
X = m2.agregar_extra(X)
region = est.region
folds, fold9 = mo.folds_p6(est)
grupo = pd.read_csv(mo.FOLDS, dtype={"gauge_id": str}).set_index("gauge_id").grupo
print(f"{len(est)} cuencas, {n_filas:,} filas (las mismas de la v1); hiperparámetros de la v1: {PARAMS}")
print("valores faltantes en las variables nuevas:", int(X[m2.EXTRA].isna().sum().sum()))"""),

    ("md", r"""## 1. Variables nuevas
La v1 ve la lluvia del día y acumulados de 3, 7, 30 y 90 días. Los acumulados suavizan los aguaceros: dos tormentas de 60 mm en un día o repartidas en tres días dan casi el mismo `P3`. Las cinco variables de la v2 describen lo que ocurrió justo antes:

| Variable | Qué es | Para qué |
|---|---|---|
| `P_dia_ant`, `P_2dias_ant` | lluvia de ayer y de antier, por separado | respuesta rápida de cuencas pequeñas (retraso de uno o dos días) |
| `Pmax3` | mayor lluvia diaria de los últimos 3 días | distingue un aguacero de una lluvia repartida |
| `P14` | lluvia acumulada de 14 días | humedad de corto plazo; la v1 salta de 7 a 30 días |
| `API95` | índice de precipitación antecedente, $API_t = P_t + 0{,}95\,API_{t-1}$ | humedad con decaimiento, en vez de la ventana rectangular |

No usan caudal observado ni días futuros, y las filas son las mismas de la v1 (una fila ya exigía 90 días de lluvia completos)."""),
    ("code", r"""mu = X.sample(300_000, random_state=0)
cor = mu[["q", "P", "P3", "P7", "P30", "P90", *m2.EXTRA]].corr(method="spearman").q.drop("q")
display(cor.round(3).to_frame("Spearman con q").T)
fig, ax = plt.subplots(figsize=(7, 3))
cor.plot.bar(ax=ax, color=["#2a78d6" if c in m2.EXTRA else "#888" for c in cor.index]); ax.set(ylabel="Spearman con q", title="Variables de la v1 (gris) y nuevas (azul)")
fig.tight_layout(); fig.savefig(OUT / "fig_correlacion_variables.png", dpi=200); plt.show()"""),

    ("md", r"""## 2. Qué cambio ayuda: validación espacial
Cada variante se entrena con las cuencas de 4 folds y se evalúa en el periodo de validación de las cuencas del fold que queda fuera (el mismo paso 2 de la v1). Primera ronda: un cambio a la vez. Segunda ronda: la mejor transformación combinada con las variables nuevas."""),
    ("code", r"""def ronda(variantes, ruta):
    # evalúa solo las variantes que no están guardadas, para no repetir lo ya calculado
    previo = pd.read_csv(ruta, index_col=0) if ruta.exists() else None
    faltan = {n: v for n, v in variantes.items() if previo is None or n not in previo.index}
    filas = []
    for nombre, v in faltan.items():
        met = m2.evaluar(X, v, PARAMS, fold9, col_num, col_cat)
        filas.append({"variante": nombre, "NSE mediano espacial": met.NSE.median(), "KGE mediano espacial": met.KGE.median(),
                      "cuencas con NSE > 0": int((met.NSE > 0).sum()), "t": v["t"], "extra": v["extra"],
                      "quitar": "+".join(v["quitar"]), "peso": v.get("peso", 0), "variante_json": json.dumps(v, ensure_ascii=False)})
        print(f"  {nombre}: NSE mediano {met.NSE.median():.3f}", flush=True)
    if filas:
        nuevo = pd.DataFrame(filas).set_index("variante")
        previo = nuevo if previo is None else pd.concat([previo, nuevo])
        previo.to_csv(ruta)
    return previo.loc[list(variantes)]

abl1 = ronda(m2.VARIANTES, OUT / "ablacion_ronda1.csv")
display(abl1.drop(columns=["t", "extra", "quitar", "peso", "variante_json"], errors="ignore").round(3))"""),
    ("code", r"""comb = m2.combinadas(abl1)
abl2 = ronda(comb, OUT / "ablacion_ronda2.csv") if comb else pd.DataFrame()
abl = pd.concat([abl1, abl2])
display(abl.drop(columns=["t", "extra", "quitar", "peso", "variante_json"], errors="ignore").round(3))
if not comb:
    print("Sin segunda ronda: menos de dos cambios superaron a la base.")
fig, ax = plt.subplots(figsize=(8, 3.2))
abl["NSE mediano espacial"].plot.barh(ax=ax, color=["#888"] + ["#2a78d6"] * (len(abl) - 1)); ax.invert_yaxis()
ax.set(xlabel="NSE mediano espacial (validación)", ylabel=""); fig.tight_layout(); fig.savefig(OUT / "fig_ablacion.png", dpi=200); plt.show()

MEJOR = abl["NSE mediano espacial"].idxmax()
if MEJOR in m2.VARIANTES:
    variante = m2.VARIANTES[MEJOR]
else:
    variante = json.loads(abl.loc[MEJOR, "variante_json"])
json.dump({"variante": MEJOR, **variante, "parametros": PARAMS}, open(OUT / "eleccion_v2.json", "w"), ensure_ascii=False, indent=2)
print(f"Ganadora: {MEJOR}  {variante}")"""),
    ("md", r"""**Lectura.** Ninguno de los cambios supera de forma útil a la base (NSE mediano espacial de validación de 0,289).

- **Empeoran:** transformar el objetivo (√q 0,275; log(1+q) 0,272), que era justo lo que sugería la v1 para no recortar los picos: el NSE pesa los caudales altos, y el error en logaritmo deja de pesarlos. También empeoran más capacidad (0,282), porque el modelo no estaba limitado por tamaño, y un modelo por región (0,254), porque cada región tiene pocas cuencas (de 11 a 136) y por separado aprende menos que uno solo.
- **No cambian nada:** quitar la ETP (0,283) y agregar la lluvia reciente (0,286). La información de esas cinco variables ya estaba en los acumulados de 3 a 90 días.
- **Pesos por cuenca:** quedan apenas arriba (0,2903 contra 0,2893, una milésima), por debajo del margen de 0,002 fijado para combinar cambios; por eso no hay segunda ronda. Gana por el criterio (el mayor NSE), pero la ventaja está dentro del ruido: las semillas de los folds mueven el NSE espacial en 0,02 (de 0,199 a 0,216 en la v2)."""),

    ("md", r"""## 3. Evaluación en prueba (una sola vez)
Con la variante congelada se reentrena con entrenamiento + validación. Se compara contra el gradient boosting de la v1 en **los mismos días y cuencas**, con las mismas métricas, el mismo bootstrap pareado (P3) y los mismos KPI."""),
    ("code", r"""pt2 = m2.prediccion_temporal(X, variante, PARAMS, col_num, col_cat)
pe2 = {s: m2.prediccion_espacial(X, variante, PARAMS, col_num, col_cat, f, s) for s, f in folds.items()}
S0 = v1["semillas_p6"][0]
pt1 = mo.leer_predicciones("prediccion_prueba_temporal.csv.gz")
pe1 = mo.leer_predicciones(f"prediccion_prueba_espacial_s{S0}.csv.gz")
unir = lambda a, b: a[["gauge_id", "Fecha", "q", m2.ALGORITMO]].rename(columns={m2.ALGORITMO: "v1"}).merge(b[["gauge_id", "Fecha", "v2"]], on=["gauge_id", "Fecha"])
ct, ce = unir(pt1, pt2), unir(pe1, pe2[S0])
print(f"días de prueba comparados: {len(ct):,} (cuencas vistas), {len(ce):,} (no vistas); cuencas: {ct.gauge_id.nunique()}")
mt, me = mo.metricas(ct, ["v1", "v2"]), mo.metricas(ce, ["v1", "v2"])
reg = lambda m: pd.concat({a: val.resumir(m.loc[a], region) for a in ["v1", "v2"]}, axis=1).loc[ORDEN + ["Nacional"]]
print("P1: cuencas con estación"); display(reg(mt).round(3))
print("P2: cuencas sin estación"); display(reg(me).round(3))
sem = pd.Series({s: pdat.metricas_por_cuenca(p.gauge_id, p.q, p.v2).NSE.median() for s, p in pe2.items()}, name="NSE mediano espacial v2")
display(sem.rename_axis("semilla de los folds").round(3).to_frame())"""),
    ("md", "### 3a. ¿La v2 mejora a la v1? (P3: el intervalo del 95 % excluye 0 y la mejora mediana es ≥ 0,10)"),
    ("code", r"""p3 = pd.DataFrame([val.bootstrap_pareado(m_.loc["v2"].NSE, m_.loc["v1"].NSE, grupo).rename(e)
                   for e, m_ in (("P1: cuencas vistas", mt), ("P2: cuencas no vistas", me))])
display(p3.round(3))
ic = {e: val.resumir_ic(m_.loc[v], region, grupo).loc[ORDEN + ["Nacional"]] for e, m_ in (("P1", mt), ("P2", me)) for v in ["v2"]}
display(pd.concat(ic, axis=1).round(3).rename_axis("NSE mediano v2, IC 95 %"))
p3.to_csv(OUT / "p3_v2_contra_v1.csv")"""),
    ("md", "### 3b. KPI: v1 y v2"),
    ("code", r"""umbral = mo.umbral_creciente(X)
def kpis(nombre, m_t, m_e, c_t, c_e):
    cr, ev = mo.crecientes(c_t, nombre, umbral), mo.evm_documento(c_e, nombre)
    return {"P1: NSE mediano (meta ≥ 0,70)": m_t.loc[nombre].NSE.median(), "P1: KGE mediano (meta ≥ 0,70)": m_t.loc[nombre].KGE.median(),
            "P2: NSE mediano, no vistas (meta ≥ 0,50)": m_e.loc[nombre].NSE.median(),
            "KPI 1: % de cuencas no vistas con EVM ≤ 15 % (meta ≥ 70 %)": 100 * (ev <= .15).mean(),
            "KPI 2: recall mediano de crecientes (meta ≥ 0,70)": cr.recall.median(), "KPI 2: precisión mediana (meta ≥ 0,50)": cr.precision.median()}
kp = pd.DataFrame({n: kpis(n, mt, me, ct, ce) for n in ["v1", "v2"]})
metas = {"P1: NSE mediano (meta ≥ 0,70)": .7, "P1: KGE mediano (meta ≥ 0,70)": .7, "P2: NSE mediano, no vistas (meta ≥ 0,50)": .5,
         "KPI 1: % de cuencas no vistas con EVM ≤ 15 % (meta ≥ 70 %)": 70, "KPI 2: recall mediano de crecientes (meta ≥ 0,70)": .7,
         "KPI 2: precisión mediana (meta ≥ 0,50)": .5}
for n in ["v1", "v2"]:
    kp[f"¿{n} cumple?"] = [("sí" if kp.loc[k, n] >= metas[k] else "no") for k in kp.index]
display(kp[["v1", "¿v1 cumple?", "v2", "¿v2 cumple?"]].round(3))
kp.to_csv(OUT / "kpis_v1_v2.csv")"""),
    ("md", "### 3c. Picos y estiajes: curvas de duración"),
    ("code", r"""def curva(pred, col):
    q = [.99, .95, .5, .05]
    r = [np.quantile(d[col], q) / np.where(np.quantile(d.q, q) > 0, np.quantile(d.q, q), np.nan) for _, d in pred.groupby("gauge_id")]
    return pd.DataFrame(r, columns=["Q1 (crecientes)", "Q5", "Q50 (mediana)", "Q95 (estiaje)"]).median()
cd = pd.DataFrame({n: curva(ct, n) for n in ["v1", "v2"]}).rename_axis("cociente estimado / observado (mediana entre cuencas)")
display(cd.round(3))
print("% de días con caudal estimado negativo:", {n: round(100 * (ct[n] < 0).mean(), 2) for n in ["v1", "v2"]})"""),
    ("md", r"""### 3d. Distribución del NSE y cambio cuenca por cuenca
Las curvas acumuladas muestran todas las cuencas y no solo la mediana; el segundo gráfico pone cada cuenca con su NSE de la v1 en el eje horizontal y el de la v2 en el vertical: sobre la diagonal mejoró, debajo empeoró."""),
    ("code", r"""fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for a_, m_, tt, meta in ((ax[0], mt, "P1: cuencas vistas", .7), (ax[1], me, "P2: cuencas no vistas", .5)):
    for n, c in (("v1", "#8b9099"), ("v2", "#2a78d6")):
        v = np.sort(m_.loc[n].NSE.dropna().clip(-1, 1)); a_.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=c, label=f"{n} (mediana {np.median(m_.loc[n].NSE.dropna()):.3f})")
    a_.axvline(meta, color="#555", ls=":"); a_.set(xlim=(-1, 1), xlabel="NSE por cuenca (recortado a −1)", title=tt); a_.legend(fontsize=8, loc="upper left")
ax[0].set_ylabel("fracción de cuencas con NSE ≤ x")
for r_ in ORDEN:
    ids = region[region == r_].index; ax[2].scatter(me.loc["v1"].NSE.reindex(ids).clip(-1, 1), me.loc["v2"].NSE.reindex(ids).clip(-1, 1), s=14, alpha=.7, label=r_)
ax[2].plot([-1, 1], [-1, 1], color="#555", lw=.8); ax[2].set(xlabel="NSE v1 (cuencas no vistas)", ylabel="NSE v2", title="Cambio por cuenca", xlim=(-1, 1), ylim=(-1, 1)); ax[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "fig_v2_ecdf_cambio.png", dpi=200); plt.show()
d_ = (me.loc["v2"].NSE - me.loc["v1"].NSE).dropna()
print(f"cuencas no vistas: v2 mejora en {int((d_ > 0).sum())} y empeora en {int((d_ < 0).sum())}; cambio mediano {d_.median():.4f}; ya sin cambio (|Δ| < 0,001): {int((d_.abs() < .001).sum())}")"""),
    ("md", "### 3e. Por región y matrices de confusión (Prácticas 1 y 2)"),
    ("code", r"""from sklearn.metrics import cohen_kappa_score, confusion_matrix
dd = pd.concat({"P1: cuencas vistas": mt, "P2: cuencas no vistas": me}, names=["ev", "alg", "gauge_id"]).reset_index(); dd["region"] = dd.gauge_id.map(region)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for a_, (tt, gg) in zip(ax, dd.groupby("ev")):
    sns.boxplot(data=gg, x="region", y="NSE", hue="alg", order=ORDEN, hue_order=["v1", "v2"], palette={"v1": "#8b9099", "v2": "#2a78d6"}, showfliers=False, ax=a_)
    a_.axhline(0, color="#555", lw=.6); a_.set(ylim=(-1, 1), title=tt, xlabel=""); a_.tick_params(axis="x", rotation=20)
ax[1].get_legend().remove(); fig.tight_layout(); fig.savefig(OUT / "fig_v2_region.png", dpi=200); plt.show()
display(dd.groupby(["ev", "region", "alg"]).NSE.median().unstack().loc[:, ["v1", "v2"]].round(3).rename_axis(index=["evaluación", "región"]))

d0 = ct.join(umbral, on="gauge_id"); obs_c = (d0.q > d0.umbral).to_numpy()
qt = X[X.particion == "entrenamiento"].groupby("gauge_id").q.quantile([.25, .75, .95]).unstack(); qt.columns = ["q25", "q75", "q95"]; d1 = ct.join(qt, on="gauge_id")
cat = lambda s_: ((s_ > d1.q25).astype(int) + (s_ > d1.q75).astype(int) + (s_ > d1.q95).astype(int)).to_numpy()
NOMBRES = ["estiaje", "normal", "alto", "creciente"]; c_obs = cat(d1.q)
fig, ax = plt.subplots(2, 2, figsize=(9, 7.4)); filas_m = {}
for j, n in enumerate(["v1", "v2"]):
    est_c = (d0[n] > d0.umbral).to_numpy(); cm = confusion_matrix(obs_c, est_c); pc = cm / cm.sum(1, keepdims=True)
    sns.heatmap(pc, annot=np.array([[f"{100 * pc[a, b]:.0f} %\n{cm[a, b]:,}".replace(",", ".") for b in range(2)] for a in range(2)]), fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax[0, j],
                xticklabels=["sin alerta", "alerta"], yticklabels=["sin creciente", "creciente"], linewidths=1); ax[0, j].set(title=f"{n}: alertas de creciente", xlabel="estimado", ylabel="observado")
    c_est = cat(d1[n]); cm4 = confusion_matrix(c_obs, c_est, labels=range(4)); p4 = cm4 / cm4.sum(1, keepdims=True)
    sns.heatmap(p4, annot=np.array([[f"{100 * p4[a, b]:.0f} %" for b in range(4)] for a in range(4)]), fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax[1, j], xticklabels=NOMBRES, yticklabels=NOMBRES, linewidths=1)
    ax[1, j].set(title=f"{n}: cuatro categorías de caudal", xlabel="estimado", ylabel="observado"); ax[1, j].tick_params(axis="x", rotation=30)
    filas_m[n] = {"recall de crecientes": cm[1, 1] / cm[1].sum(), "precisión": cm[1, 1] / cm[:, 1].sum(), "falsas alarmas (% sin creciente)": 100 * cm[0, 1] / cm[0].sum(),
                  "exactitud 4 categorías": float((c_obs == c_est).mean()), "kappa de Cohen": cohen_kappa_score(c_obs, c_est)}
fig.tight_layout(); fig.savefig(OUT / "fig_v2_matrices_confusion.png", dpi=200); plt.show()
display(pd.DataFrame(filas_m).T.round(3).rename_axis("cuencas vistas, todas juntas"))"""),
    ("md", r"""**Lectura.** La v2 es, en la práctica, la v1. Con los pesos por cuenca el NSE mediano pasa de 0,373 a 0,374 en cuencas con estación y de 0,207 a 0,216 en cuencas sin estación. La mejora mediana por cuenca es de 0,006 en los dos casos (IC 95 %: 0,002 a 0,009 en vistas, que excluye 0; −0,002 a 0,013 en no vistas, que incluye 0), unas 17 veces menos que el 0,10 que exige P3. En no vistas mejora 138 cuencas y empeora 110.

- **Las metas no cambian de lado.** KPI 1: 2,0 % de las cuencas no vistas con error de volumen de 15 % o menos (la v1, 2,8 %); recall de crecientes 0,159 (la v1, 0,166).
- **Los gráficos cuentan lo mismo.** Las curvas de duración son casi idénticas (las crecientes salen en 0,73 de lo observado y los estiajes en 1,30 veces), y las matrices de confusión difieren en décimas (recall 0,178 a 0,172; precisión 0,476 a 0,498; kappa 0,353 a 0,359).
- **Por región.** El Amazonas sube (0,43 a 0,51 en vistas, 0,13 a 0,22 en no vistas), pero con 11 cuencas y un intervalo amplio (0,03 a 0,76 en no vistas), así que no es una mejora que se pueda afirmar. El Orinoco baja un poco en no vistas (0,529 a 0,515).
- **Conclusión.** Cambiar el objetivo, las variables, la capacidad o los pesos del Gradient boosting no mueve el resultado. Junto con lo que pasó con el LSTM, que tampoco superó a los árboles, la evidencia apunta a que el límite está en los datos de entrada (la lluvia satelital y las cuencas con caudal intervenido) y no en el modelo."""),

    ("md", r"""## 4. Hacia la v3: modelo preentrenado y ajuste fino
La v3 (ver `modelado_v3.ipynb`) prueba otra idea: no entrenar desde cero, sino partir de un modelo ya entrenado con muchas cuencas y **ajustarlo** con las de Colombia, con la regionalización por transferencia que se usa en la literatura. Se evalúa con el mismo protocolo (mismos folds, prueba una sola vez), así que v1, v2 y v3 se pueden comparar con el mismo bootstrap pareado.

Archivos de la v2: `salidas/modelos_v2/`."""),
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
