"""v2 del modelo de caudal diario (ítem 10): cambios en las variables y en el objetivo para mejorar la v1.

La v1 (`modelado.py`) deja el protocolo del ítem 9 fijo. La v2 mantiene ese protocolo (mismas cuencas, mismos folds,
mismo criterio: mediana del NSE por cuenca) y solo cambia lo que entra al modelo:
  - transformación del objetivo (raíz o logaritmo de q): el error cuadrático sobre q empuja las predicciones hacia el
    centro y recorta los picos
  - variables de lluvia reciente (lluvia de los dos días anteriores, máximo de 3 días, 14 días y un índice de
    precipitación antecedente): la v1 casi no usa la lluvia del día y solo ve acumulados
  - sin la ETP, que casi no se relaciona con el caudal
  - más capacidad: más iteraciones con tasa de aprendizaje menor (la búsqueda de la v1 mostró que los hiperparámetros
    movían el NSE menos de 0,02, pero solo dentro de la rejilla de la v1)
  - un modelo por región: el régimen hidrológico cambia mucho entre regiones (el Orinoco ya llega a 0,5 sin estación)
  - pesos por cuenca en el entrenamiento: el error de todas las filas lo dominan las cuencas húmedas y la meta es el NSE
    mediano por cuenca, que divide el error entre la varianza de cada una; cada fila pesa 1/varianza (o 1/desviación)
    del caudal de su cuenca en el periodo de entrenamiento, así que no usa caudal de la cuenca evaluada

Las variantes se comparan en validación espacial (un solo algoritmo, el de la v1, con sus hiperparámetros); la
ganadora se evalúa una sola vez en prueba. Uso: notebooks/modelado_v2.ipynb. Salida: salidas/modelos_v2/.
"""
import time

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor

import modelado as mo
import preparar_datos as pdat
import validacion as val

SALIDA = mo.BASE / "salidas/modelos_v2"
ALGORITMO = "Gradient boosting"
EXTRA = ["P_dia_ant", "P_2dias_ant", "Pmax3", "P14", "API95"]
TRANSFORMACIONES = {"q": None, "raíz de q": (np.sqrt, np.square), "log(1+q)": (np.log1p, np.expm1)}

VARIANTES = {
    "v1: variables de la v1, objetivo q": {"t": "q", "extra": False, "quitar": []},
    "objetivo raíz de q": {"t": "raíz de q", "extra": False, "quitar": []},
    "objetivo log(1+q)": {"t": "log(1+q)", "extra": False, "quitar": []},
    "+ lluvia reciente": {"t": "q", "extra": True, "quitar": []},
    "sin ETP ni ETP30": {"t": "q", "extra": False, "quitar": ["ETP", "ETP30"]},
    "pesos 1/varianza por cuenca": {"t": "q", "extra": False, "quitar": [], "peso": 2},
    "pesos 1/desviación por cuenca": {"t": "q", "extra": False, "quitar": [], "peso": 1},
    "más capacidad (1.000 iteraciones, tasa 0,03)": {"t": "q", "extra": False, "quitar": [], "params": {"max_iter": 1000, "learning_rate": 0.03}},
    "un modelo por región": {"t": "q", "extra": False, "quitar": [], "region": True},
}


# ---------------------------------------------------------------- variables nuevas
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


# ---------------------------------------------------------------- pesos por cuenca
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


# ---------------------------------------------------------------- modelo y evaluación
def columnas(variante, col_num, col_cat):
    num = [c for c in col_num + (EXTRA if variante["extra"] else []) if c not in variante["quitar"]]
    return num, col_cat


class PorRegion(BaseEstimator, RegressorMixin):
    """Un modelo independiente por región: se entrena con las filas de cada región y se predice con el de su región."""

    def __init__(self, base, columna="region"):
        self.base, self.columna = base, columna

    def fit(self, X, y):
        y = np.asarray(y)
        self.modelos_ = {}
        for r in X[self.columna].unique():
            idx = (X[self.columna] == r).to_numpy()
            self.modelos_[r] = clone(self.base).fit(X[idx], y[idx])
        return self

    def predict(self, X):
        out = np.zeros(len(X))
        for r in X[self.columna].unique():
            idx = (X[self.columna] == r).to_numpy()
            m = self.modelos_.get(r) or next(iter(self.modelos_.values()))      # región sin cuencas de entrenamiento: la primera
            out[idx] = m.predict(X[idx])
        return out


def modelo(variante, params, col_num, col_cat):
    num, cat = columnas(variante, col_num, col_cat)
    m = mo.tuberia(mo.configurar(ALGORITMO, {**params, **variante.get("params", {})}), num, cat)
    if variante.get("region"):
        m = PorRegion(m)
    if variante["t"] == "q":
        return m
    f, g = TRANSFORMACIONES[variante["t"]]
    return TransformedTargetRegressor(regressor=m, func=f, inverse_func=g)


def evaluar(X, variante, params, fold, col_num, col_cat):
    """Validación cruzada espacial en el periodo de validación, con la muestra de búsqueda de la v1 (hasta 2.000 días por
    cuenca de entrenamiento), igual que el paso 2 de la v1. Devuelve las métricas por cuenca."""
    num, cat = columnas(variante, col_num, col_cat)
    sub = X[X.busqueda | (X.particion != "entrenamiento")]
    trozos = []
    for f in sorted(fold.unique()):
        fuera = fold.index[fold == f]
        tr = sub[~sub.gauge_id.isin(fuera) & (sub.particion == "entrenamiento")]
        ev = sub[sub.gauge_id.isin(fuera) & (sub.particion == "validacion")]
        m = ajustar(modelo(variante, params, col_num, col_cat), tr, num + cat, variante)
        trozos.append(pdat.metricas_por_cuenca(ev.gauge_id, ev.q, m.predict(ev[num + cat])).assign(fold=f))
    return pd.concat(trozos)


def combinadas(abl, margen=0.002):
    """Segunda ronda: se combinan todos los cambios que superaron a la base por más de `margen` de NSE mediano. Si menos de
    dos la superaron, no hay segunda ronda y gana el mejor de la primera (la v1 si ninguno la superó)."""
    base = abl.iloc[0]["NSE mediano espacial"]
    mejoran = [n for n in abl.index[1:] if abl.loc[n, "NSE mediano espacial"] > base + margen]
    if len(mejoran) < 2:
        return {}
    v = {"t": "q", "extra": False, "quitar": []}
    for n in mejoran:
        c = VARIANTES[n]
        v["t"] = c["t"] if c["t"] != "q" else v["t"]
        v["extra"] = v["extra"] or c["extra"]
        v["quitar"] = sorted(set(v["quitar"]) | set(c["quitar"]))
        v["peso"] = max(v.get("peso", 0), c.get("peso", 0))
        v["params"] = {**v.get("params", {}), **c.get("params", {})}
        v["region"] = v.get("region", False) or c.get("region", False)
    return {" + ".join(mejoran): v}


# ---------------------------------------------------------------- prueba (una sola vez)
def prediccion_temporal(X, variante, params, col_num, col_cat):
    """Cuencas vistas: entrena con entrenamiento + validación y predice la prueba."""
    ruta = SALIDA / "prediccion_prueba_temporal.csv.gz"
    if ruta.exists():
        return pd.read_csv(ruta, dtype={"gauge_id": str}, parse_dates=["Fecha"])
    num, cat = columnas(variante, col_num, col_cat)
    tr, te = X[X.particion != "prueba"], X[X.particion == "prueba"]
    t0 = time.time()
    m = ajustar(modelo(variante, params, col_num, col_cat), tr, num + cat, variante)
    p = te[["gauge_id", "Fecha", "q"]].assign(v2=m.predict(te[num + cat]).astype("float32"))
    print(f"temporal: {time.time() - t0:.0f} s", flush=True)
    p.to_csv(ruta, index=False)
    return p


def prediccion_espacial(X, variante, params, col_num, col_cat, fold, semilla):
    """Cuencas no vistas: para cada fold entrena con las cuencas de los demás (entrenamiento + validación)."""
    ruta = SALIDA / f"prediccion_prueba_espacial_s{semilla}.csv.gz"
    if ruta.exists():
        return pd.read_csv(ruta, dtype={"gauge_id": str}, parse_dates=["Fecha"])
    num, cat = columnas(variante, col_num, col_cat)
    trozos = []
    for f in sorted(fold.unique()):
        fuera = fold.index[fold == f]
        tr = X[(X.particion != "prueba") & ~X.gauge_id.isin(fuera)]
        te = X[(X.particion == "prueba") & X.gauge_id.isin(fuera)]
        m = ajustar(modelo(variante, params, col_num, col_cat), tr, num + cat, variante)
        trozos.append(te[["gauge_id", "Fecha", "q"]].assign(v2=m.predict(te[num + cat]).astype("float32"), fold=f))
        print(f"espacial semilla {semilla} fold {f}", flush=True)
    p = pd.concat(trozos)
    p.to_csv(ruta, index=False)
    return p
