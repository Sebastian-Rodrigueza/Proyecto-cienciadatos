"""LSTM regional para el caudal diario (ítem 10): cuarto algoritmo de la v1, con el mismo protocolo del ítem 9.

Entrada de cada muestra: los últimos 365 días de lluvia, temperaturas, ETP y estacionalidad de la cuenca (9 canales, uno
marca el dato faltante) y sus atributos estáticos (los de la preparación, más la región). Salida: caudal específico q del
último día, en mm/día. No usa caudal observado como entrada, igual que los modelos de árboles: debe servir donde no hay
estación. Las filas de evaluación son las mismas que en `modelado.py`, así que los resultados se comparan día a día.

Protocolo (el de `modelado.py`):
  1. hiperparámetros (unidades ∈ {64, 128}, dropout ∈ {0,2; 0,4}): entrenamiento -> validación, mediana del NSE por cuenca
  2. selección: validación cruzada espacial en el periodo de validación (folds del ítem 9)
  3. prueba, una sola vez: entrenamiento + validación -> prueba, en cuencas vistas y en no vistas (semilla de folds 4)
La pérdida pesa cada cuenca por 1/(desviación + 0,1)^2, la de NSE* de Kratzert et al. (2019), para que la optimización se
parezca a la métrica por cuenca.

Uso (desde la raíz del repositorio): python codigo/lstm.py   (unas 2-3 horas en CPU; cada paso guarda su resultado en
salidas/modelos/ y no se repite si ya existe). Los resultados los presenta notebooks/modelado.ipynb.
"""
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
from tensorflow import keras

import modelado as mo
import preparar_datos as pdat

SALIDA = mo.SALIDA
SEQ = 365                      # días de historia que ve el LSTM
DIN = ["P", "Tmean", "Trango", "ETP", "sin_doy", "cos_doy", "sin2_doy", "cos2_doy"]
EPOCAS = 10
N_EPOCA = 60_000               # secuencias por época, sorteadas del conjunto de entrenamiento
BATCH = 256
POOL_FINAL = 3000              # días por cuenca en el ajuste final (la búsqueda usa los 2.000 de la v1)
GRILLA = [{"unidades": u, "dropout": d} for u in (64, 128) for d in (0.2, 0.4)]
SEMILLA = 0


# ---------------------------------------------------------------- datos
class Datos:
    """Series diarias de las 248 cuencas listas para armar ventanas de 365 días."""

    def __init__(self, est, filas):
        areas = pdat.areas_cuencas(est.index)
        self.ids = list(est.index)
        self.pos = {g: i for i, g in enumerate(self.ids)}
        series = {g: pdat.variables_serie(g, areas[g]) for g in self.ids}
        crudo = np.concatenate([s[DIN].to_numpy(dtype="float64") for s in series.values()])
        self.media, self.desv = np.nanmean(crudo, 0), np.nanstd(crudo, 0)
        self.f0, self.dyn = {}, []
        for g in self.ids:
            s = series[g]
            z = ((s[DIN].to_numpy(dtype="float64") - self.media) / self.desv)
            falt = np.isnan(z).any(1, keepdims=True)
            z = np.where(np.isnan(z), 0.0, z)
            a = np.hstack([z, falt]).astype("float32")
            relleno = np.zeros((SEQ - 1, a.shape[1]), "float32"); relleno[:, -1] = 1       # antes del inicio: dato faltante
            self.dyn.append(np.vstack([relleno, a]))
            self.f0[g] = s.Fecha.min()
        num = est.drop(columns="region")
        num = num.fillna(num.median())
        z = (num - num.mean()) / num.std().replace(0, 1)
        self.est = pd.concat([z, pd.get_dummies(est.region).astype(float)], axis=1).loc[self.ids].to_numpy("float32")
        self.n_din, self.n_est = self.dyn[0].shape[1], self.est.shape[1]
        # filas: cuenca, posición del día en su serie, caudal observado
        self.b = filas.gauge_id.map(self.pos).to_numpy()
        self.t = np.array([(f - self.f0[g]).days for f, g in zip(filas.Fecha, filas.gauge_id)])
        self.y = filas.q.to_numpy("float32")

    def lote(self, idx):
        """Ventanas de 365 días y atributos estáticos de las filas `idx`."""
        b, t = self.b[idx], self.t[idx]
        xd = np.stack([self.dyn[i][j:j + SEQ] for i, j in zip(b, t)])
        return xd, self.est[b], self.y[idx]


def pesos_cuenca(datos, filas, idx):
    """1/(desviación + 0,1)^2 del caudal de cada cuenca en las filas de entrenamiento `idx`, con media 1 entre filas."""
    sd = pd.Series(datos.y[idx]).groupby(datos.b[idx]).std().fillna(0)
    w = (sd + 0.1) ** -2
    out = pd.Series(datos.b[idx]).map(w).to_numpy("float32")
    return out / out.mean()


# ---------------------------------------------------------------- modelo
def construir(datos, unidades, dropout):
    a = keras.Input((SEQ, datos.n_din)); s = keras.Input((datos.n_est,))
    h = keras.layers.Dropout(dropout)(keras.layers.LSTM(unidades)(a))
    z = keras.layers.Concatenate()([h, keras.layers.Dense(32, activation="relu")(s)])
    z = keras.layers.Dense(64, activation="relu")(z)
    m = keras.Model([a, s], keras.layers.Dense(1)(z))
    m.compile(keras.optimizers.Adam(1e-3, clipnorm=1.0), "mse")
    return m


def entrenar(datos, idx, cfg, semilla=SEMILLA):
    """Entrena con las filas `idx` (sorteando N_EPOCA por época). El caudal se divide entre su desviación global."""
    keras.utils.set_random_seed(semilla)
    rng = np.random.default_rng(semilla)
    esc = float(datos.y[idx].std())
    w_all = pesos_cuenca(datos, None, idx)
    m = construir(datos, **cfg)
    for ep in range(EPOCAS):
        if ep == int(EPOCAS * 0.7):
            m.optimizer.learning_rate.assign(3e-4)
        sel = rng.choice(len(idx), min(N_EPOCA, len(idx)), replace=False)
        perdida = []
        for k in range(0, len(sel), BATCH):
            s = sel[k:k + BATCH]
            xd, xe, y = datos.lote(idx[s])
            perdida.append(m.train_on_batch([xd, xe], y / esc, sample_weight=w_all[s]))
        print(f"    época {ep + 1}/{EPOCAS}  pérdida {np.mean(perdida):.4f}", flush=True)
    m.escala = esc
    return m


def predecir(datos, m, idx, lote=4096):
    out = []
    for k in range(0, len(idx), lote):
        xd, xe, _ = datos.lote(idx[k:k + lote])
        out.append(m.predict([xd, xe], batch_size=lote, verbose=0).ravel() * m.escala)
    return np.maximum(np.concatenate(out), 0).astype("float32")      # el caudal no es negativo


# ---------------------------------------------------------------- protocolo
def indices(filas, periodos, pool=None, fuera=None, dentro=None, busqueda=False):
    m = filas.particion.isin(periodos).to_numpy().copy()
    if busqueda:
        m &= filas.busqueda.to_numpy()
    if fuera is not None:
        m &= ~filas.gauge_id.isin(fuera).to_numpy()
    if dentro is not None:
        m &= filas.gauge_id.isin(dentro).to_numpy()
    if pool:
        m &= mo.muestra_por_cuenca(filas, periodos, pool).to_numpy()
    return np.flatnonzero(m)


def paso1(datos, filas):
    ruta = SALIDA / "lstm_busqueda.csv"
    hecho = pd.read_csv(ruta) if ruta.exists() else pd.DataFrame(columns=["unidades", "dropout"])
    tr, va = indices(filas, ["entrenamiento"], busqueda=True), indices(filas, ["validacion"])
    for cfg in GRILLA:
        if ((hecho.unidades == cfg["unidades"]) & (hecho.dropout == cfg["dropout"])).any():
            continue
        t0 = time.time()
        print(f"  [1] LSTM {cfg}", flush=True)
        m = entrenar(datos, tr, cfg)
        met = pdat.metricas_por_cuenca(filas.gauge_id.iloc[va], filas.q.iloc[va], predecir(datos, m, va))
        hecho = pd.concat([hecho, pd.DataFrame([{**cfg, "NSE_mediano": met.NSE.median(), "KGE_mediano": met.KGE.median(),
                                                  "minutos": (time.time() - t0) / 60}])], ignore_index=True)
        hecho.to_csv(ruta, index=False)
        print(f"      NSE mediano {met.NSE.median():.3f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    mejor = hecho.sort_values("NSE_mediano", ascending=False).iloc[0]
    return {"unidades": int(mejor.unidades), "dropout": float(mejor.dropout)}


def paso2(datos, filas, cfg, fold):
    ruta = SALIDA / "lstm_seleccion_espacial.csv"
    if ruta.exists():
        return pd.read_csv(ruta, dtype={"gauge_id": str})
    trozos = []
    for f in sorted(fold.unique()):
        fuera = fold.index[fold == f]
        t0 = time.time()
        m = entrenar(datos, indices(filas, ["entrenamiento"], busqueda=True, fuera=fuera), cfg)
        va = indices(filas, ["validacion"], dentro=fuera)
        met = pdat.metricas_por_cuenca(filas.gauge_id.iloc[va], filas.q.iloc[va], predecir(datos, m, va))
        trozos.append(met.assign(fold=f))
        print(f"  [2] LSTM fold {f}: NSE mediano {met.NSE.median():.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    res = pd.concat(trozos).reset_index()
    res.to_csv(ruta, index=False)
    return res


def paso3_temporal(datos, filas, cfg):
    ruta = SALIDA / "lstm_prediccion_prueba_temporal.csv.gz"
    if ruta.exists():
        return
    t0 = time.time()
    m = entrenar(datos, indices(filas, ["entrenamiento", "validacion"], pool=POOL_FINAL), cfg)
    te = indices(filas, ["prueba"])
    p = filas[["gauge_id", "Fecha", "q"]].iloc[te].assign(LSTM=predecir(datos, m, te))
    p.to_csv(ruta, index=False)
    print(f"  [3] LSTM temporal ({(time.time() - t0) / 60:.1f} min)", flush=True)


def paso3_espacial(datos, filas, cfg, fold, semilla):
    ruta = SALIDA / f"lstm_prediccion_prueba_espacial_s{semilla}.csv.gz"
    if ruta.exists():
        return
    trozos = []
    for f in sorted(fold.unique()):
        fuera = fold.index[fold == f]
        t0 = time.time()
        m = entrenar(datos, indices(filas, ["entrenamiento", "validacion"], pool=POOL_FINAL, fuera=fuera), cfg)
        te = indices(filas, ["prueba"], dentro=fuera)
        trozos.append(filas[["gauge_id", "Fecha", "q"]].iloc[te].assign(LSTM=predecir(datos, m, te), fold=f))
        print(f"  [3] LSTM espacial semilla {semilla} fold {f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    pd.concat(trozos).to_csv(ruta, index=False)


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    est, X, _, _ = mo.preparar()
    filas = X[["gauge_id", "Fecha", "q", "particion", "busqueda"]].reset_index(drop=True)
    del X
    datos = Datos(est, filas)
    print(f"{len(filas):,} filas; ventanas de {SEQ} días con {datos.n_din} canales y {datos.n_est} atributos", flush=True)
    folds, fold9 = mo.folds_p6(est)
    print("Paso 1: hiperparámetros", flush=True)
    cfg = paso1(datos, filas)
    json.dump(cfg, open(SALIDA / "lstm_eleccion.json", "w"))
    print(f"  mejor: {cfg}\nPaso 2: validación cruzada espacial", flush=True)
    paso2(datos, filas, cfg, fold9)
    print("Paso 3: prueba", flush=True)
    paso3_temporal(datos, filas, cfg)
    paso3_espacial(datos, filas, cfg, folds[list(folds)[0]], list(folds)[0])
    print(f"Listo en {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
