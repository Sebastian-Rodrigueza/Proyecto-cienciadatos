"""LSTM regional en PyTorch con GPU (ítem 10): el mismo modelo, protocolo y filas de `lstm.py` (Keras, CPU), pero 10 a 30 veces más rápido.

Entrada: los últimos 365 días de lluvia, temperaturas, ETP y estacionalidad (9 canales, uno marca el dato faltante) y los 58 atributos
estáticos de la cuenca. Salida: el caudal específico q del último día [mm/día]. No usa caudal observado. Pérdida NSE* por cuenca.
Todas las ventanas se arman en la GPU a partir de un solo tensor con las series de las 248 cuencas.

Protocolo (el de `modelado.py` y `lstm.py`): 1) hiperparámetros con entrenamiento -> validación (mediana del NSE por cuenca), 2) validación
cruzada espacial en el periodo de validación (folds del ítem 9), 3) prueba una sola vez, en cuencas vistas y no vistas (semilla de folds 4).

Uso (con el entorno .venv_gpu, desde la raíz del repositorio):  python codigo/lstm_torch.py
Guarda en salidas/modelos/ con el prefijo `lstmgpu_` (cada paso se reutiliza si ya existe). Solo importa `preparar_datos`: no necesita geopandas.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "codigo"))
import preparar_datos as pdat

SALIDA = BASE / "salidas/modelos"
FOLDS = BASE / "salidas/particion/folds_espaciales.csv"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ = 365
DIN = ["P", "Tmean", "Trango", "ETP", "sin_doy", "cos_doy", "sin2_doy", "cos2_doy"]
EPOCAS = 30                    # con GPU se puede entrenar más que las 10 épocas del LSTM de Keras
N_EPOCA = 60_000               # secuencias por época
BATCH = 512
N_BUSQUEDA = 2000              # días por cuenca de entrenamiento en la búsqueda y la selección (como la v1)
POOL_FINAL = 3000
GRILLA = [{"unidades": u, "dropout": d} for u in (64, 128, 256) for d in (0.2, 0.4)]
SEMILLA = 0
PREFIJO = "lstmgpu_"


def muestra_por_cuenca(filas, periodos, n, semilla=0):
    """Máscara con hasta `n` filas al azar por cuenca dentro de `periodos` (igual que `modelado.muestra_por_cuenca`)."""
    en = filas.particion.isin(periodos).to_numpy()
    r = pd.Series(np.random.default_rng(semilla).random(len(filas)), index=filas.index)
    rango = r[en].groupby(filas.gauge_id[en]).rank(method="first")
    m = pd.Series(False, index=filas.index)
    m[rango.index[rango <= n]] = True
    return m


class Datos:
    """Series de las 248 cuencas en un tensor de la GPU; las ventanas de 365 días se arman por indexación."""

    def __init__(self, est, filas):
        areas = pdat.areas_cuencas(est.index)
        self.ids = list(est.index); pos = {g: i for i, g in enumerate(self.ids)}
        series = {g: pdat.variables_serie(g, areas[g]) for g in self.ids}
        crudo = np.concatenate([s[DIN].to_numpy("float64") for s in series.values()])
        media, desv = np.nanmean(crudo, 0), np.nanstd(crudo, 0)
        bloques, inicio, f0, ini = [], {}, {}, 0
        for g in self.ids:
            s = series[g]
            z = (s[DIN].to_numpy("float64") - media) / desv
            falt = np.isnan(z).any(1, keepdims=True)
            a = np.hstack([np.where(np.isnan(z), 0.0, z), falt]).astype("float32")
            rel = np.zeros((SEQ - 1, a.shape[1]), "float32"); rel[:, -1] = 1          # antes del inicio del registro: dato faltante
            bloques.append(np.vstack([rel, a])); inicio[g] = ini; f0[g] = s.Fecha.min(); ini += len(rel) + len(a)
        self.dyn = torch.tensor(np.vstack(bloques), device=DEV)
        num = est.drop(columns="region"); num = num.fillna(num.median())
        z = (num - num.mean()) / num.std().replace(0, 1)
        self.est = torch.tensor(pd.concat([z, pd.get_dummies(est.region).astype(float)], axis=1).loc[self.ids].to_numpy("float32"), device=DEV)
        self.b = filas.gauge_id.map(pos).to_numpy()
        t = np.array([(f - f0[g]).days for f, g in zip(filas.Fecha, filas.gauge_id)])
        self.start = torch.tensor(np.array([inicio[g] for g in filas.gauge_id]) + t, device=DEV)     # primera fila de la ventana en `dyn`
        self.b_t = torch.tensor(self.b, device=DEV)
        self.y = torch.tensor(filas.q.to_numpy("float32"), device=DEV)
        self.n_din, self.n_est = self.dyn.shape[1], self.est.shape[1]
        self.arange = torch.arange(SEQ, device=DEV)

    def lote(self, idx):
        i = torch.as_tensor(idx, device=DEV)
        return self.dyn[self.start[i][:, None] + self.arange[None, :]], self.est[self.b_t[i]], self.y[i]


class Red(nn.Module):
    def __init__(self, n_din, n_est, unidades, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_din, unidades, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.est = nn.Sequential(nn.Linear(n_est, 32), nn.ReLU())
        self.cabeza = nn.Sequential(nn.Linear(unidades + 32, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, xd, xe):
        h = self.drop(self.lstm(xd)[0][:, -1])
        return self.cabeza(torch.cat([h, self.est(xe)], 1)).squeeze(1)


def pesos_cuenca(datos, idx):
    """1/(desviación + 0,1)^2 del caudal de cada cuenca en las filas de entrenamiento, con media 1 entre filas (NSE* de Kratzert et al.)."""
    y, b = datos.y[torch.as_tensor(idx, device=DEV)], datos.b_t[torch.as_tensor(idx, device=DEV)]
    sd = pd.Series(y.cpu().numpy()).groupby(b.cpu().numpy()).std().fillna(0)
    w = pd.Series(b.cpu().numpy()).map((sd + 0.1) ** -2).to_numpy("float32")
    return torch.tensor(w / w.mean(), device=DEV)


def entrenar(datos, idx, cfg, semilla=SEMILLA, epocas=EPOCAS):
    torch.manual_seed(semilla); rng = np.random.default_rng(semilla)
    idx = np.asarray(idx); esc = float(datos.y[torch.as_tensor(idx, device=DEV)].std())
    w_all = pesos_cuenca(datos, idx)
    m = Red(datos.n_din, datos.n_est, **cfg).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for ep in range(epocas):
        if ep == int(epocas * 0.7):
            for g in opt.param_groups: g["lr"] = 3e-4
        m.train(); sel = rng.choice(len(idx), min(N_EPOCA, len(idx)), replace=False); perdida = []
        for k in range(0, len(sel), BATCH):
            s = sel[k:k + BATCH]; xd, xe, y = datos.lote(idx[s])
            p = m(xd, xe)
            loss = (w_all[torch.as_tensor(s, device=DEV)] * (p - y / esc) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            perdida.append(loss.item())
        if ep % 5 == 4 or ep == epocas - 1:
            print(f"    época {ep + 1}/{epocas}  pérdida {np.mean(perdida):.4f}", flush=True)
    m.escala = esc
    return m


@torch.no_grad()
def predecir(datos, m, idx, lote=8192):
    m.eval(); idx = np.asarray(idx); out = []
    for k in range(0, len(idx), lote):
        xd, xe, _ = datos.lote(idx[k:k + lote]); out.append(m(xd, xe).cpu().numpy() * m.escala)
    return np.maximum(np.concatenate(out), 0).astype("float32")


def indices(filas, periodos, pool=None, fuera=None, dentro=None, busqueda=False):
    m = filas.particion.isin(periodos).to_numpy().copy()
    if busqueda: m &= filas.busqueda.to_numpy()
    if fuera is not None: m &= ~filas.gauge_id.isin(fuera).to_numpy()
    if dentro is not None: m &= filas.gauge_id.isin(dentro).to_numpy()
    if pool: m &= muestra_por_cuenca(filas, periodos, pool).to_numpy()
    return np.flatnonzero(m)


def nse_por_cuenca(filas, idx, pred):
    return pdat.metricas_por_cuenca(filas.gauge_id.iloc[idx], filas.q.iloc[idx], pred)


def paso1(datos, filas):
    ruta = SALIDA / f"{PREFIJO}busqueda.csv"
    hecho = pd.read_csv(ruta) if ruta.exists() else pd.DataFrame(columns=["unidades", "dropout"])
    tr, va = indices(filas, ["entrenamiento"], busqueda=True), indices(filas, ["validacion"])
    for cfg in GRILLA:
        if ((hecho.unidades == cfg["unidades"]) & (hecho.dropout == cfg["dropout"])).any():
            continue
        t0 = time.time(); print(f"  [1] LSTM GPU {cfg}", flush=True)
        met = nse_por_cuenca(filas, va, predecir(datos, entrenar(datos, tr, cfg), va))
        hecho = pd.concat([hecho, pd.DataFrame([{**cfg, "NSE_mediano": met.NSE.median(), "KGE_mediano": met.KGE.median(), "minutos": (time.time() - t0) / 60}])], ignore_index=True)
        hecho.to_csv(ruta, index=False); print(f"      NSE mediano {met.NSE.median():.3f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    mejor = hecho.sort_values("NSE_mediano", ascending=False).iloc[0]
    return {"unidades": int(mejor.unidades), "dropout": float(mejor.dropout)}


def paso2(datos, filas, cfg, fold):
    ruta = SALIDA / f"{PREFIJO}seleccion_espacial.csv"
    if ruta.exists(): return
    trozos = []
    for f in sorted(fold.unique()):
        fuera = fold.index[fold == f]; t0 = time.time()
        m = entrenar(datos, indices(filas, ["entrenamiento"], busqueda=True, fuera=fuera), cfg)
        va = indices(filas, ["validacion"], dentro=fuera); met = nse_por_cuenca(filas, va, predecir(datos, m, va))
        trozos.append(met.assign(fold=f)); print(f"  [2] LSTM GPU fold {f}: NSE mediano {met.NSE.median():.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    pd.concat(trozos).reset_index().to_csv(ruta, index=False)


def paso3(datos, filas, cfg, fold, semilla):
    ruta_t, ruta_e = SALIDA / f"{PREFIJO}prediccion_prueba_temporal.csv.gz", SALIDA / f"{PREFIJO}prediccion_prueba_espacial_s{semilla}.csv.gz"
    if not ruta_t.exists():
        t0 = time.time(); m = entrenar(datos, indices(filas, ["entrenamiento", "validacion"], pool=POOL_FINAL), cfg); te = indices(filas, ["prueba"])
        filas[["gauge_id", "Fecha", "q"]].iloc[te].assign(LSTM_GPU=predecir(datos, m, te)).to_csv(ruta_t, index=False)
        print(f"  [3] LSTM GPU temporal ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if not ruta_e.exists():
        trozos = []
        for f in sorted(fold.unique()):
            fuera = fold.index[fold == f]; t0 = time.time()
            m = entrenar(datos, indices(filas, ["entrenamiento", "validacion"], pool=POOL_FINAL, fuera=fuera), cfg); te = indices(filas, ["prueba"], dentro=fuera)
            trozos.append(filas[["gauge_id", "Fecha", "q"]].iloc[te].assign(LSTM_GPU=predecir(datos, m, te), fold=f))
            print(f"  [3] LSTM GPU espacial fold {f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        pd.concat(trozos).to_csv(ruta_e, index=False)


def preparar():
    est = pdat.atributos_estaticos()
    filas, _ = pdat.construir_filas(est, pdat.areas_cuencas(est.index))
    filas = filas[["gauge_id", "Fecha", "q", "particion"]].reset_index(drop=True)
    filas["busqueda"] = muestra_por_cuenca(filas, ["entrenamiento"], N_BUSQUEDA)
    return est, filas


def main():
    SALIDA.mkdir(parents=True, exist_ok=True); t0 = time.time()
    print(f"dispositivo: {DEV} ({torch.cuda.get_device_name(0) if DEV.type == 'cuda' else 'sin GPU'}), torch {torch.__version__}", flush=True)
    est, filas = preparar(); datos = Datos(est, filas)
    print(f"{len(filas):,} filas; ventanas de {SEQ} días con {datos.n_din} canales y {datos.n_est} atributos", flush=True)
    fold = pd.read_csv(FOLDS, dtype={"gauge_id": str}).set_index("gauge_id").fold
    print("Paso 1: hiperparámetros", flush=True); cfg = paso1(datos, filas)
    json.dump(cfg, open(SALIDA / f"{PREFIJO}eleccion.json", "w")); print(f"  mejor: {cfg}\nPaso 2: validación cruzada espacial", flush=True)
    paso2(datos, filas, cfg, fold)
    print("Paso 3: prueba", flush=True); paso3(datos, filas, cfg, fold, 4)
    print(f"Listo en {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
