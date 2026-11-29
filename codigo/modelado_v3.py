"""v3 del modelo de caudal diario (ítem 10): preentrenamiento global y ajuste fino por región (LSTM en GPU).

Idea (transfer learning dentro de CAMELS-COL): un LSTM regional se entrena con todas las cuencas de entrenamiento ("modelo global"), y luego
se copia una vez por región y se sigue entrenando con tasa de aprendizaje baja solo con las cuencas de esa región ("modelo ajustado"). Una
cuenca sin estación se estima con el modelo de su región, que se conoce por sus atributos. No se ajusta por cuenca, porque eso exige caudal
observado de la propia cuenca y el producto debe servir donde no hay estación.

Mismo protocolo del ítem 9 que la v1 y la v2, con los mismos folds y la prueba usada una sola vez:
  1. ajuste fino (tasa de aprendizaje y épocas): entrenamiento -> validación, mediana del NSE por cuenca; incluye "sin ajuste"
  2. validación cruzada espacial en el periodo de validación: global frente a ajustado
  3. prueba una vez: cuencas vistas (entrenamiento + validación -> prueba) y no vistas (5 folds, semilla 4), global y ajustado

Uso (con el entorno .venv_gpu, desde la raíz del repositorio):  python codigo/modelado_v3.py     (unos 15 minutos en la RTX 5090)
Guarda en salidas/modelos_v3/; cada paso se reutiliza si ya existe. Los resultados los presenta notebooks/modelado_v3.ipynb.
"""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lstm_torch as lt
from lstm_torch import BATCH, DEV, N_EPOCA, POOL_FINAL, Datos, indices, nse_por_cuenca, pesos_cuenca, predecir

SALIDA = lt.BASE / "salidas/modelos_v3"
CFG = {"unidades": 128, "dropout": 0.2}        # el LSTM global; con la GPU, 64 y 128 unidades rindieron parecido en la búsqueda
EPOCAS_PRE = 30
GRILLA_FT = [{"lr": lr, "epocas": e} for lr in (3e-5, 1e-4, 3e-4) for e in (3, 8)]
SEMILLA_FT = 1


def ajustar(datos, m0, idx, lr, epocas, semilla=SEMILLA_FT):
    """Copia `m0` y la sigue entrenando con las filas `idx` (las de una región), con la misma pérdida NSE* y la misma escala del caudal."""
    m = copy.deepcopy(m0); m.escala = m0.escala
    torch.manual_seed(semilla); rng = np.random.default_rng(semilla); idx = np.asarray(idx)
    w = pesos_cuenca(datos, idx); opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(epocas):
        m.train(); sel = rng.choice(len(idx), min(N_EPOCA, len(idx)), replace=False)
        for k in range(0, len(sel), BATCH):
            s = sel[k:k + BATCH]; xd, xe, y = datos.lote(idx[s])
            loss = (w[torch.as_tensor(s, device=DEV)] * (m(xd, xe) - y / m.escala) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m


def predecir_ajustado(datos, m0, filas, reg, entren, evalu, cfg):
    """Predice las filas `evalu` con el modelo ajustado a la región de cada fila, con las filas `entren` de esa región."""
    p = np.zeros(len(evalu), "float32")
    for r in np.unique(reg[evalu]):
        e_r, t_r = reg[evalu] == r, entren[reg[entren] == r]
        p[e_r] = predecir(datos, ajustar(datos, m0, t_r, **cfg) if len(t_r) else m0, evalu[e_r])      # sin cuencas de la región: el global
    return p


def paso1(datos, filas, reg):
    ruta = SALIDA / "busqueda.csv"
    if ruta.exists():
        t = pd.read_csv(ruta)
    else:
        tr, va = indices(filas, ["entrenamiento"], busqueda=True), indices(filas, ["validacion"])
        t0 = time.time(); m0 = lt.entrenar(datos, tr, CFG, epocas=EPOCAS_PRE)
        filas_t = []
        met = nse_por_cuenca(filas, va, predecir(datos, m0, va))
        filas_t.append({"lr": 0.0, "epocas": 0, "NSE_mediano": met.NSE.median(), "KGE_mediano": met.KGE.median()})
        print(f"  [1] global (sin ajuste): NSE mediano {met.NSE.median():.3f} (preentrenamiento {(time.time() - t0) / 60:.1f} min)", flush=True)
        for cfg in GRILLA_FT:
            met = nse_por_cuenca(filas, va, predecir_ajustado(datos, m0, filas, reg, tr, va, cfg))
            filas_t.append({**cfg, "NSE_mediano": met.NSE.median(), "KGE_mediano": met.KGE.median()})
            print(f"  [1] ajuste {cfg}: NSE mediano {met.NSE.median():.3f}", flush=True)
        t = pd.DataFrame(filas_t); t.to_csv(ruta, index=False)
    mejor = t[t.epocas > 0].sort_values("NSE_mediano", ascending=False).iloc[0]
    return {"lr": float(mejor.lr), "epocas": int(mejor.epocas)}


def paso2(datos, filas, reg, cfg, fold):
    ruta = SALIDA / "seleccion_espacial.csv"
    if ruta.exists():
        return
    trozos = []
    for f in sorted(fold.unique()):
        fuera = fold.index[fold == f]; t0 = time.time()
        tr = indices(filas, ["entrenamiento"], busqueda=True, fuera=fuera); va = indices(filas, ["validacion"], dentro=fuera)
        m0 = lt.entrenar(datos, tr, CFG, epocas=EPOCAS_PRE)
        for nombre, p in (("global", predecir(datos, m0, va)), ("ajustado", predecir_ajustado(datos, m0, filas, reg, tr, va, cfg))):
            trozos.append(nse_por_cuenca(filas, va, p).assign(fold=f, modelo=nombre))
        g, a = trozos[-2].NSE.median(), trozos[-1].NSE.median()
        print(f"  [2] fold {f}: global {g:.3f}, ajustado {a:.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    pd.concat(trozos).reset_index().to_csv(ruta, index=False)


def paso3(datos, filas, reg, cfg, fold, semilla):
    ruta_t, ruta_e = SALIDA / "prediccion_prueba_temporal.csv.gz", SALIDA / f"prediccion_prueba_espacial_s{semilla}.csv.gz"
    if not ruta_t.exists():
        t0 = time.time(); tr = indices(filas, ["entrenamiento", "validacion"], pool=POOL_FINAL); te = indices(filas, ["prueba"])
        m0 = lt.entrenar(datos, tr, CFG, epocas=EPOCAS_PRE)
        filas[["gauge_id", "Fecha", "q"]].iloc[te].assign(v3_global=predecir(datos, m0, te), v3_ajustado=predecir_ajustado(datos, m0, filas, reg, tr, te, cfg)).to_csv(ruta_t, index=False)
        print(f"  [3] temporal ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if not ruta_e.exists():
        trozos = []
        for f in sorted(fold.unique()):
            fuera = fold.index[fold == f]; t0 = time.time()
            tr = indices(filas, ["entrenamiento", "validacion"], pool=POOL_FINAL, fuera=fuera); te = indices(filas, ["prueba"], dentro=fuera)
            m0 = lt.entrenar(datos, tr, CFG, epocas=EPOCAS_PRE)
            trozos.append(filas[["gauge_id", "Fecha", "q"]].iloc[te].assign(v3_global=predecir(datos, m0, te), v3_ajustado=predecir_ajustado(datos, m0, filas, reg, tr, te, cfg), fold=f))
            print(f"  [3] espacial fold {f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        pd.concat(trozos).to_csv(ruta_e, index=False)


def main():
    SALIDA.mkdir(parents=True, exist_ok=True); t0 = time.time()
    print(f"dispositivo: {DEV} ({torch.cuda.get_device_name(0) if DEV.type == 'cuda' else 'sin GPU'}), torch {torch.__version__}", flush=True)
    est, filas = lt.preparar(); datos = Datos(est, filas)
    reg = filas.gauge_id.map(est.region).to_numpy()
    print(f"{len(filas):,} filas; regiones: {dict(pd.Series(est.region).value_counts())}", flush=True)
    fold = pd.read_csv(lt.FOLDS, dtype={"gauge_id": str}).set_index("gauge_id").fold
    print("Paso 1: ajuste fino (tasa de aprendizaje y épocas)", flush=True); cfg = paso1(datos, filas, reg)
    json.dump({"modelo": CFG, "epocas_preentrenamiento": EPOCAS_PRE, "ajuste": cfg}, open(SALIDA / "eleccion.json", "w"), indent=2)
    print(f"  mejor ajuste: {cfg}\nPaso 2: validación cruzada espacial", flush=True); paso2(datos, filas, reg, cfg, fold)
    print("Paso 3: prueba", flush=True); paso3(datos, filas, reg, cfg, fold, 4)
    print(f"Listo en {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
