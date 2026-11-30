"""Acceso a los datos de la aplicación Caudal-COL.

Los datos viven en `datos_app/` (contrato en `datos_app/LEEME.md`) y se generan con `scripts/exportar_datos_app.py` a
partir de lo que dejan los notebooks de modelado. Sin esos archivos, el almacén queda vacío (`disponible == False`) y
la API responde que no hay datos, sin inventar ninguno.

Convenciones del proyecto: el caudal es específico, q [mm/día]; el volumen mensual de una cuenca es
V [m³] = Σ q · área [km²] · 1000, porque 1 mm sobre 1 km² son 1000 m³.
"""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

RUTA = Path(os.environ.get("DATOS_APP", Path(__file__).resolve().parent.parent / "datos_app"))
MODELOS = ["Ridge", "Random Forest", "Gradient boosting", "LSTM", "Gradient boosting v2", "LSTM v3 global", "LSTM v3 ajustado"]
COMO = {"vista": "cuenca con estación (la cuenca estuvo en el entrenamiento)",
        "no_vista": "cuenca sin estación (la cuenca se dejó fuera del entrenamiento)"}

# Metas del documento de la fase 1 (v2), Tabla 1 y Tabla 4
METAS = {"P1_NSE": 0.70, "P1_KGE": 0.70, "P2_NSE": 0.50, "KPI1_EVM_max": 0.15, "KPI1_pct_cuencas": 70.0,
         "KPI2_recall": 0.70, "KPI2_precision": 0.50}
MIN_DIAS_MES = 25            # un mes entra al error de volumen si tiene al menos 25 días con dato


def _o(x):
    """Valor JSON seguro: NaN -> None, tipos numpy -> Python."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return x.item() if hasattr(x, "item") else x


class Almacen:
    def __init__(self, ruta=RUTA):
        self.ruta = Path(ruta)
        self.cargar()

    def _leer(self, nombre, **kw):
        f = self.ruta / nombre
        return pd.read_csv(f, **kw) if f.exists() else pd.DataFrame()

    def cargar(self):
        self.cuencas = self._leer("cuencas.csv", dtype={"gauge_id": str})
        if not self.cuencas.empty:
            self.cuencas = self.cuencas.set_index("gauge_id", drop=False)
        self.metricas = self._leer("metricas_cuenca.csv", dtype={"gauge_id": str})
        f = self.ruta / "predicciones.csv.gz"
        self.pred = pd.read_csv(f, dtype={"gauge_id": str}, parse_dates=["Fecha"]) if f.exists() else None
        self._por_cuenca = {g: d for g, d in self.pred.groupby("gauge_id")} if self.pred is not None else {}
        self._tablas.cache_clear()

    # ------------------------------------------------------------ estado
    @property
    def disponible(self):
        return (not self.cuencas.empty) and self.pred is not None and not self.metricas.empty

    def existe(self, gid):
        return (not self.cuencas.empty) and gid in self.cuencas.index

    def modelos(self):
        if self.pred is None:
            return []
        hechos = {c.split("__")[0] for c in self.pred.columns if "__" in c}
        return [m for m in MODELOS if m in hechos] + sorted(hechos - set(MODELOS))

    def _col(self, modelo, como):
        c = f"{modelo}__{como}"
        if self.pred is None or c not in self.pred.columns:
            raise KeyError(f"No hay estimaciones de {modelo} para {como}")
        return c

    # ------------------------------------------------------------ una cuenca
    def serie(self, gid, modelo, como, desde=None, hasta=None):
        d = self._por_cuenca.get(gid)
        if d is None:
            return pd.DataFrame(columns=["Fecha", "q_obs", "q_est"])
        out = pd.DataFrame({"Fecha": d.Fecha, "q_obs": d.q_obs, "q_est": d[self._col(modelo, como)]})
        if "lluvia" in d.columns:
            out["lluvia"] = d.lluvia
        if desde:
            out = out[out.Fecha >= pd.Timestamp(desde)]
        if hasta:
            out = out[out.Fecha <= pd.Timestamp(hasta)]
        return out.reset_index(drop=True)

    def volumen_mensual(self, gid, modelo, como):
        """Volumen mensual observado y estimado [m³] y error de volumen mensual EVM = Σ|V est − V obs| / Σ V obs."""
        s = self.serie(gid, modelo, como)
        if s.empty:
            return pd.DataFrame(), None
        area = float(self.cuencas.loc[gid, "area_km2"])
        m = s.assign(mes=s.Fecha.dt.to_period("M")).groupby("mes").agg(
            V_obs=("q_obs", "sum"), V_est=("q_est", "sum"), dias=("q_obs", "size"))
        m[["V_obs", "V_est"]] *= area * 1000
        m = m[(m.dias >= MIN_DIAS_MES) & (m.V_obs > 0)].reset_index()
        m["mes"] = m.mes.astype(str)
        evm = float((m.V_est - m.V_obs).abs().sum() / m.V_obs.sum()) if len(m) else None
        return m, evm

    def alertas(self, gid, modelo, como, k=1.0):
        """Alerta de creciente: caudal estimado sobre k · (percentil 95 del caudal de entrenamiento de la cuenca)."""
        s = self.serie(gid, modelo, como)
        u = _o(self.cuencas.loc[gid, "umbral_p95"]) if "umbral_p95" in self.cuencas else None
        if s.empty or u is None:
            return None, s.assign(creciente=False, alerta=False)
        s = s.assign(creciente=s.q_obs > u, alerta=s.q_est > k * u)
        vp, fp, fn = int((s.creciente & s.alerta).sum()), int((~s.creciente & s.alerta).sum()), int((s.creciente & ~s.alerta).sum())
        res = {"umbral_p95": u, "k": k, "verdaderos_positivos": vp, "falsas_alarmas": fp, "no_detectadas": fn,
               "recall": vp / (vp + fn) if vp + fn else None, "precision": vp / (vp + fp) if vp + fp else None}
        return res, s

    def metricas_de(self, gid):
        return self.metricas[self.metricas.gauge_id == gid]

    # ------------------------------------------------------------ todas las cuencas (KPI)
    @lru_cache(maxsize=32)
    def _tablas(self, modelo, como):
        """EVM, recall y precisión por cuenca para un modelo (se calculan una vez)."""
        filas = []
        for g in self.cuencas.index:
            if g not in self._por_cuenca:
                continue
            _, evm = self.volumen_mensual(g, modelo, como)
            a, _ = self.alertas(g, modelo, como)
            filas.append({"gauge_id": g, "EVM": evm, "recall": a and a["recall"], "precision": a and a["precision"]})
        return pd.DataFrame(filas)

    # ------------------------------------------------------------ diagnóstico: por qué falla el modelo
    @lru_cache(maxsize=32)
    def diagnostico(self, modelo, como):
        """Por cuenca: correlación estimado-medido (r), cociente de variabilidad (α = σ est / σ obs), cociente de medias (β),
        enlace lluvia-caudal (correlación del caudal medido con la lluvia de 30 días) y cuánto del caudal alto/bajo acierta el modelo."""
        nse = self.metricas[(self.metricas.modelo == modelo) & (self.metricas.evaluacion == como)].set_index("gauge_id").NSE
        filas = []
        for g in self.cuencas.index:
            s = self.serie(g, modelo, como)
            if s.empty:
                continue
            s["ll30"] = s.lluvia.rolling(30, min_periods=10).sum() if "lluvia" in s else np.nan
            s = s.dropna(subset=["q_obs", "q_est"])
            if len(s) < 100 or s.q_obs.std() == 0:
                continue
            c = self.cuencas.loc[g]
            alto, bajo = s.q_obs > c.umbral_p95, s.q_obs < c.umbral_p25
            filas.append({"gauge_id": g, "region": c.region, "area_km2": _o(c.area_km2), "cobertura": _o(c.cobertura), "NSE": _o(nse.get(g, np.nan)),
                          "r": _o(s.q_est.corr(s.q_obs)), "alfa": _o(s.q_est.std() / s.q_obs.std()), "beta": _o(s.q_est.mean() / s.q_obs.mean()),
                          "r_lluvia": _o(s.ll30.corr(s.q_obs)), "cv_obs": _o(s.q_obs.std() / s.q_obs.mean()),
                          "picos": _o(s.q_est[alto].mean() / s.q_obs[alto].mean()) if alto.any() else None,
                          "estiajes": _o(s.q_est[bajo].mean() / s.q_obs[bajo].mean()) if bajo.any() and s.q_obs[bajo].mean() > 0 else None})
        return filas

    @lru_cache(maxsize=32)
    def confusion(self, modelo, como):
        """Matriz de confusión de las alertas de creciente, sumando todas las cuencas (días medidos y estimados sobre el p95)."""
        vp = fp = fn = vn = 0
        for g in self.cuencas.index:
            r, s = self.alertas(g, modelo, como)
            if r is None:
                continue
            s = s.dropna(subset=["q_obs", "q_est"])
            vp += int((s.creciente & s.alerta).sum()); fp += int((~s.creciente & s.alerta).sum())
            fn += int((s.creciente & ~s.alerta).sum()); vn += int((~s.creciente & ~s.alerta).sum())
        return {"VP": vp, "FP": fp, "FN": fn, "VN": vn}

    def resumen_modelos(self, como):
        m = self.metricas[self.metricas.evaluacion == como]
        out = []
        for modelo in self.modelos():
            x = m[m.modelo == modelo]
            if x.empty:
                continue
            out.append({"modelo": modelo, "cuencas": int(x.gauge_id.nunique()),
                        **{c: _o(x[c].median()) for c in ("NSE", "KGE", "RMSE", "MAE")}})
        return out

    def kpis(self, modelo, como):
        m = self.metricas[(self.metricas.evaluacion == como) & (self.metricas.modelo == modelo)]
        t = self._tablas(modelo, como)
        evm = t.EVM.dropna()
        r = {"modelo": modelo, "evaluacion": como, "cuencas": int(m.gauge_id.nunique()),
             "NSE_mediano": _o(m.NSE.median()), "KGE_mediano": _o(m.KGE.median()),
             "KPI1_pct_cuencas_EVM_menor_15": _o(100 * (evm <= METAS["KPI1_EVM_max"]).mean()) if len(evm) else None,
             "KPI2_recall_mediano": _o(pd.to_numeric(t.recall, errors="coerce").median()),
             "KPI2_precision_mediana": _o(pd.to_numeric(t.precision, errors="coerce").median()),
             "KPI2_valor_esperado": None}          # requiere los costos del documento (todavía por validar con el sector)
        return r
