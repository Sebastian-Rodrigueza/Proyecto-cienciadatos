"""Genera app/datos_app/ (contrato en datos_app/LEEME.md) a partir de lo que dejan los notebooks de modelado.

Requiere haber corrido, desde la raíz del repositorio: `python codigo/limpiar_series.py`, `python codigo/aplicar_banderas.py`,
el notebook de validación (folds) y `python codigo/modelado.py`. Si existen los resultados del LSTM (`python codigo/lstm.py`),
los incluye como cuarto modelo.

Uso (con el entorno `proyecto`, desde la raíz):  python app/scripts/exportar_datos_app.py [--salida carpeta]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from pyproj import Transformer

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "codigo"))
import modelado as mo
import preparar_datos as pdat
import validacion as val

INFO = BASE / "Camels col/02_CAMELS_COL_Catchment_information.csv"
POCAS_CUENCAS = 25            # una región con menos cuencas que esto lleva aviso de confianza baja


def leer_lstm(nombre):
    f = mo.SALIDA / nombre
    return pd.read_csv(f, dtype={"gauge_id": str}, parse_dates=["Fecha"]) if f.exists() else None


def registro(gid):
    """Días con caudal válido, fracción del calendario que cubren (la serie limpia tiene calendario continuo) y la lluvia diaria."""
    s = pd.read_csv(pdat.SERIES / f"Hydromet_data_{gid}.txt", sep="\t", usecols=["Fecha", "Precipitacion", "Caudal_estado"])
    ok = s.Caudal_estado == "ok"
    lluvia = pd.DataFrame({"gauge_id": gid, "Fecha": pd.to_datetime(s.Fecha, format="%d/%m/%Y"), "lluvia": s.Precipitacion})
    return int(ok.sum()), float(ok.mean()), lluvia


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default=str(BASE / "app/datos_app"))
    salida = Path(ap.parse_args().salida)
    salida.mkdir(parents=True, exist_ok=True)

    est, X, _, _ = mo.preparar()
    umbral = mo.umbral_creciente(X)
    pcts = X[X.particion == "entrenamiento"].groupby("gauge_id").q.quantile([.25, .75]).unstack()      # niveles del caudal de entrenamiento: bajo, normal, alto
    eleccion = json.load(open(mo.SALIDA / "eleccion.json"))
    s0 = eleccion["semillas_p6"][0]
    pt = mo.leer_predicciones("prediccion_prueba_temporal.csv.gz")
    pe = mo.leer_predicciones(f"prediccion_prueba_espacial_s{s0}.csv.gz")
    lt, le = leer_lstm("lstm_prediccion_prueba_temporal.csv.gz"), leer_lstm(f"lstm_prediccion_prueba_espacial_s{s0}.csv.gz")
    if lt is not None and le is not None:
        pt = pt.merge(lt[["gauge_id", "Fecha", "LSTM"]], on=["gauge_id", "Fecha"], how="left")
        pe = pe.merge(le[["gauge_id", "Fecha", "LSTM"]], on=["gauge_id", "Fecha"], how="left")
    # v2 (Gradient boosting con pesos por cuenca) y v3 (LSTM global y ajustado por región), con las mismas filas de prueba
    K = ["gauge_id", "Fecha"]
    for carpeta, nombres in (("modelos_v2", {"v2": "Gradient boosting v2"}), ("modelos_v3", {"v3_global": "LSTM v3 global", "v3_ajustado": "LSTM v3 ajustado"})):
        d = BASE / "salidas" / carpeta
        ft, fe = d / "prediccion_prueba_temporal.csv.gz", d / f"prediccion_prueba_espacial_s{s0}.csv.gz"
        if ft.exists() and fe.exists():
            n_t, n_e = len(pt), len(pe)
            ta, ea = (pd.read_csv(f, dtype={"gauge_id": str}, parse_dates=["Fecha"]) for f in (ft, fe))
            pt = pt.merge(ta[K + list(nombres)].rename(columns=nombres), on=K, how="left")
            pe = pe.merge(ea[K + list(nombres)].rename(columns=nombres), on=K, how="left")
            assert len(pt) == n_t and len(pe) == n_e and pt[list(nombres.values())].notna().all().all() and pe[list(nombres.values())].notna().all().all(), f"{carpeta}: filas distintas a las de la v1"
    algs = [c for c in pt.columns if c not in ("gauge_id", "Fecha", "q")]
    print("modelos:", algs)

    # predicciones (formato ancho): una columna por modelo y evaluación
    pred = pt[["gauge_id", "Fecha", "q"]].rename(columns={"q": "q_obs"})
    for a in algs:
        pred[f"{a}__vista"] = pt[a].to_numpy()
    nv = pe[["gauge_id", "Fecha"] + algs].rename(columns={a: f"{a}__no_vista" for a in algs})
    pred = pred.merge(nv, on=["gauge_id", "Fecha"], how="left")
    reg = {g: registro(g) for g in est.index}
    pred = pred.merge(pd.concat([r[2] for r in reg.values()]), on=["gauge_id", "Fecha"], how="left")      # lluvia diaria [mm/día]
    pred.to_csv(salida / "predicciones.csv.gz", index=False, float_format="%.4f")

    # métricas por cuenca
    filas = []
    for ev, d in (("vista", pt), ("no_vista", pe)):
        for a in algs:
            filas.append(pdat.metricas_por_cuenca(d.gauge_id, d.q, d[a]).reset_index().assign(modelo=a, evaluacion=ev))
    pd.concat(filas)[["gauge_id", "modelo", "evaluacion", "NSE", "KGE", "RMSE", "MAE"]].to_csv(salida / "metricas_cuenca.csv", index=False)

    # cuencas
    info = pd.read_csv(INFO, sep=";", encoding="latin-1").assign(gauge_id=lambda t: t.gauge_id.astype(str)).set_index("gauge_id").loc[est.index]
    lon, lat = Transformer.from_crs(3395, 4326, always_xy=True).transform(info.gauge_lon.to_numpy(), info.gauge_lat.to_numpy())
    fold = pd.read_csv(mo.FOLDS, dtype={"gauge_id": str}).set_index("gauge_id").fold
    cal = pd.DataFrame({g: r[:2] for g, r in reg.items()}, index=["dias_validos", "cobertura"]).T
    n_reg = est.region.value_counts()
    cu = pd.DataFrame({"gauge_id": est.index, "region": est.region.to_numpy(), "lat": lat, "lon": lon,
                       "area_km2": pdat.areas_cuencas(est.index).loc[est.index].to_numpy(), "umbral_p95": umbral.loc[est.index].to_numpy(), "umbral_p25": pcts[.25].loc[est.index].to_numpy(), "umbral_p75": pcts[.75].loc[est.index].to_numpy(),
                       "dias_validos": cal.dias_validos.astype(int).to_numpy(), "cobertura": cal.cobertura.round(4).to_numpy(),
                       "calidad": pd.cut(cal.cobertura, [0, .75, .9, 1.01], labels=["baja", "media", "alta"], right=False).astype(str).to_numpy(),
                       "fold": fold.loc[est.index].to_numpy()})
    cu["aviso"] = cu.region.map(lambda r: f"Región con pocas cuencas ({n_reg[r]}): la mediana regional es frágil y la estimación tiene confianza baja."
                                if n_reg[r] < POCAS_CUENCAS else "")
    cu.to_csv(salida / "cuencas.csv", index=False)

    # polígonos simplificados para el mapa (opcional): unos 200 m de tolerancia
    poli = val.poligonos(list(est.index)).to_crs(4326)
    poli["geometry"] = poli.geometry.simplify(0.002, preserve_topology=True)
    (salida / "cuencas.geojson").write_text(poli.reset_index()[["gauge_id", "geometry"]].to_json(drop_id=True), encoding="utf-8")
    print(f"Escrito en {salida}: {len(cu)} cuencas, {len(pred):,} filas de predicción")


if __name__ == "__main__":
    main()
