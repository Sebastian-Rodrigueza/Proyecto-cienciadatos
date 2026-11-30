"""API REST de Caudal-COL: estimaciones de caudal diario, métricas y calidad por cuenca (documento de la fase 1, Sección 2).

Uso local:  uvicorn main:app --reload          (desde app/api/, con DATOS_APP apuntando a datos_app/ si no es la ruta por defecto)
Docker:     docker compose up                  (desde app/)
Documentación interactiva: http://localhost:8000/docs
"""
import json
import os
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware

from almacen import COMO, METAS, Almacen, _o

app = FastAPI(title="Caudal-COL: API de caudal diario estimado", version="0.1.0",
              description="Estimaciones del caudal medio diario (mm/día) de 248 cuencas colombianas, también como si no "
                          "tuvieran estación. Sin datos cargados, los endpoints de datos responden 503.")
almacen = Almacen()
# la página de la interfaz se dibuja en el navegador y consulta esta API desde otro puerto: solo lectura (GET)
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("CORS_ORIGENES", "*").split(","), allow_methods=["GET"], allow_headers=["*"])

Como = Literal["vista", "no_vista"]
AVISO = ("Las estimaciones no usan caudal observado como entrada. La evaluación 'no_vista' deja la cuenca fuera del "
         "entrenamiento y es la que corresponde a una cuenca sin estación.")


def _datos():
    if not almacen.disponible:
        raise HTTPException(503, "Sin datos: genere datos_app/ con scripts/exportar_datos_app.py (ver datos_app/LEEME.md).")


def _cuenca(gid):
    _datos()
    if not almacen.existe(gid):
        raise HTTPException(404, f"No existe la cuenca {gid}")


def _modelo(modelo):
    _datos()
    if modelo not in almacen.modelos():
        raise HTTPException(404, f"Modelo desconocido: {modelo}. Disponibles: {almacen.modelos()}")


@app.get("/")
def raiz():
    return {"servicio": "Caudal-COL", "documentacion": "/docs", "aviso": AVISO}


@app.get("/salud")
def salud():
    """Estado del servicio (también lo usa el healthcheck de Docker)."""
    return {"ok": True, "datos_disponibles": almacen.disponible, "env": os.environ.get("ENV", "local"),
            "cuencas": int(len(almacen.cuencas)), "modelos": almacen.modelos()}


@app.get("/metas")
def metas():
    """Metas de los indicadores (documento de la fase 1, v2)."""
    return METAS


@app.get("/cuencas")
def cuencas(region: Optional[str] = None):
    """Cuencas con región, coordenadas, calidad del registro y aviso de confianza."""
    if not almacen.disponible:
        return []
    c = almacen.cuencas if region is None else almacen.cuencas[almacen.cuencas.region == region]
    return [{k: _o(v) for k, v in r.items()} for r in c.to_dict("records")]


@app.get("/geojson")
def geojson():
    """Polígonos simplificados de las cuencas (opcional: datos_app/cuencas.geojson). Sin el archivo, el mapa usa puntos."""
    f = almacen.ruta / "cuencas.geojson"
    if not f.exists():
        raise HTTPException(404, "Sin polígonos: datos_app/cuencas.geojson no existe")
    return Response(f.read_text(encoding="utf-8"), media_type="application/geo+json")


@app.get("/cuencas/{gauge_id}")
def cuenca(gauge_id: str):
    _cuenca(gauge_id)
    return {k: _o(v) for k, v in almacen.cuencas.loc[gauge_id].to_dict().items()}


@app.get("/cuencas/{gauge_id}/serie")
def serie(gauge_id: str, modelo: str, como: Como = "no_vista", desde: Optional[str] = None, hasta: Optional[str] = None,
          formato: Literal["json", "csv"] = "json"):
    """Caudal observado y estimado (mm/día). `como=no_vista` es la estimación como si la cuenca no tuviera estación."""
    _cuenca(gauge_id); _modelo(modelo)
    s = almacen.serie(gauge_id, modelo, como, desde, hasta)
    if formato == "csv":
        return Response(s.to_csv(index=False, date_format="%Y-%m-%d"), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="caudal_{gauge_id}_{modelo}_{como}.csv"'})
    out = {"gauge_id": gauge_id, "modelo": modelo, "como": como, "unidad": "mm/día", "n": len(s),
           "fecha": s.Fecha.dt.strftime("%Y-%m-%d").tolist(), "q_obs": [_o(x) for x in s.q_obs], "q_est": [_o(x) for x in s.q_est]}
    if "lluvia" in s:
        out["lluvia"] = [_o(x) for x in s.lluvia]
    return out


@app.get("/cuencas/{gauge_id}/metricas")
def metricas_cuenca(gauge_id: str):
    """Eficiencia (NSE, KGE) y error (RMSE, MAE en mm/día) de cada modelo, con la cuenca vista y no vista."""
    _cuenca(gauge_id)
    return [{k: _o(v) for k, v in r.items()} for r in almacen.metricas_de(gauge_id).to_dict("records")]


@app.get("/cuencas/{gauge_id}/volumen-mensual")
def volumen_mensual(gauge_id: str, modelo: str, como: Como = "no_vista"):
    """Volumen mensual [m³] observado y estimado, y el error de volumen mensual (KPI 1)."""
    _cuenca(gauge_id); _modelo(modelo)
    m, evm = almacen.volumen_mensual(gauge_id, modelo, como)
    return {"gauge_id": gauge_id, "modelo": modelo, "como": como, "EVM": evm, "cumple_meta": None if evm is None else evm <= METAS["KPI1_EVM_max"],
            "meses": m.to_dict("records")}


@app.get("/cuencas/{gauge_id}/alertas")
def alertas(gauge_id: str, modelo: str, como: Como = "no_vista", k: float = Query(1.0, gt=0, le=3)):
    """Días de alerta de creciente (caudal estimado sobre k · percentil 95) y su recall y precisión (KPI 2)."""
    _cuenca(gauge_id); _modelo(modelo)
    res, s = almacen.alertas(gauge_id, modelo, como, k)
    dias = s[s.alerta].Fecha.dt.strftime("%Y-%m-%d").tolist() if res else []
    return {"gauge_id": gauge_id, "modelo": modelo, "como": como, "resumen": res, "dias_alerta": dias}


@app.get("/modelos")
def modelos(como: Como = "no_vista"):
    """Mediana nacional de NSE, KGE, RMSE y MAE de cada modelo (por cuenca, resumidas con la mediana)."""
    _datos()
    return {"como": como, "descripcion": COMO[como], "modelos": almacen.resumen_modelos(como)}


@app.get("/metricas")
def metricas_todas(modelo: str, como: Como = "no_vista"):
    """Métricas de todas las cuencas para un modelo (la usa el mapa, en una sola llamada)."""
    _datos(); _modelo(modelo)
    m = almacen.metricas[(almacen.metricas.modelo == modelo) & (almacen.metricas.evaluacion == como)]
    return [{k: _o(v) for k, v in r.items()} for r in m[["gauge_id", "NSE", "KGE", "RMSE", "MAE"]].to_dict("records")]


@app.get("/diagnostico")
def diagnostico(modelo: str, como: Como = "no_vista"):
    """Por cuenca: por qué falla el modelo (correlación, variabilidad, sesgo, picos, estiajes y enlace lluvia-caudal)."""
    _datos(); _modelo(modelo)
    return [{k: _o(v) for k, v in f.items()} for f in almacen.diagnostico(modelo, como)]


@app.get("/confusion")
def confusion(modelo: str, como: Como = "no_vista"):
    """Matriz de confusión de las alertas de creciente de todas las cuencas juntas."""
    _datos(); _modelo(modelo)
    return almacen.confusion(modelo, como)


@app.get("/kpis")
def kpis(modelo: str, como: Como = "no_vista"):
    """P1 / P2 y KPIs de negocio de un modelo, con sus metas. El valor esperado de KPI 2 queda vacío hasta validar los costos."""
    _datos(); _modelo(modelo)
    return {"metas": METAS, "resultado": almacen.kpis(modelo, como)}

