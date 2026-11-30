"""Pruebas de la API con datos sintéticos de prueba (solo viven aquí, en una carpeta temporal; la aplicación no los incluye).

Desde app/api/:  python -m pytest ../tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))
import main  # noqa: E402
from almacen import Almacen  # noqa: E402


def datos_sinteticos(ruta):
    """3 cuencas, 3 años de días; 'Perfecto' copia lo observado y 'Doble' lo duplica."""
    rng = np.random.default_rng(0)
    fechas = pd.date_range("2010-01-01", "2012-12-31")
    filas = []
    for g, area in (("11000001", 100.0), ("11000002", 500.0), ("21000003", 50.0)):
        q = rng.gamma(2, 1.5, len(fechas)).astype("float64")
        filas.append(pd.DataFrame({"gauge_id": g, "Fecha": fechas, "q_obs": q, "Perfecto__vista": q, "Perfecto__no_vista": q,
                                   "Doble__vista": 2 * q, "Doble__no_vista": 2 * q}))
    pd.concat(filas).to_csv(ruta / "predicciones.csv.gz", index=False)
    pd.DataFrame({"gauge_id": ["11000001", "11000002", "21000003"], "region": ["Caribe", "Caribe", "Orinoco"],
                  "lat": [10.0, 9.5, 5.0], "lon": [-74.0, -74.5, -72.0], "area_km2": [100.0, 500.0, 50.0],
                  "umbral_p95": [6.0, 6.0, 6.0], "calidad": ["alta", "baja", "media"], "dias_validos": [1000, 800, 900],
                  "aviso": ["", "Confianza baja", ""]}).to_csv(ruta / "cuencas.csv", index=False)
    pd.DataFrame([{"gauge_id": g, "modelo": m, "evaluacion": e, "NSE": n, "KGE": n, "RMSE": 1.0, "MAE": 0.8}
                  for g in ("11000001", "11000002", "21000003") for m, n in (("Perfecto", 1.0), ("Doble", 0.2)) for e in ("vista", "no_vista")]
                 ).to_csv(ruta / "metricas_cuenca.csv", index=False)


@pytest.fixture
def vacio(tmp_path):
    main.almacen = Almacen(tmp_path)
    return TestClient(main.app)


@pytest.fixture
def cliente(tmp_path):
    datos_sinteticos(tmp_path)
    main.almacen = Almacen(tmp_path)
    return TestClient(main.app)


def test_sin_datos_no_inventa_nada(vacio):
    assert vacio.get("/salud").json()["datos_disponibles"] is False
    assert vacio.get("/cuencas").json() == []
    assert vacio.get("/metas").json()["P2_NSE"] == 0.5
    for ruta in ("/cuencas/11000001", "/modelos", "/kpis?modelo=Perfecto"):
        assert vacio.get(ruta).status_code == 503


def test_con_datos(cliente):
    s = cliente.get("/salud").json()
    assert s["datos_disponibles"] and s["cuencas"] == 3 and "Perfecto" in s["modelos"]
    assert len(cliente.get("/cuencas").json()) == 3
    assert len(cliente.get("/cuencas", params={"region": "Orinoco"}).json()) == 1
    assert cliente.get("/cuencas/99").status_code == 404
    assert cliente.get("/cuencas/11000001/serie", params={"modelo": "Nada"}).status_code == 404


def test_serie_y_descarga(cliente):
    r = cliente.get("/cuencas/11000001/serie", params={"modelo": "Perfecto", "como": "vista", "desde": "2011-01-01", "hasta": "2011-01-31"}).json()
    assert r["n"] == 31 and r["unidad"] == "mm/día" and r["q_obs"] == r["q_est"]
    csv = cliente.get("/cuencas/11000001/serie", params={"modelo": "Perfecto", "formato": "csv"})
    assert csv.headers["content-type"].startswith("text/csv") and csv.text.splitlines()[0] == "Fecha,q_obs,q_est"


def test_volumen_mensual_y_evm(cliente):
    perfecto = cliente.get("/cuencas/11000002/volumen-mensual", params={"modelo": "Perfecto"}).json()
    doble = cliente.get("/cuencas/11000002/volumen-mensual", params={"modelo": "Doble"}).json()
    assert perfecto["EVM"] == pytest.approx(0) and perfecto["cumple_meta"] is True
    assert doble["EVM"] == pytest.approx(1.0) and doble["cumple_meta"] is False      # estimar el doble es un error de 100 %
    m = perfecto["meses"][0]
    assert m["V_obs"] > 0 and m["dias"] >= 25
    # 1 mm sobre 1 km² son 1000 m³: el volumen del mes debe ser Σ q · área · 1000
    s = cliente.get("/cuencas/11000002/serie", params={"modelo": "Perfecto"}).json()
    primer_mes = sum(q for f, q in zip(s["fecha"], s["q_obs"]) if f.startswith(perfecto["meses"][0]["mes"]))
    assert m["V_obs"] == pytest.approx(primer_mes * 500.0 * 1000)


def test_alertas(cliente):
    p = cliente.get("/cuencas/11000001/alertas", params={"modelo": "Perfecto"}).json()["resumen"]
    assert p["recall"] == pytest.approx(1) and p["precision"] == pytest.approx(1) and p["falsas_alarmas"] == 0
    d = cliente.get("/cuencas/11000001/alertas", params={"modelo": "Doble"}).json()["resumen"]
    assert d["recall"] == pytest.approx(1) and d["precision"] < 1 and d["falsas_alarmas"] > 0   # el doble avisa de más
    assert cliente.get("/cuencas/11000001/alertas", params={"modelo": "Perfecto", "k": 0}).status_code == 422


def test_modelos_y_kpis(cliente):
    m = cliente.get("/modelos", params={"como": "no_vista"}).json()["modelos"]
    assert {x["modelo"]: x["NSE"] for x in m} == {"Perfecto": 1.0, "Doble": 0.2}
    k = cliente.get("/kpis", params={"modelo": "Perfecto"}).json()
    assert k["resultado"]["KPI1_pct_cuencas_EVM_menor_15"] == pytest.approx(100.0)
    assert k["resultado"]["KPI2_valor_esperado"] is None         # no se inventa: faltan los costos del documento
    assert k["metas"]["KPI1_pct_cuencas"] == 70.0
    assert len(cliente.get("/metricas", params={"modelo": "Doble"}).json()) == 3
