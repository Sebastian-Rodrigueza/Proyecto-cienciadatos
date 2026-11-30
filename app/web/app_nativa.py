"""Caudal-COL: aplicación web en Streamlit (tercer componente del producto: modelo, API REST con FastAPI y esta interfaz).

Consulta la API (variable API_URL, por defecto http://localhost:8000): mapa de cuencas, serie estimada y observada con lluvia, indicadores con sus metas,
comparación de modelos y descarga de datos. Sin datos cargados en la API muestra la misma estructura con marcadores x,xx.
El aspecto (tarjetas, KPI, tablas, tipografía) se logra con HTML y CSS inyectados (ver estilo.py); los controles y las gráficas son de Streamlit y Plotly.

Respaldo: la interfaz hecha solo con controles de Streamlit y Plotly (la principal es app.py, que muestra la página HTML).
Uso:  streamlit run app_nativa.py        (desde app/web/)       Docker:  docker compose up --build        (desde app/)
"""
import os
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

from estilo import CSS, LOGO

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
COLOR = {"Magdalena-Cauca": "#2a78d6", "Caribe": "#eb6834", "Orinoco": "#1baf7a", "Pacífico": "#eda100", "Amazonas": "#e87ba4"}
ORDEN = list(COLOR)
COLOR_MOD = {"Ridge": "#8b9099", "Random Forest": "#1baf7a", "Gradient boosting": "#2a78d6", "LSTM": "#eda100",
             "Gradient boosting v2": "#0e9aa7", "LSTM v3 global": "#9b59b6", "LSTM v3 ajustado": "#d62728"}
ETIQUETA = {"Ridge": "Ridge · línea base", "Random Forest": "Random Forest · v1", "Gradient boosting": "Gradient boosting · v1", "LSTM": "LSTM Keras · v1",
            "Gradient boosting v2": "Gradient boosting con pesos · v2", "LSTM v3 global": "LSTM global · v3", "LSTM v3 ajustado": "LSTM ajustado por región · v3"}
DESCR_MOD = {"Ridge": "regresión lineal con regularización · línea base", "Random Forest": "bosque aleatorio", "Gradient boosting": "árboles potenciados",
             "LSTM": "red recurrente regional (Keras, CPU) · ventanas de 365 días", "Gradient boosting v2": "Gradient boosting con pesos por cuenca, tras ocho cambios de objetivo, variables, capacidad y región",
             "LSTM v3 global": "LSTM en GPU preentrenado con todas las cuencas", "LSTM v3 ajustado": "el global con un ajuste fino por región"}
et = lambda m: ETIQUETA.get(m, m)
BASE = "Ridge"
TILES = {"Satélite": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
         "Topográfico": "https://a.tile.opentopomap.org/{z}/{x}/{y}.png"}

st.set_page_config(page_title="Caudal-COL", page_icon="💧", layout="wide", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(LOGO, unsafe_allow_html=True)


# ------------------------------------------------------------------ utilidades
def fmt(x, d=2):
    return "x,xx" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}".replace(".", ",")


def miles(x):
    return "x,xx" if x is None else f"{round(x):,}".replace(",", ".")


def pct(x, d=0):
    return "x,xx" if x is None else fmt(100 * x, d) + " %"


def api(ruta, **params):
    r = requests.get(API_URL + ruta, params={k: v for k, v in params.items() if v is not None}, timeout=60)
    if r.status_code != 200:
        try:
            raise RuntimeError(r.json().get("detail", r.text))
        except ValueError:
            raise RuntimeError(r.text)
    return r.text if params.get("formato") == "csv" else r.json()


@st.cache_data(ttl=300, show_spinner=False)
def get(ruta, **params):
    return api(ruta, **params)


@st.cache_data(ttl=300, show_spinner=False)
def metricas_modelo(modelo, como):
    return pd.DataFrame(get("/metricas", modelo=modelo, como=como)).set_index("gauge_id")


@st.cache_resource(show_spinner=False)
def geojson():
    """Polígonos de las cuencas con las coordenadas a 3 decimales (unos 100 m): la figura pesa mucho menos."""
    try:
        geo = get("/geojson")
    except RuntimeError:
        return None
    redondear = lambda c: [round(c[0], 3), round(c[1], 3)] if isinstance(c[0], (int, float)) else [redondear(x) for x in c]
    for f in geo["features"]:
        f["geometry"]["coordinates"] = redondear(f["geometry"]["coordinates"])
    return geo


def kpi(et, v, pie="", meta=None, barra=None, cumple=None, ayuda=None):
    sello = "" if cumple is None else f'<span class="etiq {"si" if cumple else "no"}">{"✓ cumple" if cumple else "✕ no cumple"}</span>'
    b = "" if barra is None else f'<div class="barra"><i style="width:{min(max(barra, 0), 1) * 100:.1f}%"></i>' + (f'<u style="left:{min(max(meta, 0), 1) * 100:.1f}%"></u>' if meta is not None else "") + "</div>"
    ay = f'<span class="ayuda" title="{ayuda}">?</span>' if ayuda else ""
    gris = " gris" if v in ("x,xx", "—") else ""
    return f'<div class="kpi"><div class="et">{et}{ay}</div><div class="v{gris}">{v}</div><div class="pie-k">{pie}{sello}</div>{b}</div>'


def fila_kpis(items):
    for col, html in zip(st.columns(len(items), gap="small"), items):
        col.markdown(html, unsafe_allow_html=True)
    st.markdown('<div style="height:6px"></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ estado de la API
try:
    salud = api("/salud")
except Exception as e:
    st.error(f"No se pudo contactar la API en {API_URL}: {e.__class__.__name__}. Verifique que esté corriendo (uvicorn main:app, o docker compose up).")
    st.stop()
CON_DATOS = salud["datos_disponibles"]
try:
    metas = get("/metas")
except RuntimeError:
    metas = {}
if not CON_DATOS:
    st.markdown('<div class="banner"><b>Sin datos todavía.</b> La API está activa pero no tiene cuencas ni estimaciones cargadas. Genere <code>datos_app/</code> con '
                '<code>python app/scripts/exportar_datos_app.py</code>. Mientras tanto se muestra la estructura de la aplicación con marcadores <b>x,xx</b>.</div>', unsafe_allow_html=True)

modelos = [m for m in ETIQUETA if m in salud["modelos"]] + [m for m in salud["modelos"] if m not in COLOR_MOD]
cuencas = pd.DataFrame(get("/cuencas")).set_index("gauge_id", drop=False) if CON_DATOS else pd.DataFrame()

tab_c, tab_m, tab_x = st.tabs(["Cuenca", "Resultados por modelo", "Método y límites"])

# ================================================================== CUENCA
with tab_c:
    if CON_DATOS:
        st.session_state.setdefault("modelo", "Gradient boosting" if "Gradient boosting" in modelos else modelos[-1])
        st.session_state.setdefault("no_aforada", True)
        if "_click" in st.session_state:                       # clic en el mapa de la ejecución anterior
            st.session_state["cuenca"], st.session_state["region"] = st.session_state.pop("_click"), "Todas (" + str(len(cuencas)) + ")"
        if "cuenca" not in st.session_state:                   # cuenca inicial: la de NSE más cercano a la mediana (ni la mejor ni la peor)
            mm = metricas_modelo(st.session_state["modelo"], "no_vista").NSE.dropna()
            st.session_state["cuenca"] = (mm - mm.median()).abs().idxmin()
    col_f, col_c = st.columns([1, 3.4], gap="medium")

    # ---------------------------------------------------------------- filtros y calidad
    with col_f:
        with st.container(key="card_filtros"):
            st.markdown('<div class="card-t">Filtros</div>', unsafe_allow_html=True)
            if CON_DATOS:
                n = lambda r: int((cuencas.region == r).sum())
                opciones_r = [f"Todas ({len(cuencas)})"] + [f"{r} ({n(r)})" for r in ORDEN if n(r)]
                st.session_state.setdefault("region", opciones_r[0])
                region_sel = st.selectbox("Región", opciones_r, key="region")
                filtradas = cuencas if region_sel.startswith("Todas") else cuencas[cuencas.region == region_sel.split(" (")[0]]
                if st.session_state.get("cuenca") not in filtradas.index:
                    st.session_state["cuenca"] = filtradas.index[0]
                gid = st.selectbox("Cuenca", list(filtradas.index), key="cuenca", format_func=lambda g: f"{g} · {miles(cuencas.loc[g, 'area_km2'])} km²")
                modelo = st.selectbox("Modelo", modelos, key="modelo", format_func=et)
                st.toggle("Ver como cuenca no aforada", key="no_aforada", help="Usa la estimación hecha dejando la cuenca fuera del entrenamiento: la que corresponde a una cuenca sin estación")
                como = "no_vista" if st.session_state["no_aforada"] else "vista"
                st.markdown(f'<div class="nota">{"La cuenca se dejó fuera del entrenamiento: así se estima una cuenca sin estación." if como == "no_vista" else "La cuenca estuvo en el entrenamiento; se evalúa en días posteriores."}</div>', unsafe_allow_html=True)
                csv = get(f"/cuencas/{gid}/serie", modelo=modelo, como=como, formato="csv")
                st.download_button("⬇ Descargar serie (CSV)", csv, file_name=f"caudal_{gid}_{modelo}_{como}.csv".replace(" ", "_"), mime="text/csv")
            else:
                st.selectbox("Región", ["Sin datos"], disabled=True); st.selectbox("Cuenca", ["Sin datos"], disabled=True); st.selectbox("Modelo", ["Sin datos"], disabled=True)
                st.toggle("Ver como cuenca no aforada", value=True, disabled=True)
                st.download_button("⬇ Descargar serie (CSV)", "", disabled=True)
                gid = modelo = como = None
        with st.container(key="card_calidad"):
            st.markdown('<div class="card-t">Calidad del registro</div>', unsafe_allow_html=True)
            if CON_DATOS:
                info = get(f"/cuencas/{gid}")
                fila = lambda t, v: f"<div><span>{t}</span><b>{v}</b></div>"
                u = info.get("umbral_p95")
                dl = (fila("Región", info["region"]) + fila("Área de la cuenca", f"{miles(info['area_km2'])} km²") + fila("Días con caudal válido", miles(info.get("dias_validos")))
                      + (fila("Cobertura del registro", pct(info["cobertura"], 1)) if info.get("cobertura") is not None else "") + fila("Umbral de creciente (p95)", "x,xx" if u is None else f"{fmt(u)} mm/día"))
                k = info.get("calidad") or "media"
                if info.get("aviso") and k == "alta":
                    k = "media"                                       # el registro es bueno, pero la región tiene pocas cuencas
                txt = info.get("aviso") or {"alta": f"Registro con buena cobertura: {miles(info.get('dias_validos'))} días con caudal válido.",
                                            "media": "Cobertura intermedia: las métricas pueden variar según qué días falten.", "baja": "Registro con poca información: tome la estimación con cautela."}[k]
                sello = {"alta": "Confianza alta", "media": "Confianza media", "baja": "Confianza baja"}[k]
                st.markdown(f'<div class="dl">{dl}</div><div class="aviso {k}"><b>Aviso de confianza · {sello}</b>{txt}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="dl">' + "".join(f"<div><span>{t}</span><b>x,xx</b></div>" for t in ["Región", "Área de la cuenca", "Días con caudal válido", "Cobertura del registro", "Umbral de creciente (p95)"])
                            + '</div><div class="aviso"><b>Aviso de confianza</b>Aparecerá cuando haya una cuenca seleccionada.</div>', unsafe_allow_html=True)

    # ---------------------------------------------------------------- mapa, KPI y serie
    with col_c:
        with st.container(key="card_mapa"):
            h1, h2 = st.columns([3, 2])
            h1.markdown('<div class="card-t" style="margin-top:6px">Mapa de cuencas</div>', unsafe_allow_html=True)
            with h2:
                modo = st.segmented_control("Color del mapa", ["Región", "NSE"], default="Región", key="modo_mapa", label_visibility="collapsed") or "Región"
            base_mapa = st.segmented_control("Mapa base", ["Satélite", "Topográfico", "Claro"], default="Satélite", key="base_mapa", label_visibility="collapsed") or "Satélite"
            if CON_DATOS:
                @st.cache_data(ttl=600, show_spinner=False)
                def fig_mapa(modo, base_mapa, modelo, como):
                    cu, geo = cuencas, geojson()
                    nse = metricas_modelo(modelo, como).NSE.reindex(cu.index).clip(-1, 1)
                    f = go.Figure()
                    if geo is not None:
                        ids = [ft["properties"]["gauge_id"] for ft in geo["features"]]
                        if modo == "Región":
                            esc = [paso for k, r in enumerate(ORDEN) for paso in ([k / len(ORDEN), COLOR[r]], [(k + 1) / len(ORDEN), COLOR[r]])]
                            z = [ORDEN.index(cu.loc[g, "region"]) if g in cu.index else 0 for g in ids]
                            f.add_trace(go.Choroplethmap(geojson=geo, locations=ids, featureidkey="properties.gauge_id", z=z, zmin=-.5, zmax=len(ORDEN) - .5, colorscale=esc, showscale=False,
                                                         marker=dict(opacity=.42, line=dict(width=.8, color="white")), hoverinfo="skip"))
                        else:
                            f.add_trace(go.Choroplethmap(geojson=geo, locations=ids, featureidkey="properties.gauge_id", z=[nse.get(g, np.nan) for g in ids], zmin=-.5, zmax=.7, colorscale="RdYlGn",
                                                         colorbar=dict(title="NSE", thickness=10, len=.45, x=.99), marker=dict(opacity=.55, line=dict(width=.8, color="white")), hoverinfo="skip"))
                    col = [COLOR[r] for r in cu.region] if modo == "Región" else dict(color=nse.to_numpy(), colorscale="RdYlGn", cmin=-.5, cmax=.7)
                    marca = dict(size=9, color=col) if modo == "Región" else dict(size=9, **col)
                    f.add_trace(go.Scattermap(lat=cu.lat, lon=cu.lon, mode="markers", marker=marca, customdata=cu.gauge_id, name="Cuencas",
                                              text=[f"<b>{g}</b><br>{r}" + ("" if np.isnan(nse[g]) else f"<br>NSE {fmt(nse[g])}") for g, r in zip(cu.gauge_id, cu.region)], hovertemplate="%{text}<extra></extra>"))
                    capas = [] if base_mapa == "Claro" else [dict(sourcetype="raster", source=[TILES[base_mapa]], below="traces")]
                    f.update_layout(map=dict(style="carto-positron" if base_mapa == "Claro" else "white-bg", layers=capas, center=dict(lat=5.0, lon=-74.0), zoom=4.7), height=500,
                                    margin=dict(l=0, r=0, t=0, b=0), showlegend=False, clickmode="event+select")
                    return f

                fig = go.Figure(fig_mapa(modo, base_mapa, modelo, como))
                c = cuencas.loc[gid]
                fig.add_trace(go.Scattermap(lat=[c.lat], lon=[c.lon], mode="markers", marker=dict(size=24, color="#ffd23f"), hoverinfo="skip"))
                fig.add_trace(go.Scattermap(lat=[c.lat], lon=[c.lon], mode="markers", marker=dict(size=9, color=COLOR[c.region]), hoverinfo="skip"))
                ev = st.plotly_chart(fig, key="mapa", on_select="rerun", selection_mode="points", theme=None, config={"displaylogo": False, "scrollZoom": True})
                pts = (ev.selection.points if ev and getattr(ev, "selection", None) else [])
                click = next((p["customdata"][0] if isinstance(p.get("customdata"), (list, tuple)) else p.get("customdata") for p in pts if p.get("customdata")), None)
                if click and click != st.session_state.get("_ultimo_click"):
                    st.session_state["_ultimo_click"] = click
                    if click != gid:
                        st.session_state["_click"] = click
                        st.rerun()
                ley = "".join(f'<span><i style="background:{COLOR[r]}"></i>{r}</span>' for r in ORDEN) if modo == "Región" else f'<span>NSE −0,5</span><span class="escala"></span><span>0,7</span><span>· {et(modelo)}, {"cuenca no vista" if como == "no_vista" else "cuenca vista"}</span>'
            else:
                st.info("El mapa mostrará las cuencas, coloreadas por región o por NSE, cuando haya datos.")
                ley = "".join(f'<span><i style="background:{COLOR[r]}"></i>{r}</span>' for r in ORDEN)
            st.markdown(f'<div class="leyenda">{ley}<span style="margin-left:auto">Clic en una cuenca para verla</span></div>', unsafe_allow_html=True)

        # ---------------------------------------------------------- KPI de la cuenca
        mm = {}
        if CON_DATOS:
            filas_m = pd.DataFrame(get(f"/cuencas/{gid}/metricas"))
            sel = filas_m[filas_m.evaluacion == como].set_index("modelo")
            m_, b_ = (sel.loc[modelo] if modelo in sel.index else None), (sel.loc[BASE] if BASE in sel.index else None)
            al = get(f"/cuencas/{gid}/alertas", modelo=modelo, como=como)["resumen"]
        else:
            m_ = b_ = al = None
        meta_n = metas.get("P1_NSE" if como == "vista" else "P2_NSE", 0.7 if como == "vista" else 0.5)
        nse, kge = (None if m_ is None else float(m_.NSE)), (None if m_ is None else float(m_.KGE))
        mejora = None if (nse is None or b_ is None) else nse - float(b_.NSE)
        fila_kpis([
            kpi("NSE", fmt(nse), f"meta ≥ {fmt(meta_n)}", meta_n, None if nse is None else nse, None if nse is None else nse >= meta_n, "Eficiencia de Nash-Sutcliffe. 1 es perfecto; 0 o menos no mejora al caudal medio."),
            kpi("KGE", fmt(kge), f"meta ≥ {fmt(metas.get('P1_KGE', .7))}", metas.get("P1_KGE", .7), None if kge is None else kge, None if kge is None else kge >= metas.get("P1_KGE", .7), "Eficiencia de Kling-Gupta: combina correlación, variabilidad y sesgo."),
            kpi("Recall de crecientes", fmt(al and al["recall"]), f"{miles(al['verdaderos_positivos'] + al['no_detectadas'])} días de creciente" if al else "meta ≥ 0,70", metas.get("KPI2_recall", .7),
                al and al["recall"], None if not al or al["recall"] is None else al["recall"] >= metas.get("KPI2_recall", .7), "De los días sobre el percentil 95 observados, qué parte el modelo también pone sobre ese umbral."),
            kpi("Mejora vs. línea base", "x,xx" if mejora is None else ("+" if mejora >= 0 else "−") + fmt(abs(mejora)), "NSE modelo frente a la línea base" if mejora is None else f"NSE {fmt(nse)} frente a {fmt(float(b_.NSE))} de la línea base", ayuda="NSE del modelo menos el NSE de la regresión lineal en esta cuenca.")])

        # ---------------------------------------------------------- serie diaria
        with st.container(key="card_serie"):
            s1, s2 = st.columns([3, 2])
            s1.markdown('<div class="card-t" style="margin-top:6px">Caudal diario de la cuenca</div>', unsafe_allow_html=True)
            with s2:
                unidad = st.segmented_control("Unidad", ["mm/día", "m³/s"], default="mm/día", key="unidad", label_visibility="collapsed") or "mm/día"
            if CON_DATOS:
                S = get(f"/cuencas/{gid}/serie", modelo=modelo, como=como)
                B = S if modelo == BASE else (get(f"/cuencas/{gid}/serie", modelo=BASE, como=como) if BASE in modelos else None)
                f_u = cuencas.loc[gid, "area_km2"] / 86.4 if unidad == "m³/s" else 1.0
                d = pd.DataFrame({"obs": S["q_obs"], "est": S["q_est"], **({"lluvia": S["lluvia"]} if "lluvia" in S else {})}, index=pd.to_datetime(S["fecha"])).asfreq("D")
                dbase = pd.Series(B["q_est"], index=pd.to_datetime(B["fecha"])).asfreq("D") if B is not None else None
                fmin, fmax = d.index.min().date(), d.index.max().date()
                clave = (gid, modelo, como)
                if st.session_state.get("_dia_clave") != clave or not (fmin <= st.session_state.get("dia", fmax) <= fmax):
                    st.session_state["_dia_clave"], st.session_state["dia"] = clave, fmax
                def mover(n):
                    st.session_state["dia"] = min(max(st.session_state["dia"] + timedelta(days=n), fmin), fmax)
                nav = st.columns([.6, 3, .8, .8, 2, 5], vertical_alignment="center")
                nav[0].markdown('<div class="nota" style="margin:0">Día</div>', unsafe_allow_html=True)
                dia = nav[1].date_input("Día", min_value=fmin, max_value=fmax, key="dia", format="DD/MM/YYYY", label_visibility="collapsed")
                nav[2].button("‹", key="ant", on_click=mover, args=(-1,)); nav[3].button("›", key="sig", on_click=mover, args=(1,))
                nav[4].button("Último día", key="ult", on_click=lambda: st.session_state.update(dia=fmax))
                ts = pd.Timestamp(dia)
                val = lambda s: (None if s is None or ts not in s.index or pd.isna(s[ts]) else float(s[ts]) * f_u)
                o, e, b = val(d.obs), val(d.est), val(dbase)
                u = " " + unidad
                err = "—" if o is None or e is None else f"{'+' if e - o >= 0 else '−'}{fmt(abs(e - o))}{u}" + (f" · {'+' if e - o >= 0 else '−'}{fmt(abs(100 * (e - o) / o), 0)} %" if o > 0 else "")
                st.markdown(f'<div class="dia-vals"><div><span>Observado</span><b>{"sin dato" if o is None else fmt(o) + u}</b></div><div><span>{et(modelo)}</span><b class="az">{"—" if e is None else fmt(e) + u}</b></div>'
                            f'<div><span>Línea base</span><b>{"—" if b is None else fmt(b) + u}</b></div><div><span>Error del modelo</span><b>{err}</b></div></div>'
                            f'<div class="nota">{"El modelo nunca vio esta cuenca: la estimación es la de una cuenca no aforada." if como == "no_vista" else "La cuenca estuvo en el entrenamiento; el día pertenece al periodo de prueba."}</div>', unsafe_allow_html=True)
                con_lluvia = "lluvia" in d
                fg = make_subplots(rows=2 if con_lluvia else 1, cols=1, shared_xaxes=True, vertical_spacing=.03, row_heights=[.17, .83] if con_lluvia else [1])
                r_q = 2 if con_lluvia else 1
                if con_lluvia:
                    fg.add_trace(go.Bar(x=d.index, y=d.lluvia, marker_color="#8db7ea", name="Lluvia", hovertemplate="%{y:.1f} mm<extra>Lluvia</extra>"), row=1, col=1)
                    fg.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=10), row=1, col=1)
                if dbase is not None and modelo != BASE:
                    fg.add_trace(go.Scatter(x=dbase.index, y=dbase * f_u, name="Línea base (regresión lineal)", line=dict(color="#aeb3bc", width=1.1)), row=r_q, col=1)
                fg.add_trace(go.Scatter(x=d.index, y=d.obs * f_u, name="Observado", line=dict(color="#111", width=1.3)), row=r_q, col=1)
                fg.add_trace(go.Scatter(x=d.index, y=d.est * f_u, name=f"Estimado · {et(modelo)}", line=dict(color="#2a78d6", width=1.4, dash="dash")), row=r_q, col=1)
                p95 = cuencas.loc[gid, "umbral_p95"]
                if pd.notna(p95):
                    fg.add_hline(y=p95 * f_u, line=dict(color="#555", width=1.2, dash="dot"), annotation_text="umbral de creciente (p95)", annotation_position="top left", annotation_font=dict(size=11, color="#555"), row=r_q, col=1)
                fg.add_vline(x=ts, line=dict(color="#111", width=1.6))
                ini = max(d.index.min(), d.index.max() - pd.Timedelta(days=730))
                fg.update_xaxes(range=[ini, d.index.max()], rangeslider=dict(visible=True, thickness=.06), row=r_q, col=1)
                fg.update_xaxes(tickformat="%m/%Y", row=r_q, col=1)
                fg.update_yaxes(title_text=f"Caudal ({unidad})", title_standoff=14, gridcolor="#eef0f3", rangemode="tozero", row=r_q, col=1)
                fg.update_layout(height=560, margin=dict(l=24, r=10, t=10, b=10), plot_bgcolor="#fff", paper_bgcolor="#fff", hovermode="x unified", legend=dict(orientation="h", y=1.07, x=0), font=dict(family="Geist, sans-serif", color="#333"))
                st.plotly_chart(fg, key="serie", theme=None, config={"displaylogo": False})
            else:
                st.markdown('<div class="dia-vals">' + "".join(f"<div><span>{t}</span><b>x,xx</b></div>" for t in ["Observado", "Estimado", "Línea base", "Error del modelo"]) + "</div>", unsafe_allow_html=True)
                st.info("Aquí se mostrará la serie estimada junto con la observada, la lluvia, el umbral de creciente y el selector de día.")

# ================================================================== RESULTADOS POR MODELO
with tab_m:
    st.markdown('<div class="h-grande">Resultados por modelo</div><div class="sub">Medianas entre cuencas. Las metas son las comprometidas en la propuesta. Para una cuenca sin estación vale la evaluación con la cuenca fuera del entrenamiento.</div>', unsafe_allow_html=True)
    como_g = {"Cuencas sin estación (no vistas)": "no_vista", "Cuencas con estación (vistas)": "vista"}[st.segmented_control("Evaluación", ["Cuencas sin estación (no vistas)", "Cuencas con estación (vistas)"], default="Cuencas sin estación (no vistas)", key="como_g", label_visibility="collapsed") or "Cuencas sin estación (no vistas)"]
    if CON_DATOS:
        meta_g = metas.get("P1_NSE", .7) if como_g == "vista" else metas.get("P2_NSE", .5)
        res = pd.DataFrame(get("/modelos", como=como_g)["modelos"]).set_index("modelo")
        mejor = res.NSE.idxmax(); kp = get("/kpis", modelo=mejor, como=como_g)["resultado"]
        todas = {m: metricas_modelo(m, como_g) for m in res.index}
        nse_m = todas[mejor].NSE; cumplen = int((nse_m >= meta_g).sum()); k1 = kp.get("KPI1_pct_cuencas_EVM_menor_15")
        fila_kpis([kpi("Cuencas evaluadas", miles(res.loc[mejor, "cuencas"]), f"de {miles(len(cuencas))} cuencas del modelo"),
                   kpi(f"NSE mediano · {et(mejor)}", fmt(res.loc[mejor, "NSE"]), f"meta ≥ {fmt(meta_g)}", meta_g, res.loc[mejor, "NSE"], res.loc[mejor, "NSE"] >= meta_g),
                   kpi(f"KGE mediano · {et(mejor)}", fmt(res.loc[mejor, "KGE"]), "meta ≥ 0,70" if como_g == "vista" else "sin meta para cuencas no vistas", .7, res.loc[mejor, "KGE"], (res.loc[mejor, "KGE"] >= .7) if como_g == "vista" else None),
                   kpi(f"Cuencas con NSE ≥ {fmt(meta_g)}", miles(cumplen), f"{pct(cumplen / nse_m.notna().sum())} de las cuencas evaluadas"),
                   kpi("Error de volumen mensual ≤ 15 %", "x,xx" if k1 is None else fmt(k1, 0) + " %", "meta ≥ 70 % de cuencas", .7, (k1 or 0) / 100, None if k1 is None else k1 >= 70, "KPI 1: porcentaje de cuencas con error de volumen mensual menor o igual a 15 %. Meta: 70 % de las cuencas.")])
        g1, g2 = st.columns(2, gap="medium")
        with g1.container(key="card_tabla"):
            st.markdown('<div class="card-t">Resumen por modelo</div><div class="sub">Medianas entre cuencas. En verde, el mejor modelo de cada columna.</div>', unsafe_allow_html=True)
            mejores = {"NSE": res.NSE.max(), "KGE": res.KGE.max(), "RMSE": res.RMSE.min(), "MAE": res.MAE.min()}
            filas = "".join(f'<tr><td><b>{et(m)}</b><small>{DESCR_MOD.get(m, "")} · {miles(r.cuencas)} cuencas</small></td>' + "".join(f'<td class="{"mejor" if r[k] == mejores[k] else ""}">{fmt(r[k])}{"<small>mm/día</small>" if k in ("RMSE", "MAE") else ""}</td>' for k in mejores) + "</tr>" for m, r in res.iterrows())
            st.markdown(f'<table class="t"><thead><tr><th>Modelo</th><th>NSE</th><th>KGE</th><th>RMSE</th><th>MAE</th></tr></thead><tbody>{filas}<tr class="meta"><td>Meta comprometida</td><td>≥ {fmt(meta_g)}</td><td>{"≥ 0,70" if como_g == "vista" else "—"}</td><td>—</td><td>—</td></tr></tbody></table>', unsafe_allow_html=True)
        with g2.container(key="card_ecdf"):
            st.markdown('<div class="card-t">Distribución del NSE entre cuencas</div><div class="sub">Fracción acumulada de cuencas con NSE menor o igual a cada valor. Más a la derecha es mejor.</div>', unsafe_allow_html=True)
            fe = go.Figure()
            for m in res.index:
                v = np.sort(todas[m].NSE.dropna().clip(-1, 1).to_numpy())
                fe.add_trace(go.Scatter(x=v, y=100 * np.arange(1, len(v) + 1) / len(v), mode="lines", line=dict(shape="hv", width=2, color=COLOR_MOD.get(m, "#555")), name=f"{et(m)} (mediana {fmt(res.loc[m, 'NSE'])})"))
            fe.add_vline(x=meta_g, line=dict(dash="dash", color="#555"), annotation_text=f"meta {fmt(meta_g)}", annotation_font=dict(color="#555"))
            fe.update_layout(height=400, margin=dict(l=56, r=14, t=100, b=52), xaxis=dict(range=[-1, 1], title="NSE por cuenca (recortado a −1)", showgrid=False), yaxis=dict(range=[0, 100], ticksuffix=" %", gridcolor="#eef0f3"),
                             plot_bgcolor="#fff", paper_bgcolor="#fff", legend=dict(orientation="h", y=1.02, yanchor="bottom", font=dict(size=11)), font=dict(family="Geist, sans-serif"))
            st.plotly_chart(fe, key="ecdf", theme=None, config={"displaylogo": False})
        with st.container(key="card_region"):
            st.markdown(f'<div class="card-t">NSE de {et(mejor)} por región</div><div class="sub">Cada punto es una cuenca; la raya es la mediana de la región. Pase el cursor para ver la cuenca.</div>', unsafe_allow_html=True)
            rng = np.random.default_rng(0); fr = go.Figure(); regs = [r for r in ORDEN if (cuencas.region == r).any()]
            for yi, r in enumerate(regs):
                v = nse_m[[g for g in nse_m.index if cuencas.loc[g, "region"] == r]].dropna()
                fr.add_trace(go.Scatter(x=v.clip(-1, 1), y=yi + rng.uniform(-.3, .3, len(v)), mode="markers", marker=dict(size=8, color=COLOR[r], opacity=.8), text=[f"{g}<br>NSE {fmt(x)}" for g, x in v.items()], hovertemplate="%{text}<extra></extra>", showlegend=False))
                fr.add_trace(go.Scatter(x=[float(np.clip(v.median(), -1, 1))], y=[yi], mode="markers", marker=dict(symbol="line-ns", size=26, line=dict(width=3, color="#111")), hovertemplate=f"Mediana de {r}: {fmt(v.median())}<extra></extra>", showlegend=False))
            fr.add_vline(x=meta_g, line=dict(dash="dash", color="#555"), annotation_text=f"meta {fmt(meta_g)}")
            fr.update_layout(height=400, margin=dict(l=190, r=20, t=24, b=52), xaxis=dict(range=[-1, 1], title="NSE (recortado a −1)", gridcolor="#eef0f3"),
                             yaxis=dict(tickvals=list(range(len(regs))), ticktext=[f"{r} ({int((cuencas.region == r).sum())})" for r in regs], autorange="reversed", showgrid=False), plot_bgcolor="#fff", paper_bgcolor="#fff", font=dict(family="Geist, sans-serif"))
            st.plotly_chart(fr, key="graf_region", theme=None, config={"displaylogo": False})
    else:
        fila_kpis([kpi(t, "x,xx", "sin datos") for t in ["Cuencas evaluadas", "NSE mediano", "KGE mediano", "Cuencas con NSE ≥ meta", "Error de volumen mensual ≤ 15 %"]])
        st.info("La tabla de modelos, la distribución del NSE y el NSE por región aparecerán cuando haya modelos con resultados.")

# ================================================================== MÉTODO Y LÍMITES
with tab_x:
    st.markdown('<div class="h-grande">Método y límites</div>', unsafe_allow_html=True)
    with st.container(key="card_metodo"):
        st.markdown("""<div class="prosa">
<h3>Qué se estima</h3><p>El <b>caudal específico diario</b> q [mm/día] = Q · 86,4 / área, de 248 cuencas de CAMELS-COL (Colombia). Se expresa también en m³/s con Q = q · área / 86,4. <b>El modelo no recibe caudal observado como entrada</b>, ni nada derivado de él: debe poder estimar donde no hay estación.</p>
<h3>Qué entra al modelo</h3><p>Lluvia, temperatura, evapotranspiración potencial y estacionalidad diarias, acumulados de lluvia de 3 a 90 días y 53 atributos físicos de la cuenca. Los modelos de árboles y la regresión lineal usan acumulados; el LSTM usa ventanas de 365 días.</p>
<h3>Versiones de los modelos</h3><ul><li><b>v1:</b> Ridge (línea base), Random Forest, Gradient boosting y un LSTM de Keras, con los datos tal como salen de la preparación.</li>
<li><b>v2:</b> Gradient boosting con pesos por cuenca, tras probar ocho cambios de objetivo, variables, capacidad y región; ninguno mueve el resultado.</li>
<li><b>v3:</b> LSTM entrenado en GPU y preentrenado con todas las cuencas, en dos formas: global y ajustado por región.</li></ul>
<h3>Cómo se evalúa</h3><ul><li><b>Cuencas con estación:</b> el último 20 % de los días de cada cuenca queda fuera del entrenamiento (partición cronológica 60/20/20 por cuenca).</li>
<li><b>Cuencas sin estación:</b> validación cruzada espacial de 5 particiones; la cuenca evaluada nunca estuvo en el entrenamiento y las cuencas anidadas van juntas.</li>
<li><b>Métricas:</b> eficiencia (NSE, KGE) y error (RMSE, MAE en mm/día), siempre por cuenca y resumidas con la mediana.</li></ul>
<h3>Metas y qué tan lejos están</h3></div>""", unsafe_allow_html=True)
        def fila_m(n, meta, v, ok):
            et = "—" if ok is None else f'<span class="etiq {"si" if ok else "no"}">{"✓ cumple" if ok else "✕ no cumple"}</span>'
            return f"<tr><td>{n}</td><td>{meta}</td><td>{v}</td><td>{et}</td></tr>"
        if CON_DATOS:
            kv, knv = (get("/kpis", modelo=st.session_state.get("modelo", modelos[-1]), como=c)["resultado"] for c in ("vista", "no_vista"))
            f_ = (fila_m("P1 · NSE mediano, cuencas con estación", "≥ 0,70", fmt(kv["NSE_mediano"]), kv["NSE_mediano"] >= .7) + fila_m("P1 · KGE mediano, cuencas con estación", "≥ 0,70", fmt(kv["KGE_mediano"]), kv["KGE_mediano"] >= .7)
                  + fila_m("P2 · NSE mediano, cuencas sin estación", "≥ 0,50", fmt(knv["NSE_mediano"]), knv["NSE_mediano"] >= .5) + fila_m("KPI 1 · cuencas con error de volumen mensual ≤ 15 %", "≥ 70 %", fmt(knv["KPI1_pct_cuencas_EVM_menor_15"], 0) + " %", knv["KPI1_pct_cuencas_EVM_menor_15"] >= 70)
                  + fila_m("KPI 2 · recall mediano de crecientes", "≥ 0,70", fmt(kv["KPI2_recall_mediano"]), kv["KPI2_recall_mediano"] >= .7) + fila_m("KPI 2 · precisión mediana de las alertas", "≥ 0,50", fmt(kv["KPI2_precision_mediana"]), kv["KPI2_precision_mediana"] >= .5)
                  + fila_m("KPI 2 · valor esperado de la detección", "> 0", "pendiente (costos por validar)", None))
            tit = f"Resultado · {et(st.session_state.get('modelo', ''))}"
        else:
            f_ = "".join(fila_m(n, m, "x,xx", None) for n, m in [("P1 · NSE mediano, cuencas con estación", "≥ 0,70"), ("P1 · KGE mediano, cuencas con estación", "≥ 0,70"), ("P2 · NSE mediano, cuencas sin estación", "≥ 0,50"),
                                                                 ("KPI 1 · cuencas con error de volumen mensual ≤ 15 %", "≥ 70 %"), ("KPI 2 · recall mediano de crecientes", "≥ 0,70"), ("KPI 2 · precisión mediana de las alertas", "≥ 0,50")])
            tit = "Resultado"
        st.markdown(f'<table class="t"><thead><tr><th>Indicador</th><th>Meta</th><th>{tit}</th><th>¿Cumple?</th></tr></thead><tbody>{f_}</tbody></table>', unsafe_allow_html=True)
        st.markdown("""<div class="prosa"><h3>Límites que conviene tener presentes</h3><ul>
<li>Las metas absolutas de NSE y KGE no se cumplen con estos datos; en las cuencas donde el caudal no responde a la lluvia (intervención humana, lluvia satelital que no representa la cuenca) ningún modelo basado solo en el clima puede acertar.</li>
<li>Los picos se subestiman y los estiajes se sobrestiman: la serie estimada es más plana que la observada.</li>
<li>Con pocas cuencas (Amazonas, Pacífico) la mediana regional es frágil.</li>
<li>El valor esperado de la detección de crecientes y el costo por cuenca cubierta dependen de costos que aún se validan con el sector.</li></ul>
<h3>Fuentes y licencias</h3><p>CAMELS-COL v3 (CC BY 4.0). Lluvia CHIRPS (dominio público). Temperatura y evapotranspiración MSWX (CC BY-NC 4.0): uso académico; una adopción comercial requiere autorización o sustituir esa fuente.</p></div>""", unsafe_allow_html=True)

st.markdown('<div class="nota" style="padding:14px 4px">Caudal-COL · MINE-4101 Ciencia de Datos Aplicada · CAMELS-COL v3 · Las estimaciones no sustituyen la medición en campo.</div>', unsafe_allow_html=True)
