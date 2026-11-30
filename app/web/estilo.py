"""Estilo de la aplicación: HTML y CSS que se inyectan en Streamlit para que se vea como una página de proyecto de ingeniería
(tarjetas blancas sobre fondo gris, tipografía Geist, botones negros, tarjetas de KPI con meta, tablas con el mejor resaltado)."""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&display=swap');
:root { --texto:#0f1115; --suave:#6b7280; --linea:#e6e8ec; --negro:#0f1115; --azul:#2a78d6; --verde:#12805c; --verde-f:#e8f5ef; --rojo:#b42318; --rojo-f:#fdecea; --ambar:#8a5a00; --ambar-f:#fff4d6; }
html, body, .stApp, [class*="css"], button, input, textarea, select { font-family: "Geist", system-ui, -apple-system, "Segoe UI", sans-serif !important; }
[data-testid="stAppViewContainer"], .stApp { background: #f1f2f4; color: var(--texto); }
[data-testid="stHeader"], [data-testid="stToolbar"], footer, #MainMenu, [data-testid="stDecoration"] { display: none !important; }
.block-container { max-width: 1480px; padding: 1.1rem 1.6rem 3rem; }
h1, h2, h3 { letter-spacing: -.01em; }

/* ---------- cabecera ---------- */
.top { display: flex; align-items: center; gap: 12px; padding: 2px 0 12px; }
.top .logo { width: 40px; height: 40px; border-radius: 11px; background: var(--negro); color: #fff; display: grid; place-items: center; }
.top h1 { font-size: 18px; font-weight: 700; margin: 0; padding: 0; line-height: 1.2; }
.top p { font-size: 12.5px; color: var(--suave); margin: 0; }

/* ---------- pestañas en forma de píldora ---------- */
div[data-orientation="horizontal"] { border-bottom: 0 !important; box-shadow: none !important; }
[role="tablist"] { background: #e9ebef; border-radius: 999px; padding: 4px; gap: 4px; width: fit-content; border-bottom: 0 !important; box-shadow: none !important; }
[role="tablist"]::before, [role="tablist"]::after { display: none !important; }
[data-testid="stTab"] { border-radius: 999px !important; padding: 7px 20px !important; background: transparent !important; height: auto !important; cursor: pointer; }
[data-testid="stTab"] p { color: #6b7280 !important; font-weight: 500; font-size: 14px; margin: 0; }
[data-testid="stTab"][aria-selected="true"] { background: #0f1115 !important; }
[data-testid="stTab"][aria-selected="true"] p { color: #fff !important; }
.react-aria-SelectionIndicator { display: none !important; }
[data-testid="stTabPanel"] { padding-top: 14px; }

/* ---------- tarjetas (contenedores con key que empieza por "card") ---------- */
[class*="st-key-card"] { background: #fff; border-radius: 16px; box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 1px 3px rgba(16,24,40,.06); padding: 18px 20px; }
.card-t { font-size: 15px; font-weight: 650; margin: 0 0 4px; }
.sub { color: var(--suave); font-size: 12.5px; margin: 0 0 8px; }
.nota { color: var(--suave); font-size: 12px; margin-top: 4px; }
.h-grande { font-size: 22px; font-weight: 700; letter-spacing: -.015em; margin: 4px 0 2px; }

/* ---------- controles de Streamlit ---------- */
[data-testid="stWidgetLabel"] p, label p { font-size: 12px; color: var(--suave); }
[data-baseweb="select"] > div, [data-testid="stDateInput"] input { border-radius: 10px !important; border-color: var(--linea) !important; background: #fff !important; }
[data-testid="stDownloadButton"] button, .stButton > button[kind="primary"] { background: var(--negro); color: #fff; border: 0; border-radius: 12px; width: 100%; padding: 10px; font-weight: 600; }
[data-testid="stDownloadButton"] button p { color: #fff; font-weight: 600; }
[data-testid="stDownloadButton"] button:hover { background: #2a2d34; color: #fff; }
.stButton > button:not([kind="primary"]) { border-radius: 999px; border: 1px solid var(--linea); background: #fff; padding: 4px 12px; }
[data-testid="stSegmentedControl"] button { border-radius: 999px; }
[data-testid="stToggle"] label p { color: var(--texto); font-size: 13px; }

/* ---------- KPI ---------- */
.kpi { background: #fff; border-radius: 16px; box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 1px 3px rgba(16,24,40,.06); padding: 16px 18px; display: grid; gap: 6px; align-content: start; height: 100%; }
.kpi .et { font-size: 12.5px; color: var(--suave); display: flex; align-items: center; gap: 6px; }
.kpi .ayuda { width: 15px; height: 15px; border: 1px solid #c3c7cf; border-radius: 50%; font-size: 10px; display: inline-grid; place-items: center; cursor: help; color: var(--suave); }
.kpi .v { font-size: 34px; font-weight: 650; letter-spacing: -.025em; line-height: 1.1; font-variant-numeric: tabular-nums; }
.kpi .v.gris { color: #b4b9c2; }
.kpi .pie-k { font-size: 12px; color: var(--suave); display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.etiq { display: inline-flex; align-items: center; gap: 4px; padding: 1px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }
.etiq.si { background: var(--verde-f); color: #0b5e43; } .etiq.no { background: var(--rojo-f); color: var(--rojo); }
.barra { height: 6px; background: #e8ebef; border-radius: 4px; position: relative; margin-top: 4px; }
.barra i { position: absolute; left: 0; top: 0; bottom: 0; background: var(--azul); border-radius: 4px; }
.barra u { position: absolute; top: -3px; bottom: -3px; width: 2px; background: var(--negro); }

/* ---------- calidad, día, leyenda, tablas ---------- */
.dl { display: grid; gap: 7px; margin: 8px 0 12px; }
.dl div { display: flex; justify-content: space-between; gap: 12px; font-size: 13px; }
.dl span { color: var(--suave); } .dl b { font-weight: 500; text-align: right; }
.aviso { border-radius: 12px; padding: 12px 14px; font-size: 12.5px; background: #f3f4f6; color: var(--suave); }
.aviso b { display: block; margin-bottom: 3px; }
.aviso.alta { background: var(--verde-f); color: #0b5e43; } .aviso.media { background: var(--ambar-f); color: var(--ambar); } .aviso.baja { background: var(--rojo-f); color: var(--rojo); }
.dia-vals { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; background: #f7f8fa; border: 1px solid var(--linea); border-radius: 14px; padding: 12px 14px; margin: 6px 0 4px; }
.dia-vals span { display: block; font-size: 11px; letter-spacing: .04em; text-transform: uppercase; color: var(--suave); }
.dia-vals b { font-size: 19px; font-variant-numeric: tabular-nums; font-weight: 600; } .dia-vals b.az { color: var(--azul); }
.leyenda { display: flex; flex-wrap: wrap; gap: 6px 18px; align-items: center; font-size: 12.5px; color: var(--suave); }
.leyenda span { display: inline-flex; align-items: center; gap: 6px; } .leyenda i { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
.leyenda .escala { width: 150px; height: 10px; border-radius: 5px; background: linear-gradient(90deg, #b42318, #f0c24b 55%, #12805c); }
table.t { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
table.t th { text-align: right; font-size: 11px; letter-spacing: .05em; text-transform: uppercase; color: var(--suave); font-weight: 600; padding: 8px 6px; border-bottom: 1px solid var(--linea); }
table.t th:first-child, table.t td:first-child { text-align: left; }
table.t td { padding: 11px 6px; border-bottom: 1px solid #f0f1f4; text-align: right; }
table.t td small { display: block; color: var(--suave); font-size: 11.5px; font-weight: 400; }
table.t tr.meta td { white-space: nowrap; }
table.t td.mejor { color: #0b5e43; font-weight: 650; } table.t tr.meta td { color: var(--ambar); font-weight: 600; background: #fffaf0; }
.prosa p, .prosa li { color: #333a45; font-size: 14px; } .prosa h3 { font-size: 15px; margin: 18px 0 4px; }
.banner { padding: 12px 18px; border-radius: 12px; background: var(--ambar-f); color: var(--ambar); border: 1px solid #f2dca0; margin-bottom: 12px; font-size: 14px; }
</style>
"""

LOGO = """<div class="top"><div class="logo"><svg viewBox="0 0 24 24" width="22" height="22"><path d="M12 2.5c3.4 4.3 6 7.4 6 10.6a6 6 0 0 1-12 0c0-3.2 2.6-6.3 6-10.6z" fill="currentColor"/></svg></div>
<div><h1>Caudal-COL</h1><p>Estimador de caudal medio diario para cuencas de Colombia</p></div></div>"""
