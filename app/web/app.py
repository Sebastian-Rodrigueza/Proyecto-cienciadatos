"""Caudal-COL: aplicación web (Streamlit) que muestra la página de la interfaz (HTML, CSS y JavaScript de web/interfaz).

Streamlit es la aplicación: se arranca con `streamlit run app.py`, va en su contenedor de Docker y habla con la API REST (FastAPI). La página
(mapa satelital con relieve 3D, filtros, KPI, series, comparación de los modelos v1, v2 y v3) se dibuja en el navegador y consulta la API directamente.

Variables de entorno:
  API_PUBLICA  dirección de la API vista desde el navegador del usuario (por defecto http://localhost:8000)
Uso:  streamlit run app.py        (desde app/web/)       Docker:  docker compose up --build        (desde app/)
El respaldo hecho solo con controles de Streamlit y Plotly está en app_nativa.py.
"""
import json
import os
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

API_PUBLICA = os.environ.get("API_PUBLICA", os.environ.get("API_URL", "http://localhost:8000")).rstrip("/")
BASE = Path(__file__).resolve().parent / "interfaz"

st.set_page_config(page_title="Caudal-COL", page_icon="💧", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
[data-testid="stHeader"], [data-testid="stToolbar"], footer, #MainMenu, [data-testid="stDecoration"] { display: none !important; }
[data-testid="stAppViewContainer"], .stApp { background: #f1f2f4; }
.block-container { padding: 0 !important; max-width: 100% !important; }
iframe { border: 0; display: block; }
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def pagina(api, version):
    """index.html con el CSS y el JavaScript incluidos y la dirección de la API inyectada (`version` solo sirve de llave de la caché)."""
    html = (BASE / "index.html").read_text(encoding="utf-8")
    css, js = (BASE / "css/app.css").read_text(encoding="utf-8"), (BASE / "js/app.js").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="css/app.css">', f"<style>{css}</style>")
    return html.replace('<script src="js/app.js"></script>', f"<script>window.CAUDAL_API = {json.dumps(api)};</script><script>{js}</script>")


version = max(f.stat().st_mtime for f in BASE.rglob('*') if f.is_file())          # si cambia un archivo de la página, se vuelve a armar
components.html(pagina(API_PUBLICA, version), height=2000, scrolling=False)       # la página ajusta la altura del marco a su contenido
