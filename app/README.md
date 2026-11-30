# Caudal-COL: aplicación (API REST + interfaz web en Streamlit)

Producto de datos del proyecto, con la arquitectura del documento de la fase 1: un modelo entrenado fuera de línea, una **API REST (FastAPI)** que entrega
estimaciones, métricas y calidad por cuenca, y una **aplicación web (Streamlit)** con mapa, series, indicadores y descarga de datos, todo en contenedores
**Docker**. Consulta el caudal diario estimado de cada cuenca junto con el observado, también **como si la cuenca no tuviera estación**.

```
app/
├── api/          FastAPI: estimaciones, métricas, volumen mensual, alertas, KPI y descarga (no sirve interfaz)
├── web/          Streamlit: app.py aloja la página de la interfaz (interfaz/: HTML, CSS y JavaScript); app_nativa.py es un respaldo solo con controles de Streamlit
├── datos_app/    datos que lee la API (los genera exportar_datos_app.py; contrato en LEEME.md)
├── scripts/      exportar_datos_app.py: arma datos_app/ con lo que dejan los notebooks de modelado
├── tests/        pruebas de la API (con datos sintéticos que solo existen durante la prueba)
└── docker-compose.yml   dos servicios: api (puerto 8000) y web (puerto 8501)
```

## Cómo se ve y cómo está hecha

La página está pensada para que un analista la entienda sin explicación: **elige una cuenca en el mapa o escribe su código y el resultado aparece al lado**.
Tiene cuatro pestañas:

- **Mapa y cuenca:** columna de filtros (región, cuenca, código, modelo, día, interruptor «como cuenca sin estación» y descarga del CSV) con la calidad del registro; el mapa
  satelital con relieve 3D; el **resultado de la cuenca** (caudal estimado del día en m³/s, caudal medido, diferencia, nivel, alerta y confianza según el NSE de la cuenca);
  cuatro tarjetas de KPI (error de volumen mensual, crecientes detectadas, NSE y KGE, RMSE y MAE); la serie diaria estimada y medida con lluvia; una explicación de cómo se
  calcula el caudal con los números del día; el **volumen mensual**; los **días de alerta de creciente**; y la comparación de los siete modelos en esa cuenca.
- **Comparar modelos:** resumen de los siete modelos, curva acumulada y diagrama de caja del NSE, comparación cuenca por cuenca contra Ridge y NSE por región.
- **Por qué falla:** diagnóstico de las metas no cumplidas (componentes del KGE, picos y estiajes, lluvia frente a caudal, matriz de confusión de crecientes, NSE frente al área
  y a la cobertura) y las 15 cuencas de peor desempeño (`/diagnostico` y `/confusion`).
- **Acerca del modelo:** qué se estima, las versiones v1, v2 y v3, cómo se evalúa, las metas y qué tan lejos están.

Streamlit es la aplicación (`streamlit run app.py`, contenedor `web`): aloja la página de `web/interfaz/` y le inyecta la dirección de la API. La página se
dibuja en el navegador (Bootstrap 5 para el aspecto, columna de filtros a la izquierda y cuatro pestañas: mapa y cuenca, comparar modelos, por qué falla y acerca del modelo; MapLibre para el mapa, ECharts para las gráficas; se elige la cuenca por región, por lista, por código o con clic en el mapa) y consulta la API directamente, por eso la API permite peticiones GET desde otro
puerto (CORS). Muestra los **siete modelos** con su versión: Ridge (línea base), Random Forest, Gradient boosting y LSTM de Keras (v1), Gradient boosting con
pesos (v2), y LSTM global y ajustado por región (v3). `app_nativa.py` es una versión hecha solo con controles de Streamlit y Plotly, sin relieve 3D.

## Estado

`datos_app/` se incluye en el repositorio, así que la aplicación corre con datos reales de los siete modelos. Sin esos archivos, la API responde `datos_disponibles: false` y la
interfaz muestra su estructura con marcadores `x,xx`; nada de lo que muestra es inventado.

Falta, por decisión del documento: el **valor esperado de Provost** del KPI 2 (necesita los costos, que aún hay que validar con el profesional del sector) y el KPI 3 (costo por
cuenca cubierta). Las imágenes de Docker están definidas, pero no se han construido ni probado.

## Cómo correrla

Con Docker (como la Práctica 6), desde `app/`:

```
docker compose up --build        # interfaz en http://localhost:8501   documentación de la API en http://localhost:8000/docs   (la página consulta la API en localhost:8000)
```

Sin Docker (dos terminales):

```
pip install -r api/requirements.txt -r web/requirements.txt
cd api && uvicorn main:app --reload                    # API en http://localhost:8000
cd web && streamlit run app.py                         # interfaz en http://localhost:8501  (API_PUBLICA por defecto: http://localhost:8000)
```

La página carga Bootstrap, MapLibre y ECharts desde internet (CDN), y las imágenes del mapa y el relieve desde Esri, OpenTopoMap y AWS, así que necesita conexión.

## Cargar los datos

Con el entorno `proyecto`, desde la raíz del repositorio y después de `python codigo/modelado.py` (y, si se quiere el cuarto modelo, `python codigo/lstm.py`):

```
python app/scripts/exportar_datos_app.py
```

Genera `app/datos_app/{cuencas.csv, predicciones.csv.gz, metricas_cuenca.csv, cuencas.geojson}` (unos 40 segundos). Si la API ya estaba corriendo, hay que reiniciarla.

## Qué hace cada endpoint

| Endpoint | Qué devuelve |
|---|---|
| `GET /salud` | Estado, si hay datos y los modelos disponibles (lo usa el healthcheck) |
| `GET /metas` | Metas de los indicadores del documento |
| `GET /cuencas`, `/cuencas/{id}`, `/geojson` | Cuencas con región, coordenadas, área, calidad del registro y aviso de confianza; polígonos para el mapa |
| `GET /cuencas/{id}/serie?modelo=&como=` | Caudal observado y estimado [mm/día] y lluvia; `como=no_vista` es la estimación sin estación; `formato=csv` descarga |
| `GET /cuencas/{id}/metricas` | NSE y KGE (eficiencia) y RMSE y MAE (error) por modelo, por separado |
| `GET /cuencas/{id}/volumen-mensual` | Volumen mensual [m³] y error de volumen mensual EVM = Σ\|V est − V obs\| / Σ V obs (KPI 1) |
| `GET /cuencas/{id}/alertas?k=` | Días de alerta de creciente, recall y precisión (KPI 2) |
| `GET /modelos`, `/metricas`, `/kpis` | Comparación de modelos, métricas de todas las cuencas y KPI con sus metas |

## Pruebas

```
cd api && python -m pytest ../tests -q
```

Comprueban, con datos sintéticos, que sin datos la API no inventa nada (503) y que el volumen (1 mm sobre 1 km² = 1000 m³), el error de volumen mensual y
las alertas se calculan bien: un modelo perfecto da error 0 y recall y precisión 1. La interfaz de Streamlit se revisó con el marco de pruebas de Streamlit
(`AppTest`: sin datos y con datos, cambiando modelo, evaluación y región) y con capturas de pantalla de Edge.

## Lo que no se ha probado

- Los `Dockerfile` y `docker-compose.yml` (no hay Docker en esta máquina); siguen el patrón de `churn-api` de la Práctica 6.
- El clic en el mapa para elegir una cuenca y la descarga del CSV no se probaron con un navegador real (solo con capturas y el marco de pruebas).
- Si la página se abre desde otro equipo, `API_PUBLICA` debe ser la dirección de la API visible desde ese equipo, no `localhost`.
