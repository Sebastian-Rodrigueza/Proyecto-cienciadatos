# Caudal-COL: estimación del caudal medio diario en cuencas de Colombia

Proyecto del curso MINE-4101 Ciencia de Datos Aplicada (Universidad de los Andes, 2026-20). Entrega final.

## Grupo 6 - Integrantes

- Juan Sebastián Rodríguez Avella
- Andrés Felipe Méndez Antolínez
- Juan David Guzmán Sarmiento
- Rafael Yecid Porras Morales (se retiró del grupo)

## Alcance

Caudal-COL es un producto de datos que estima el caudal medio diario de cuencas colombianas, incluidas las que no tienen estación de aforo, para apoyar la estimación de aportes a embalses y la gestión del riesgo por crecientes. La organización de referencia es XM S.A. E.S.P.; no fue posible establecer contacto con ella, y el stakeholder que validó el proyecto fue un ingeniero ambiental, doctor en hidrología.

**Pregunta central:** ¿un modelo regional estima el caudal diario en cuencas sin estación con un error útil para calcular aportes a embalses? Se divide en tres subpreguntas:
- **P1:** ¿el modelo es confiable en cuencas con estación? Meta: NSE y KGE medianos ≥ 0,70.
- **P2:** ¿sigue siéndolo en cuencas sin estación? Meta: NSE mediano ≥ 0,50.
- **P3:** ¿el LSTM agrega valor frente a la regresión lineal y al Random Forest? Criterio: bootstrap pareado, el IC 95 % excluye 0 y la mejora mediana es ≥ 0,10.

## Modelo final y resultados

**Modelo final del producto: gradient boosting v1** (se genera en `salidas/modelos/modelo_final.joblib` al ejecutar el paso 7; la aplicación no lo carga, lee las estimaciones ya calculadas en `app/datos_app/`). Es el más simple dentro del margen de 0,02 del mejor en validación espacial. La v2 y la v3 no mejoran de forma comprobada, pero la aplicación permite consultar también esas versiones.

| Versión | Modelo | P1: NSE / KGE (meta 0,70) | P2: NSE (meta 0,50) |
|---|---|---|---|
| v1 | Ridge (línea base) | 0,200 / 0,396 | 0,124 |
| v1 | Random Forest | 0,365 / 0,491 | 0,205 |
| v1 | **Gradient boosting (modelo final)** | 0,373 / 0,499 | 0,207 |
| v1 | LSTM (Keras, CPU) | 0,349 / 0,500 | 0,174 |
| v2 | Gradient boosting con pesos por cuenca | 0,374 / 0,503 | 0,216 |
| v3 | LSTM global (PyTorch, GPU) | 0,370 / 0,494 | 0,177 |
| v3 | LSTM ajustado por región | 0,382 / 0,518 | 0,170 |

**No se alcanzan las metas.** En el periodo de prueba, con el gradient boosting v1: P1 NSE 0,373 y KGE 0,499; P2 NSE 0,207; P3 no cumple (el LSTM mejora a Ridge en 0,16 con estación y 0,04 sin estación, y no supera al Random Forest); KPI 1, el 2,8 % de las cuencas sin estación tiene un error de volumen mensual ≤ 15 % (meta 70 %); KPI 2, recall de crecientes de 0,17 (meta 0,70). El diagnóstico (ver la pestaña «Por qué falla» de la aplicación y el reporte) muestra que el modelo sigue el régimen pero aplana los extremos, y la explicación más consistente es que la información de entrada no alcanza: no se usa caudal de días anteriores, para poder servir donde no hay estación, y la lluvia es satelital. El experimento de control con el caudal del día anterior no se ha hecho.

Las conclusiones del proyecto están en [conclusiones.md](conclusiones.md) y el resumen ejecutivo en el reporte.

## Reporte y sustentación

- Reporte ejecutivo de la entrega final (12 páginas): [documentos/Reporte_entrega_final.pdf](documentos/Reporte_entrega_final.pdf) (también en `.docx`). Incluye la primera entrega ajustada y los ítems 8 a 13; la bitácora completa está en [bitacora_stakeholders.md](bitacora_stakeholders.md).
- Diapositivas de la sustentación (13, técnicas): [documentos/sustentacion/](documentos/sustentacion/).
- Primera entrega: `proyecto fase 1 (v2).pdf`, `Caudal_COL_primera_entrega.pptx` y el video en `Link video`.
- Video de la entrega final: https://youtu.be/k_adBumFR-w

## Organización del repositorio

| Ruta | Contenido |
|---|---|
| `Camels col/` | Datos de CAMELS-COL v3 (no se versionan; ver "Datos") |
| `descargar_datos.py` | Descarga CAMELS-COL v3 desde Zenodo a `Camels col/` |
| `explorar_camels_col.ipynb` | Primera entrega: exploración inicial (inventario, tablas, series y gráficos) |
| `diccionario_datos.md` | Diccionario de datos: definición, unidad e interpretación de cada variable |
| `codigo/limpiar_series.py` | Ítem 8: calendario continuo, ETP de Hargreaves y marcado de días congelados y picos |
| `codigo/aplicar_banderas.py` | Ítem 8: seis banderas de descarte y lista de cuencas para modelar |
| `codigo/preparar_datos.py` | Ítem 8: variables, partición 60/20/20, preprocesamiento y métricas por cuenca |
| `codigo/validacion.py`, `codigo/crear_validacion_particion.py` | Ítem 9: cuencas anidadas, folds espaciales, KS y PSI, bootstrap |
| `codigo/modelado.py`, `codigo/lstm.py`, `codigo/crear_modelado.py` | Ítem 10, v1: Ridge, Random Forest, gradient boosting y LSTM (Keras) |
| `codigo/modelado_v2.py`, `codigo/crear_modelado_v2.py` | Ítem 10, v2: cambios de objetivo, variables, pesos y capacidad |
| `codigo/modelado_v3.py`, `codigo/lstm_torch.py`, `codigo/crear_modelado_v3.py` | Ítem 10, v3: LSTM en PyTorch (GPU), preentrenamiento y ajuste por región |
| `notebooks/limpieza_series.ipynb` | Ítem 8: justificación, sensibilidad y resultado de la limpieza |
| `notebooks/preparacion_datos.ipynb` | Ítem 8: preparación, transformaciones y diagrama de bloques |
| `notebooks/validacion_particion.ipynb` | Ítem 9: estrategia de validación y verificación de las distribuciones |
| `notebooks/modelado.ipynb` | Ítem 10, v1: búsqueda, selección, prueba (P1 a P3, KPIs) y evaluación cualitativa |
| `notebooks/modelado_v2.ipynb`, `notebooks/modelado_v3.ipynb` | Ítem 10, v2 y v3: mejoras probadas y comparación con la v1 |
| `app/` | Ítem 11: API REST (FastAPI), aplicación web (Streamlit), Docker, pruebas y los datos que consume (`app/datos_app/`) |
| `documentos/` | Reporte ejecutivo de la entrega final; `documentos/sustentacion/`: diapositivas |
| `bitacora_stakeholders.md` | Ítem 12: interacciones con el stakeholder y su efecto en el enfoque analítico |
| `conclusiones.md` | Ítem 13: conclusiones |
| `video/` | Enlace del video de la entrega final en YouTube |
| `explicacion_limpieza_y_preparacion.txt` | Resumen de la limpieza y la preparación para el equipo |
| `salidas/` | Resultados generados: series limpias, particiones y modelos (no se versionan) |
| `environment.yml` | Definición del entorno de software |
| `USO_IA.md` | Declaración del uso de inteligencia artificial |

## Datos

Hay que descargar CAMELS-COL versión 3 desde Zenodo (DOI [10.5281/zenodo.18794895](https://doi.org/10.5281/zenodo.18794895)). Se puede hacer con `python descargar_datos.py`, que trae unos 200 MB; con `--todo` descarga el conjunto completo. Los archivos deben quedar en la carpeta `Camels col/` con sus nombres originales (`02_...csv`, `04_CAMELS_COL_Hydrometeorological_data/`, etc.).

Los datos tienen licencia CC BY 4.0. La temperatura y la evapotranspiración provienen de MSWX, con licencia CC BY-NC 4.0 (uso no comercial).

## Entorno

Requiere Anaconda o Miniconda. Desde la raíz del repositorio:

```bash
conda env create -f environment.yml     # crea el entorno "proyecto" (solo la primera vez)
conda activate proyecto
python -m ipykernel install --user --name proyecto --display-name "Proyecto (CAMELS-COL)"   # kernel para Jupyter
```

Si se modifica `environment.yml`: `conda env update -f environment.yml --prune`. En Windows, si la ruta del usuario tiene tildes, conda puede no encontrar los paquetes; en ese caso hay que agregar `--solver classic`.

Los modelos LSTM necesitan paquetes que no están en `environment.yml`:
- `codigo/lstm.py` usa TensorFlow/Keras: `pip install tensorflow` en el entorno `proyecto`.
- La v3 (`codigo/lstm_torch.py`, `codigo/modelado_v3.py`) usa PyTorch con GPU, en un entorno aparte.

## Ejecución (en este orden)

```bash
conda activate proyecto
python descargar_datos.py                                                        # 0. datos
jupyter nbconvert --to notebook --execute explorar_camels_col.ipynb --inplace    # 1. exploración (primera entrega)
python codigo/limpiar_series.py                                                  # 2. limpieza de las 346 series
python codigo/aplicar_banderas.py                                                # 3. banderas y cuencas para modelar
jupyter nbconvert --to notebook --execute notebooks/limpieza_series.ipynb --inplace       # 4. ítem 8
jupyter nbconvert --to notebook --execute notebooks/preparacion_datos.ipynb --inplace     # 5. ítem 8
jupyter nbconvert --to notebook --execute notebooks/validacion_particion.ipynb --inplace  # 6. ítem 9
python codigo/modelado.py                                                        # 7. v1, modelos clásicos (~1 hora)
python codigo/lstm.py                                                            # 8. v1, LSTM (horas en CPU)
jupyter nbconvert --to notebook --execute notebooks/modelado.ipynb --inplace     # 9. ítem 10, v1
jupyter nbconvert --to notebook --execute notebooks/modelado_v2.ipynb --inplace  # 10. ítem 10, v2 (~40 min)
python codigo/modelado_v3.py                                                     # 11. v3, entorno con PyTorch y GPU
jupyter nbconvert --to notebook --execute notebooks/modelado_v3.ipynb --inplace  # 12. ítem 10, v3
python app/scripts/exportar_datos_app.py                                         # 13. (opcional) regenera app/datos_app/
```

Notas sobre la ejecución:
- Los scripts guardan sus resultados en `salidas/`, y cada paso reutiliza lo que ya existe.
- Los notebooks de modelado solo leen esos resultados, excepto `modelado_v2.ipynb`, que entrena.
- Los scripts `codigo/crear_*.py` regeneran los notebooks de validación y modelado a partir de su contenido.
- `aplicar_banderas.py` toma cuatro de sus seis banderas de `cleaning_report.csv`, la limpieza previa del equipo, que viene incluida en `datos_previos/clean_timeseries/cleaning_report.csv`.
- Los notebooks vienen ejecutados, con sus resultados en las salidas; no hace falta correr los pasos 7 a 12 para ver los resultados ni para usar la aplicación.

## Producto de datos

Arquitectura: CAMELS-COL → limpieza y preparación → entrenamiento fuera de línea → `app/datos_app/` (estimaciones y métricas de los siete modelos) → API REST (FastAPI) → aplicación web (Streamlit), con la API y la aplicación en contenedores Docker. El detalle está en [app/README.md](app/README.md).

La aplicación tiene cuatro pestañas:
- **Mapa y cuenca:** filtros de región, cuenca, modelo y día; mapa satelital con relieve 3D; caudal estimado frente al medido (también como si la cuenca no tuviera estación); volumen mensual; días de alerta de creciente (percentil 95); NSE y KGE por separado de RMSE y MAE; calidad del registro con aviso de confianza; y descarga en CSV.
- **Comparar modelos:** los siete modelos (v1, v2 y v3), distribución del NSE, diagrama de caja, comparación cuenca por cuenca contra Ridge y NSE por región.
- **Por qué falla:** diagnóstico de las metas no cumplidas (correlación, variabilidad, picos y estiajes, relación lluvia-caudal, matriz de confusión de crecientes, NSE frente al área y a la cobertura) y las 15 cuencas con peor desempeño.
- **Acerca del modelo:** qué se estima, entradas, versiones, evaluación, metas y límites.

### Cómo correrla

`app/datos_app/` ya trae las estimaciones y métricas de los siete modelos, así que la aplicación corre sin reentrenar. Desde la raíz del repositorio y en un entorno aparte del de modelado (Python 3.10 o superior):

```bash
pip install -r app/api/requirements.txt -r app/web/requirements.txt pytest httpx
# terminal 1: API en http://localhost:8000 (documentación en /docs)
cd app/api && uvicorn main:app --port 8000
# terminal 2: interfaz en http://localhost:8501
cd app/web && streamlit run app.py
# pruebas de la API (desde la raíz)
pytest app/tests -q
```

Con Docker: `cd app && docker compose up --build` (interfaz en el puerto 8501, API en el 8000). La página consulta la API en `localhost:8000` (variable `API_PUBLICA`) y carga MapLibre, ECharts y Bootstrap desde internet, así que necesita conexión.

### Estado y límites

- Verificado: la API y la aplicación corren en local, las seis pruebas automáticas de la API pasan y cada consulta responde en unos 0,2 s (requisito: menos de 3 s).
- **Pendiente:** construir y probar las imágenes de Docker (definidas en `app/docker-compose.yml`, aún sin ejecutar), el valor esperado del KPI 2 y el KPI 3, que dependen de los costos que debe validar el sector.

## Dependencias

Python 3.12 con pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib, seaborn, plotly, geopandas, rasterio, pyproj, openpyxl, pypdf, python-docx y JupyterLab, todas definidas en `environment.yml` (canal `defaults` de Anaconda). Los modelos LSTM requieren además TensorFlow (v1) y PyTorch con GPU (v3), como se indica en "Entorno". La aplicación (`app/`) tiene sus propias dependencias en `app/api/requirements.txt` y `app/web/requirements.txt` (FastAPI, Uvicorn, Streamlit, Plotly, pandas, numpy y requests); las pruebas usan pytest y httpx.
