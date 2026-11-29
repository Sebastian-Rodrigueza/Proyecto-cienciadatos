# Estimación del caudal medio diario en cuencas de Colombia

Proyecto del curso MINE-4101 Ciencia de Datos Aplicada (Universidad de los Andes, 2026-20). Entrega final.
La documentación de la primera entrega se conserva en [README_Entrega_01.md](README_Entrega_01.md).

## Grupo 6 - Integrantes

- Juan Sebastián Rodríguez Avella
- Andrés Felipe Méndez Antolínez
- Rafael Yecid Porras Morales (retiró)
- Juan David Guzmán Sarmiento

## Alcance

Caudal-COL es un producto de datos que estima el caudal medio diario de cuencas colombianas, incluidas las que no tienen estación de aforo. Busca apoyar la operación de embalses, el despacho energético y la gestión del riesgo por crecientes.

La organización de referencia es XM S.A. E.S.P.

**Primera entrega:**
- entendimiento del negocio;
- ideación del producto;
- aspectos éticos y legales;
- enfoque analítico;
- recolección de datos;
- análisis exploratorio y de calidad.

**Entrega final:**
- preparación de los datos;
- estrategia de validación;
- construcción y evaluación de los modelos, en tres versiones;
- producto de datos;
- retroalimentación del stakeholder ;
- conclusiones.

**Pregunta central:** ¿un modelo regional estima el caudal diario en cuencas sin estación con un error útil para calcular aportes a embalses? Se divide en tres subpreguntas:
- **P1:** ¿el modelo es confiable en cuencas con estación? Meta: NSE y KGE ≥ 0,70.
- **P2:** ¿sigue siéndolo en cuencas sin estación? Meta: NSE ≥ 0,50.
- **P3:** ¿el modelo agrega valor frente a los demás? Criterio: bootstrap pareado, mejora mediana ≥ 0,10.

## Principales hallazgos

### Primera entrega (datos)

- **Datos suficientes para un modelo regional.** Hay 346 cuencas con atributos completos, y 252 tienen al menos un año de registro en 2016–2022.
- **Vacíos de fechas.** Las series no tienen celdas vacías, pero los días sin dato no aparecen como filas: hay 18.281 vacíos de fechas, y 148 cuencas tienen al menos un vacío de un año o más.
- **Menor caudal en Magdalena-Cauca.** Su caudal específico es de 3,70 mm/día, frente a 6,15 en el resto del país (t de Welch, p < 0,001).
- **Atributos más asociados con el caudal.** La aridez (ρ = −0,74) y el porcentaje de bosque (ρ = 0,54).

### Entrega final (preparación, modelos y producto)

- **La ETP cambia, el caudal no.** La evapotranspiración del conjunto de datos era 2,7 veces la de Hargreaves (FAO-56) y se recalculó. En el caudal se eliminaron 7.366 días congelados y 663 picos aislados, que equivalen al 0,1 % de los días.
- **Seis banderas de calidad dejan 248 de 346 cuencas.** La principal es caudal mayor que la lluvia (55 cuencas), la señal de lluvia satelital es subestimada.
- **Partir los días al azar infla el resultado.** Con el mismo Random Forest, el NSE pasa de 0,41 a 0,60. Por eso la validación es cronológica (60/20/20) para P1 y espacial (5 folds de cuencas completas, con las anidadas juntas) para P2.
- **Modelo escogido: gradient boosting.** Supera a Ridge y empata con Random Forest, y gana por la regla de desempate fijada de antemano (es el más simple). El LSTM no supera a los modelos de árboles.
- **No se alcanzan las metas.** En el periodo de prueba:
  - P1: NSE 0,373 y KGE 0,499.
  - P2: NSE 0,207.
  - P3 frente a Ridge: mejora 0,16 con estación (cumple) y 0,06 sin estación (no cumple).
  - KPI 1: el 2,8 % de las cuencas sin estación tiene un error de volumen mensual ≤ 15 % (meta: 70 %).
  - KPI 2: recall de crecientes de 0,17 (meta: 0,70).
- **Sigue el régimen, aplana los extremos.** Las crecientes quedan en el 73 % de lo observado y los estiajes 29 % por encima. El modelo responde a la lluvia acumulada de 30 y 90 días, no al aguacero del día.
- **Tres versiones llegan al mismo techo.**
  - v2: ocho cambios de objetivo, variables, pesos y capacidad; ninguno mejora más de 0,002.
  - v3: LSTM preentrenado y ajustado por región; 0,382 con estación y 0,170 sin estación.
  - El límite está en los datos de entrada (lluvia satelital, cuencas intervenidas), no en el modelo.

| Versión | Modelo | P1: NSE / KGE (meta 0,70) | P2: NSE (meta 0,50) |
|---|---|---|---|
| v1 | Gradient boosting (**modelo del producto**) | 0,373 / 0,499 | 0,207 |
| v1 | LSTM (Keras, CPU) | 0,349 / 0,500 | 0,174 |
| v2 | Gradient boosting con pesos por cuenca | 0,374 / 0,503 | 0,216 |
| v3 | LSTM global (PyTorch, GPU) | 0,370 / 0,494 | 0,177 |
| v3 | LSTM ajustado por región | 0,382 / 0,518 | 0,170 |

El resumen ejecutivo completo está en [conclusiones.md](conclusiones.md) y la bitácora de la retroalimentación y discusiones con el stakeholder en [bitacora_stakeholders.md](bitacora_stakeholders.md).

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
| `notebooks/modelado.ipynb` | Ítem 10, v1: búsqueda, selección, prueba (P1–P3, KPIs) y evaluación cualitativa |
| `notebooks/modelado_v2.ipynb`, `notebooks/modelado_v3.ipynb` | Ítem 10, v2 y v3: mejoras probadas y comparación con la v1 |
| `explicacion_limpieza_y_preparacion.txt` | Resumen de la limpieza y la preparación para el equipo |
| `bitacora_stakeholders.md` | Ítem 12: interacciones con el stakeholder y su efecto en el enfoque analítico |
| `conclusiones.md` | Ítem 13: resumen ejecutivo |
| `salidas/` | Resultados generados: series limpias, particiones y modelos (no se versionan) |
| `proyecto fase 1 (v2).pdf`, `Caudal_COL_primera_entrega.pptx` | Reporte y diapositivas de la primera entrega |
| `Caudal_COL_entrega_final.pptx` | Diapositivas de la sustentación final |
| `Link video` | Enlace de YouTube del video de la primera entrega |
| `environment.yml` | Definición del entorno de software |
| `USO_IA.md` | Declaración del uso de inteligencia artificial |

## Datos

Hay que descargar CAMELS-COL versión 3 desde Zenodo (DOI
[10.5281/zenodo.18794895](https://doi.org/10.5281/zenodo.18794895)). Se puede hacer con `python descargar_datos.py`, que trae unos 200 MB; con `--todo` descarga el conjunto completo. Los archivos deben quedar en la carpeta `Camels col/` con sus nombres originales (`02_...csv`, `04_CAMELS_COL_Hydrometeorological_data/`, etc.).

Los datos tienen licencia CC BY 4.0. La temperatura y la evapotranspiración provienen de MSWX, con licencia CC BY-NC 4.0 (uso no comercial).

## Entorno

Requiere Anaconda o Miniconda. Desde la raíz del repositorio:

```bash
conda env create -f environment.yml     # crea el entorno "proyecto" (solo la primera vez)
conda activate proyecto
python -m ipykernel install --user --name proyecto --display-name "Proyecto (CAMELS-COL)"   # kernel para Jupyter
```

Si se modifica `environment.yml`: `conda env update -f environment.yml --prune`.

En Windows, si la ruta del usuario tiene tildes, conda puede no encontrar los paquetes. En ese caso hay que agregar `--solver classic` a los comandos anteriores.

Los modelos LSTM necesitan paquetes que no están en `environment.yml`:
- `codigo/lstm.py` usa TensorFlow/Keras: `pip install tensorflow` en el entorno `proyecto`.
- La v3 (`codigo/lstm_torch.py`, `codigo/modelado_v3.py`) usa PyTorch con GPU, en un entorno aparte (`.venv_gpu`).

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
python codigo/modelado_v3.py                                                     # 11. v3, entorno .venv_gpu (GPU)
jupyter nbconvert --to notebook --execute notebooks/modelado_v3.ipynb --inplace  # 12. ítem 10, v3
```

Notas sobre la ejecución:
- Los scripts guardan sus resultados en `salidas/`, y cada paso reutiliza lo que ya existe.
- Los notebooks de modelado solo leen esos resultados, excepto `modelado_v2.ipynb`, que entrena.
- Los scripts `codigo/crear_*.py` regeneran los notebooks de validación y modelado a partir de su contenido.
- `aplicar_banderas.py` toma cuatro de sus seis banderas de `cleaning_report.csv`, la limpieza previa del equipo, que debe estar en `salidas/clean_timeseries/clean_timeseries/`.

El modelo escogido queda en `salidas/modelos/modelo_final.joblib`, con la lista de columnas, y es el que usa el producto de datos.

## Producto de datos

Arquitectura: CAMELS-COL → limpieza y preparación → entrenamiento fuera de línea (`modelo_final.joblib`, gradient boosting v1) → API REST (FastAPI) → aplicación web (Streamlit), con la API y la aplicación desplegadas en un contenedor Docker.

La aplicación mostrará:
- mapa de cuencas;
- serie estimada y observada;
- volumen mensual;
- días de alerta (percentil 95);
- métricas;
- aviso de calidad por región.

Estado: el modelo está entrenado; la API, la aplicación web y el despliegue están en construcción.

## Dependencias

Python 3.12 con pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib, seaborn, plotly, geopandas, rasterio, pyproj, openpyxl, pypdf, python-docx y JupyterLab, todas definidas en `environment.yml` (canal `defaults` de Anaconda). Los modelos LSTM requieren además TensorFlow (v1) y PyTorch con GPU (v3), como se indica en "Entorno".
