# Datos de la aplicación (contrato)

Los archivos de esta carpeta se generan con `python app/scripts/exportar_datos_app.py`, que lee lo que dejan los notebooks de modelado en `salidas/modelos*/`
(v1: Ridge, Random Forest, Gradient boosting y LSTM de Keras; v2: Gradient boosting con pesos; v3: LSTM global y ajustado por región). Se incluyen en el repositorio (unos 25 MB) para que la aplicación corra sin reentrenar los modelos.
Sin ellos, la aplicación funciona y muestra marcadores `x,xx`. No hay datos sintéticos: nada de lo que muestra la aplicación es inventado.

Archivos que la API espera (los tres son necesarios para que `/salud` diga `datos_disponibles: true`):

## `cuencas.csv` (una fila por cuenca)

| Columna | Qué es |
|---|---|
| `gauge_id` | Código IDEAM de la estación (texto de 8 dígitos) |
| `region` | Magdalena-Cauca, Orinoco, Caribe, Pacífico o Amazonas |
| `lat`, `lon` | Coordenadas en grados (EPSG:4326) |
| `area_km2` | Área de la cuenca; sirve para pasar mm/día a volumen en m³ |
| `umbral_p95` | Percentil 95 del caudal específico de **entrenamiento** de la cuenca [mm/día]; define "creciente" |
| `umbral_p25`, `umbral_p75` | Percentiles 25 y 75 del caudal específico de entrenamiento [mm/día]; separan caudal bajo, normal y alto (opcional) |
| `calidad` | `alta`, `media` o `baja`: cobertura del registro de la cuenca |
| `dias_validos` | Días con caudal válido (`Caudal_estado == ok`) |
| `cobertura` | Fracción de días del registro con caudal válido (opcional) |
| `aviso` | Texto opcional de confianza baja (por ejemplo, región con pocas cuencas) |
| `fold` | Fold de la validación espacial al que pertenece la cuenca (opcional) |

## `predicciones.csv.gz` (días de prueba, formato ancho)

`gauge_id`, `Fecha`, `q_obs` [mm/día], `lluvia` [mm/día, opcional] y, por cada modelo `M` (Ridge, Random Forest, Gradient boosting, LSTM, Gradient boosting v2, LSTM v3 global, LSTM v3 ajustado):

- `M__vista`: estimación con la cuenca en el entrenamiento (periodo de prueba temporal).
- `M__no_vista`: estimación con la cuenca **fuera** del entrenamiento (validación cruzada espacial): es la de una cuenca sin estación.

## `cuencas.geojson` (opcional)

Polígonos simplificados (EPSG:4326) con la propiedad `gauge_id`. Sin él, el mapa muestra solo los puntos de las estaciones.

## `metricas_cuenca.csv` (una fila por cuenca, modelo y evaluación)

`gauge_id`, `modelo`, `evaluacion` (`vista` o `no_vista`), `NSE`, `KGE`, `RMSE`, `MAE` (mm/día).

## Reglas

- El caudal estimado no usa caudal observado como entrada; la evaluación `no_vista` es la que corresponde al producto.
- Los KPI 1 y 2 y los resúmenes se calculan en la API a partir de estos tres archivos, no se guardan aparte.
