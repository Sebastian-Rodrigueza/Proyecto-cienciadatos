# Estado del arte y referencias

## Estado del arte

- **Cuencas no aforadas con aprendizaje profundo.** Kratzert et al. mostraron que un LSTM regional, entrenado con muchas cuencas, supera a modelos hidrológicos calibrados en cuencas no vistas [3], [4]; He et al. mejoran la regionalización con una clasificación previa de las cuencas [5]. Esa evidencia viene de regímenes templados o dominados por nieve.
- **Colombia.** CAMELS-COL reúne 346 cuencas con series diarias de caudal, lluvia, temperatura y evapotranspiración, y atributos de suelo, geología y cobertura [1], [2]. No existe una evaluación de un modelo regional con ese conjunto, que es la brecha que cubre este proyecto.
- **Forzantes.** La lluvia satelital (CHIRPS [8]) y la temperatura y evapotranspiración de MSWX [9] condicionan el resultado; la evapotranspiración se recalculó con la ecuación de Hargreaves del manual FAO-56 [10].
- **Evaluación.** NSE [6] y KGE [7]; validación temporal y espacial, con las cuencas conectadas juntas para evitar fuga de información [4], [11]; intervalos de confianza por bootstrap [12], índice de estabilidad poblacional para comparar distribuciones [13] y valor esperado de la detección de crecientes [14].

## Referencias y dónde se usaron

| # | Referencia | Tipo | Uso en el proyecto | Acceso |
|---|---|---|---|---|
| 1 | D. A. Jimenez et al., *CAMELS-COL v3*, Zenodo, 2026 | Datos | Fuente de todas las series y atributos | doi:10.5281/zenodo.18794895 |
| 2 | D. A. Jimenez et al., "CAMELS-COL: A large-sample hydrometeorological dataset for Colombia", ESSD Discussions, essd-2025-200, 2025 | Artículo | Descripción y metodología de los datos | **PDF incluido:** `Jimenez_2025_CAMELS-COL_ESSD_preprint.pdf` |
| 3 | F. Kratzert et al., "Towards learning universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets", HESS 23, 5089–5110, 2019 | Artículo | LSTM regional y pérdida NSE* (`codigo/lstm.py`, `codigo/lstm_torch.py`) | **PDF incluido:** `Kratzert_2019_HESS_universal_regional_local.pdf` (CC BY 4.0) · doi:10.5194/hess-23-5089-2019 |
| 4 | F. Kratzert et al., "Toward improved predictions in ungauged basins: Exploiting the power of machine learning", WRR 55(12), 11344–11354, 2019 | Artículo | Protocolo de validación espacial para cuencas no vistas | doi:10.1029/2019WR026065 |
| 5 | M. He et al., "Streamflow prediction in ungauged catchments through use of catchment classification and deep learning", J. Hydrol. 639, art. 131638, 2024 | Artículo | Antecedente de regionalización con aprendizaje profundo | J. Hydrol., vol. 639 |
| 6 | J. E. Nash y J. V. Sutcliffe, "River flow forecasting through conceptual models part I", J. Hydrol. 10(3), 282–290, 1970 | Artículo | Métrica NSE | doi:10.1016/0022-1694(70)90255-6 |
| 7 | H. V. Gupta et al., "Decomposition of the mean squared error and NSE performance criteria", J. Hydrol. 377(1–2), 80–91, 2009 | Artículo | Métrica KGE | doi:10.1016/j.jhydrol.2009.08.003 |
| 8 | C. Funk et al., "The climate hazards infrared precipitation with stations", Sci. Data 2, art. 150066, 2015 | Artículo | Lluvia CHIRPS de las series | **PDF incluido:** `Funk_2015_CHIRPS_Scientific_Data.pdf` (CC BY 4.0) · doi:10.1038/sdata.2015.66 |
| 9 | H. E. Beck et al., "MSWX: Global 3-hourly 0.1° bias-corrected meteorological data", BAMS 103, E710–E732, 2022 | Artículo | Temperatura y evapotranspiración originales | doi:10.1175/BAMS-D-21-0145.1 |
| 10 | R. G. Allen, L. S. Pereira, D. Raes y M. Smith, *Crop evapotranspiration*, FAO Irrigation and Drainage Paper 56, 1998 | Libro / manual | Hargreaves y radiación extraterrestre (`codigo/limpiar_series.py`) | https://www.fao.org/4/x0490e/x0490e00.htm |
| 11 | D. R. Roberts et al., "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure", Ecography 40, 913–929, 2017 | Artículo | Folds espaciales y validación por bloques (`codigo/validacion.py`) | doi:10.1111/ecog.02881 |
| 12 | B. Efron y R. J. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993 | Libro | Intervalos de confianza por bootstrap (P1, P2 y P3) | ISBN 978-0-412-04231-7 |
| 13 | N. Siddiqi, *Credit Risk Scorecards*, Wiley, 2006 | Libro | Índice de estabilidad poblacional (PSI) en la verificación de distribuciones | ISBN 978-0-471-75451-0 |
| 14 | F. Provost y T. Fawcett, *Data Science for Business*, O'Reilly, 2013 | Libro | Valor esperado de la detección de crecientes (KPI 2) | ISBN 978-1-449-36132-7 |

Están en esta carpeta los PDF de las referencias 2, 3 y 8, que son de acceso abierto. La referencia 4 también es de acceso abierto (CC BY 4.0), pero el editor no permite la descarga automática; se consulta en su DOI. El manual FAO-56 (10) se lee en la web de FAO, y los demás artículos y los libros están protegidos por derechos de autor o requieren acceso institucional; se consultan con el DOI, la URL o el ISBN de la tabla.
