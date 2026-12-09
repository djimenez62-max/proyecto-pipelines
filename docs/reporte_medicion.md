# Reporte de medición

**Equipo:** (nombres de los 4 integrantes)

Conjunto de referencia: 34 trabajos · datos `1c5d4d52b75e61d6` · semilla 42 · partición por escena 6/2/2.

reducción (%) = (T_base − T_distribuido) / T_base × 100

| Configuración | Repeticiones | Promedio (s) | Desv. est. (s) | Reducción (%) |
|---|---:|---:|---:|---:|
| Base (1 nodo, sin sistema) | 3 | 1380.1 | 9.6 | — |
| 1 nodo(s) | 3 | 1384.0 | 3.7 | -0.3 |

## Detalle por configuración

- **1 nodo(s):** arranque 8.5s, trabajos por nodo {'laptop-aa9ec8': 34}, reasignaciones 0, fallidos 0.
  - mlp: 18 trabajos, diferencia máxima vs base 0.00e+00 (tolerancia 1e-04) → coinciden
  - cnn: 8 trabajos, diferencia máxima vs base 0.00e+00 (tolerancia 1e-03) → coinciden
  - lineal: 8 trabajos, diferencia máxima vs base 0.00e+00 (tolerancia 1e-06) → coinciden

## Métricas de referencia (ejecución base, mejor de cada modelo en validación)

| Modelo | Mejor configuración | Validación | Prueba |
|---|---|---|---|
| lineal | `{"tipo": "lasso", "alpha": 10.0, "normalizar": true, "objetivo": "puntos_lidar"}` | RMSE 124.65, R² -0.202 | RMSE 143.24, R² 0.099 |
| mlp | `{"capas": [128, 64], "tasa": 0.01, "epocas": 40, "lote": 256, "objetivo": "puntos_lidar", "normalizar": true}` | RMSE 54.16, R² 0.773 | RMSE 56.35, R² 0.860 |
| cnn | `{"filtros": 8, "capas_conv": 2, "tasa": 0.001, "epocas": 15, "tam_imagen": 32, "lote": 64}` | exactitud 0.795 | exactitud 0.459 |
