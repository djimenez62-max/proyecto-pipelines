# Reporte de medición

**Equipo:** Daniel Jimenez Ortega · Luis Fabian Hernandez Herrera · Edwin Alejandro González Venegas · América Fernanda Suárez Vázquez

Conjunto de referencia: 34 trabajos · datos `1c5d4d52b75e61d6` · semilla 42 · partición por escena 6/2/2.

reducción (%) = (T_base − T_distribuido) / T_base × 100

| Configuración | Repeticiones | Promedio (s) | Desv. est. (s) | Reducción (%) |
|---|---:|---:|---:|---:|
| Base (1 nodo, sin sistema) | 3 | 1380.1 | 9.6 | — |
| 1 nodo(s) | 3 | 1384.0 | 3.7 | -0.3 |
| 2 nodo(s) | 2 | 1091.6 | 5.1 | 20.9 |
| 4 nodo(s) | 3 | 543.3 | 22.2 | 60.6 |

## Detalle por configuración

- **1 nodo(s):** arranque 8.5s, trabajos por nodo {'laptop-aa9ec8': 34}, reasignaciones 0, fallidos 0.
  - mlp: 18 trabajos, diferencia máxima vs base 0.00e+00 (tolerancia 1e-04) → coinciden
  - cnn: 8 trabajos, diferencia máxima vs base 0.00e+00 (tolerancia 1e-03) → coinciden
  - lineal: 8 trabajos, diferencia máxima vs base 0.00e+00 (tolerancia 1e-06) → coinciden
- **2 nodo(s):** arranque 11.4s, trabajos por nodo {'laptop1-6568aa': 20, 'laptop4-0c99de': 14}, reasignaciones 0, fallidos 0.
  - mlp: 18 trabajos, diferencia máxima vs base 0.00e+00 (tolerancia 1e-04) → coinciden
  - cnn: 8 trabajos, diferencia máxima vs base 0.00e+00 (tolerancia 1e-03) → coinciden
  - lineal: 8 trabajos, diferencia máxima vs base 0.00e+00 (tolerancia 1e-06) → coinciden
- **4 nodo(s):** arranque 11.4s, trabajos por nodo {'laptop1-6568aa': 9, 'laptop4-0c99de': 4, 'laptop2-c5229e': 10, 'laptop3-51a5a3': 11}, reasignaciones 0, fallidos 0.
  - mlp: 18 trabajos, diferencia máxima vs base 1.29e+00 (tolerancia 1e-04) → NO coinciden
  - cnn: 8 trabajos, diferencia máxima vs base 1.51e-02 (tolerancia 1e-03) → NO coinciden
  - lineal: 8 trabajos, diferencia máxima vs base 0.00e+00 (tolerancia 1e-06) → coinciden

## Métricas de referencia (ejecución base, mejor de cada modelo en validación)

| Modelo | Mejor configuración | Validación | Prueba |
|---|---|---|---|
| lineal | `{"tipo": "lasso", "alpha": 10.0, "normalizar": true, "objetivo": "puntos_lidar"}` | RMSE 124.65, R² -0.202 | RMSE 143.24, R² 0.099 |
| mlp | `{"capas": [128, 64], "tasa": 0.01, "epocas": 40, "lote": 256, "objetivo": "puntos_lidar", "normalizar": true}` | RMSE 54.16, R² 0.773 | RMSE 56.35, R² 0.860 |
| cnn | `{"filtros": 8, "capas_conv": 2, "tasa": 0.001, "epocas": 15, "tam_imagen": 32, "lote": 64}` | exactitud 0.795 | exactitud 0.459 |

## Notas para interpretar los resultados

- **Misma laptop = mismas métricas.** La ejecución base y el sistema con 1 nodo corrieron en la laptop1 y sus métricas coinciden exactamente (diferencia 0) en los tres modelos.
- **Laptops con procesadores distintos.** Con 2 y 4 nodos, la regresión lineal coincide siempre. En MLP y CNN, los trabajos que corrieron en laptop1 y laptop4 coinciden exactamente; en laptop2 y laptop3 aparecen diferencias de punto flotante (su procesador redondea distinto) que el entrenamiento amplifica, sobre todo con tasa 0.01. Aun así, **el mejor modelo de cada tipo es el mismo y con las mismas métricas** que en la base.
- **Hardware distinto.** En la CNN, laptop2, laptop3 y laptop4 fueron 1.6, 1.5 y 1.3 veces más rápidas que la laptop1 donde se midió T_base: parte de la reducción con 4 nodos viene de ese hardware más rápido, no solo de repartir el trabajo.
- **Límite de la reducción.** Un trabajo no se divide entre laptops: el total nunca baja de lo que tarda la CNN más pesada (16 filtros, 64x64), ~870 s en la laptop1.
- **Por qué 2 nodos redujo poco (20.9 %).** Los nodos piden trabajo cuando se desocupan (consumidores competidores) y la cola ordena por tipo de modelo, no por el costo de cada CNN. La laptop1 se desocupó primero y tomó las 2 CNN pesadas, que empezaron hasta el minuto 3 en la laptop más lenta, mientras la laptop4 quedó sin trabajo los últimos ~13 min. Mejora posible: despachar primero las CNN más pesadas (regla LPT por costo estimado).
- **Falla real durante la medición.** En un primer intento de la medición con 2 nodos se cortó la red ~10 min: el coordinador marcó caído el nodo sin red y reasignó sus 2 trabajos. Esa corrida se descartó y se repitió completa.
