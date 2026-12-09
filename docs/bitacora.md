# Bitácora de experimentos

**Equipo:** Daniel Jimenez Ortega · Luis Fabian Hernandez Herrera · Edwin Alejandro González Venegas · América Fernanda Suárez Vázquez

Todos los trabajos se enviaron **por el sistema distribuido**:

```
docker compose -f compose.coordinador.yml run --rm herramientas python experimentos/correr_experimento.py experimentos/exp1.json
```

El script agrega una entrada con el ID, los job_id, el modelo y los datos, la configuración y
los resultados (validación, prueba, tiempo y nodo). La **conclusión** la escribe el equipo.

## REF — Conjunto de referencia (34 trabajos)

- **ID:** REF · job_id: ver `medicion/resultados/base.json` (los mismos en todas las mediciones)
- **Hipótesis:** El MLP predecirá los puntos de lidar mejor que la regresión lineal, porque la relación entre tamaño, distancia y puntos no es lineal (los puntos caen rápido con la distancia). En la CNN, imágenes de 64x64 y más filtros darán mejor exactitud que 32x32 y 8 filtros, a cambio de más tiempo.
- **Modelo y datos:** 8 lineales + 18 MLP + 8 CNN · nuScenes v1.0-mini · partición por escena
  6/2/2 · objetivo: puntos de lidar (lineal y MLP), clase agrupada vehículo/peatón/otros (CNN)
- **Configuración:** `medicion/referencia.json` · semilla 42
- **Resultados:** ver `docs/reporte_medicion.md`. Mejor de cada modelo en validación:
  lineal Lasso alpha=10 (val R² −0.20, prueba R² 0.10) · MLP [128, 64] tasa 0.01, 40 épocas
  (val R² 0.77, prueba R² 0.86) · CNN 8 filtros, 32x32, tasa 0.001 (val 79.5 %, prueba 45.9 %).
  La CNN más ligera tarda ~70 s y la más pesada (16 filtros, 64x64) ~870 s.
- **Conclusión:** La hipótesis del MLP se cumplió con claridad: la regresión lineal ni siquiera
  supera a predecir el promedio en validación, mientras que el MLP explica ~80 % de la varianza.
  La de la CNN no: en validación ganan los modelos ligeros, pero en prueba los de 16 filtros y
  64x64 son mejores (hasta 60.6 %). La causa está en la partición por escena: validación tiene
  82 % de vehículos y prueba 54 % de peatones (y ningún objeto "otros"). La matriz de confusión
  muestra que el modelo elegido clasifica como vehículo a 1,080 de 1,457 peatones de prueba.
  Aprendimos que, con clases desbalanceadas y escenas distintas, la exactitud en validación
  engaña; una métrica balanceada por clase sería mejor criterio para elegir el modelo.

## EXP1 — Efecto de normalizar las variables

- **ID:** EXP1 · job_id: `c1a81417daf32acf`, `b6c1440c9a58beec`, `694085d9fc3edd2c`, `e7064672ab398e08`
- **Hipótesis:** Normalizar casi no cambia la regresión Ridge con alpha pequeño, pero sí ayuda al MLP, porque el descenso por gradiente es sensible a la escala de las variables.
- **Modelo y datos:** lineal, mlp · nuScenes v1.0-mini (versión de datos `1c5d4d52b75e61d6`) · partición por escena 6/2/2 · variables: distancia, tamaño, visibilidad y categoría
- **Configuración y resultados:**

| job_id | Modelo | Configuración | Métricas | Tiempo | Nodo |
|---|---|---|---|---|---|
| `c1a81417daf32acf` | lineal | `{"tipo": "ridge", "alpha": 1.0, "normalizar": true, "objetivo": "puntos_lidar"}` (semilla 42) | val RMSE 143.83 R² -0.600 · prueba RMSE 160.24 R² -0.128 | 1.7s | laptop-aa9ec8 |
| `b6c1440c9a58beec` | lineal | `{"tipo": "ridge", "alpha": 1.0, "normalizar": false, "objetivo": "puntos_lidar"}` (semilla 42) | val RMSE 142.44 R² -0.569 · prueba RMSE 160.03 R² -0.125 | 2.8s | laptop-aa9ec8 |
| `694085d9fc3edd2c` | mlp | `{"capas": [64, 32], "tasa": 0.003, "epocas": 30, "lote": 256, "objetivo": "puntos_lidar", "normalizar": true}` (semilla 42) | val RMSE 130.03 R² -0.308 · prueba RMSE 104.69 R² 0.519 | 8.8s | laptop-aa9ec8 |
| `e7064672ab398e08` | mlp | `{"capas": [64, 32], "tasa": 0.003, "epocas": 30, "lote": 256, "objetivo": "puntos_lidar", "normalizar": false}` (semilla 42) | val RMSE 43.61 R² 0.853 · prueba RMSE 60.85 R² 0.837 | 8.8s | laptop-aa9ec8 |

- **Conclusión:** La hipótesis NO se cumplió para el MLP: sin normalizar obtuvo R² 0.85 en
  validación y normalizado −0.31. En la regresión lineal casi no cambió (como esperábamos). La
  causa: también se normalizan las columnas one-hot de la categoría, y las categorías raras se
  vuelven valores enormes. `vehicle.motorcycle` aparece 105 veces en entrenamiento y 244 en
  validación; normalizada, su valor pasa de 1 a 10.9, un valor que el MLP casi no vio al entrenar,
  y extrapola mal. Aprendimos que se deben normalizar solo las variables numéricas, no las
  categóricas. Además, el trabajo de Ridge normalizado (`c1a81417daf32acf`) ya existía del
  conjunto de referencia: el sistema lo reconoció por su job_id y no lo volvió a entrenar.

## EXP2 — Otra variable a predecir: la velocidad del objeto

- **ID:** EXP2 · job_id: `50d8516b3b396bb3`, `2656a1523f8fb307`
- **Hipótesis:** La velocidad se predice peor que los puntos de lidar, porque el tamaño, la distancia y la visibilidad dicen poco de qué tan rápido se mueve un objeto; la categoría (peatón contra vehículo) será la variable que más ayude.
- **Modelo y datos:** lineal, mlp · nuScenes v1.0-mini (versión de datos `1c5d4d52b75e61d6`) · partición por escena 6/2/2 · variables: distancia, tamaño, visibilidad y categoría (objetivo: velocidad)
- **Configuración y resultados:**

| job_id | Modelo | Configuración | Métricas | Tiempo | Nodo |
|---|---|---|---|---|---|
| `50d8516b3b396bb3` | lineal | `{"tipo": "ridge", "alpha": 1.0, "normalizar": true, "objetivo": "velocidad"}` (semilla 42) | val RMSE 4.46 R² 0.102 · prueba RMSE 3.03 R² -0.003 | 1.6s | laptop-aa9ec8 |
| `2656a1523f8fb307` | mlp | `{"capas": [64, 32], "tasa": 0.003, "epocas": 30, "lote": 256, "objetivo": "velocidad", "normalizar": true}` (semilla 42) | val RMSE 4.19 R² 0.209 · prueba RMSE 3.38 R² -0.246 | 5.9s | laptop-aa9ec8 |

- **Conclusión:** La hipótesis se cumplió: la velocidad se predice mucho peor que los puntos de
  lidar (R² de 0.10 a 0.21 en validación y negativo en prueba, contra 0.77 del MLP con lidar).
  El tamaño, la distancia y la visibilidad describen cómo se ve un objeto, no qué tan rápido va:
  un auto estacionado y uno en movimiento tienen las mismas variables. Para predecir velocidad
  harían falta datos de varios cuadros seguidos (posición en el tiempo), que esta tabla no tiene.

## EXP3 — Profundidad de la CNN

- **ID:** EXP3 · job_id: `c8f9d15a8f3bb0bb`, `88736db2ea390180`
- **Hipótesis:** Una tercera capa convolucional mejora la exactitud con imágenes de 64x64, porque cada capa ve una región más grande del recorte, pero tarda más en entrenar.
- **Modelo y datos:** cnn · nuScenes v1.0-mini (versión de datos `1c5d4d52b75e61d6`) · partición por escena 6/2/2 · variables: recortes de cámara de 64x64 (clase agrupada vehículo / peatón / otros)
- **Configuración y resultados:**

| job_id | Modelo | Configuración | Métricas | Tiempo | Nodo |
|---|---|---|---|---|---|
| `c8f9d15a8f3bb0bb` | cnn | `{"filtros": 16, "capas_conv": 2, "tasa": 0.003, "epocas": 8, "tam_imagen": 64, "lote": 64}` (semilla 42) | val exactitud 0.754 · prueba exactitud 0.542 | 495.2s | laptop-aa9ec8 |
| `88736db2ea390180` | cnn | `{"filtros": 16, "capas_conv": 3, "tasa": 0.003, "epocas": 8, "tam_imagen": 64, "lote": 64}` (semilla 42) | val exactitud 0.716 · prueba exactitud 0.456 | 431.8s | laptop-aa9ec8 |

- **Conclusión:** La hipótesis NO se cumplió: con 3 capas la exactitud bajó (71.6 % contra
  75.4 % en validación y 45.6 % contra 54.2 % en prueba). Una capa más tiene más parámetros y con
  solo 8 épocas no alcanza a aprenderlos; además, cada capa reduce la imagen a la mitad (64 → 8
  píxeles), y en recortes pequeños se pierde detalle. El tiempo fue parecido porque la tercera
  capa trabaja sobre una imagen ya reducida. Para este conjunto de datos conviene más entrenar
  más épocas o balancear las clases que hacer la red más profunda.
