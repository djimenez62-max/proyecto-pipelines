# Servidor distribuido de pipelines de entrenamiento

**Integrantes:** Daniel Jimenez Ortega · Luis Fabian Hernandez Herrera · Edwin Alejandro González Venegas · América Fernanda Suárez Vázquez
**Video del proyecto:** https://www.youtube.com/watch?v=9EbY0sZdlGI

Sistema distribuido que recibe peticiones para entrenar tres modelos sobre **nuScenes mini**
(regresión lineal, MLP y CNN), las convierte en trabajos con un `job_id` determinista y los
reparte entre nodos en **4 laptops** conectadas a la misma red. Todo corre en Docker y se
comunica por gRPC. Tolera la caída de nodos y del coordinador, no duplica resultados y
muestra todo en un dashboard en tiempo real.

- Arquitectura, patrones y tolerancia a fallos: [`docs/arquitectura.md`](docs/arquitectura.md)
- Reporte de medición: [`docs/reporte_medicion.md`](docs/reporte_medicion.md)
- Bitácora de experimentos: [`docs/bitacora.md`](docs/bitacora.md)

## Estructura

| Carpeta | Contenido |
|---|---|
| `proto/` | `pipelines.proto`, el contrato gRPC |
| `common/` | configuración, `job_id` y hash de datos, retry con backoff, escritura atómica |
| `coordinador/` | servidor gRPC, cola de trabajos (SQLite), eventos para el dashboard |
| `nodo/` | el nodo y los tres pipelines: `lineal.py`, `mlp.py`, `cnn.py` |
| `cliente/` | cliente de línea de comandos |
| `dashboard/` | página en tiempo real |
| `preparacion/` | preparación de datos de nuScenes y empaquetado del zip |
| `medicion/` | conjunto de referencia, ejecución base y medición con 1, 2 y 4 nodos |
| `experimentos/` | experimentos propios de la bitácora |
| `pruebas/` | prueba automática y guion de la demo |

## Requisitos

- Windows con **Docker Desktop** (WSL 2) y **Git** en las 4 laptops, todas en la misma red.
- Solo en la laptop que prepara los datos: Python 3.10+ y nuScenes mini.

## Levantar el sistema desde cero

Los comandos son para **PowerShell**, dentro de la carpeta del proyecto.

### 1. Preparar los datos (una sola vez, en una sola laptop)

Copiar nuScenes mini a `nuscenes\` (debe tener `v1.0-mini\`, `samples\` y `maps\`) y correr:

```powershell
python -m venv .venv-datos
.venv-datos\Scripts\activate
pip install nuscenes-devkit==1.2.0 pandas==2.2.3
python preparacion\preparar_datos.py --nuscenes nuscenes --salida datos_preparados
python preparacion\empaquetar.py
```

Se crea `datos_preparados\` (objetos.csv, recortes.npy, recortes_meta.csv, particion.json y
`VERSION_DATOS`, el hash del contenido) y `datos_preparados.zip`. El zip se pasa a las otras
3 laptops y se descomprime en la raíz del proyecto. **Ninguna otra laptop necesita nuScenes.**

### 2. Laptop del coordinador

```powershell
# una sola vez, como administrador: permitir que las otras laptops lleguen al puerto 50051
New-NetFirewallRule -DisplayName "Coordinador gRPC" -Direction Inbound -Protocol TCP -LocalPort 50051 -Action Allow

docker compose -f compose.coordinador.yml up -d --build
ipconfig        # anotar la "Dirección IPv4" de esta laptop
```

Dashboard: <http://localhost:8090>

### 3. Cada laptop (incluida la del coordinador): un nodo

```powershell
copy .env.ejemplo .env      # editar NODO_ID y DIRECCION_COORDINADOR=<IP>:50051
docker compose -f compose.nodo.yml up -d --build
docker compose -f compose.nodo.yml ps     # debe decir "healthy"
```

En la laptop del coordinador se deja `DIRECCION_COORDINADOR=host.docker.internal:50051`.

### 4. Enviar trabajos y consultar

```powershell
docker compose -f compose.coordinador.yml run --rm herramientas python -m cliente.cliente estado
docker compose -f compose.coordinador.yml run --rm herramientas python -m cliente.cliente referencia --esperar
docker compose -f compose.coordinador.yml run --rm herramientas python -m cliente.cliente enviar --modelo mlp --config '{"epocas": 20}' --grid '{"tasa": [0.001, 0.01]}'
docker compose -f compose.coordinador.yml run --rm herramientas python -m cliente.cliente resumen --peticion <peticion_id>
docker compose -f compose.coordinador.yml run --rm herramientas python -m cliente.cliente resultado --job <job_id>
```

Un modelo distinto de `lineal`, `mlp` o `cnn` se rechaza con `INVALID_ARGUMENT`.

Hiperparámetros: lineal `tipo` (lineal/ridge/lasso), `alpha`, `normalizar`, `objetivo` ·
MLP `capas`, `tasa`, `epocas`, `lote`, `normalizar`, `objetivo` · CNN `filtros`,
`capas_conv`, `tasa`, `epocas`, `tam_imagen` (32/64), `lote`. Objetivos: `puntos_lidar`,
`puntos_radar`, `velocidad`.

### 5. Medir la reducción de tiempo

```powershell
# a) T_base: sin el sistema, en UNA laptop, con los mismos límites que un nodo
docker compose -f compose.nodo.yml run --rm base

# b) T_distribuido: dejar encendidos exactamente N nodos y medir (3 repeticiones cada uno)
docker compose -f compose.coordinador.yml run --rm herramientas python medicion/medir.py --nodos 1
docker compose -f compose.coordinador.yml run --rm herramientas python medicion/medir.py --nodos 2
docker compose -f compose.coordinador.yml run --rm herramientas python medicion/medir.py --nodos 4

# c) reporte con tiempos, % de reducción y comparación de métricas contra la base
docker compose -f compose.coordinador.yml run --rm herramientas python medicion/medir.py --reporte 
```

Calibrar la CNN antes de medir (que un trabajo dure al menos 1 minuto) y ajustar `epocas` en
`medicion/referencia.json`:
`docker compose -f compose.nodo.yml run --rm base python medicion/base.py --datos /datos --solo cnn --limite 1`

### 6. Experimentos propios

```powershell
docker compose -f compose.coordinador.yml run --rm herramientas python experimentos/correr_experimento.py experimentos/exp1.json
```

### 7. Demostración con falla inyectada

```powershell
docker compose -f compose.coordinador.yml run --rm herramientas python pruebas/demo_falla.py
```

Hace un envío repetido (un solo trabajo) y pide detener el nodo que corre una CNN a media
ejecución (`docker compose -f compose.nodo.yml stop nodo` en esa laptop). El dashboard
muestra el nodo caído, la reasignación y el trabajo retomado desde su checkpoint.

Otras pruebas para la demo:

| Prueba | Cómo | Qué debe pasar |
|---|---|---|
| Nodo lento | En una laptop `INYECTAR_RETRASO_S=30` en `.env` y en el coordinador `PLAZO_CNN_S=90` | Se vence el plazo y el trabajo se reasigna; el resultado tardío se descarta |
| Se cae el coordinador | `docker compose -f compose.coordinador.yml restart coordinador` | La cola se recupera de disco y los trabajos siguen |
| Datos alterados | Modificar un archivo de `datos_preparados` en una laptop | Ese nodo sale "no listo" y no recibe trabajos |
| Se cae el dashboard | `docker compose -f compose.coordinador.yml stop dashboard` | El entrenamiento sigue igual |

### Probar todo en una sola laptop (sin las demás)

```powershell
docker compose -f compose.coordinador.yml up -d --build
docker compose -f compose.nodo.yml up -d --build --scale nodo=2
```

Prueba automática sin Docker (datos sintéticos):
`python preparacion\preparar_datos.py --sinteticos --salida datos_prueba` y luego
`python pruebas\prueba_rapida.py`.

## Dónde se cumple cada requisito

| Requisito | Dónde |
|---|---|
| Tres pipelines con la misma interfaz | `nodo/lineal.py`, `nodo/mlp.py`, `nodo/cnn.py` |
| Imagen de nodo con versiones fijas, solo CPU, límites y health check | `Dockerfile.nodo`, `requisitos_nodo.txt`, `compose.nodo.yml` |
| Docker y gRPC | `compose.*.yml`, `proto/pipelines.proto` |
| Patrones (5 del núcleo + 3 recomendados) | `docs/arquitectura.md` |
| Tolerancia a fallos e idempotencia | `docs/arquitectura.md`, `pruebas/` |
| Reducción de tiempo y métricas correctas | `medicion/`, `docs/reporte_medicion.md` |
| Experimentos documentados | `experimentos/`, `docs/bitacora.md` |
| Dashboard (extra) | `dashboard/` |
