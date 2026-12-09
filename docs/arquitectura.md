# Arquitectura

## Diagrama

```mermaid
flowchart LR
    U[Cliente / herramientas<br/>medición · experimentos · demo] -- gRPC --> C

    subgraph L1[Laptop 1]
        C[Coordinador<br/>cola + estados + vigilancia]
        DB[(SQLite: cola<br/>resultados<br/>checkpoints)]
        D[Dashboard :8090]
        N1[Nodo laptop1]
        C --- DB
        C -- stream gRPC de eventos --> D
    end

    N1 -- latido · pedir trabajo · progreso · checkpoint · resultado --> C
    N2[Nodo laptop2] -- gRPC por la red local --> C
    N3[Nodo laptop3] -- gRPC por la red local --> C
    N4[Nodo laptop4] -- gRPC por la red local --> C

    Z[[datos_preparados.zip<br/>misma copia en cada laptop]] -.-> N1 & N2 & N3 & N4
```

Cada nodo es un contenedor Docker con los tres pipelines (lineal, MLP y CNN). Un nodo corre
cada trabajo en **su propio proceso**, así varios trabajos usan núcleos distintos y cancelar
uno es terminar su proceso.

## Recorrido de un trabajo

1. El cliente llama `Enviar(modelo, config, grid, semilla)`. Si el modelo no es `lineal`,
   `mlp` o `cnn`, la respuesta es `INVALID_ARGUMENT`.
2. El coordinador completa la configuración con los valores por defecto, expande el grid y
   calcula el `job_id` de cada combinación con SHA-256 de
   *(modelo, configuración, versión de datos, semilla)*. Si el `job_id` ya existe, no crea
   nada nuevo: devuelve el que ya existe.
3. Los nodos que tienen cupo libre llaman `PedirTrabajo`. El coordinador entrega primero los
   trabajos pesados (CNN → MLP → lineal) y marca el trabajo `CORRIENDO` con un número de
   **intento** y un **plazo** según el modelo.
4. El nodo entrena. Cada época reporta su progreso y, en MLP y CNN, sube un checkpoint al
   coordinador.
5. El nodo entrega el resultado (métricas y modelo). El coordinador lo acepta solo si viene
   del intento vigente y el trabajo no tenía resultado. Lo guarda con escritura atómica.

## Patrones de diseño

| Patrón | Qué problema resuelve aquí | Dónde está |
|---|---|---|
| **Coordinador con cola de trabajos** | Un solo lugar recibe las peticiones, genera los trabajos del grid, guarda su estado (pendiente, corriendo, terminado, fallido), los asigna y reasigna los de un nodo caído. | `coordinador/cola.py` (`enviar`, `pedir`, `_devolver_a_cola`) |
| **Health check y heartbeat** | Cada nodo manda un latido cada 2 s. Tras 10 s sin latidos se marca caído y sus trabajos vuelven a la cola. Un nodo solo está "listo" si sus datos existen y su hash coincide: si no, no recibe trabajos. Docker también ve el health check. | `nodo/nodo.py` (`bucle_latido`, `revisar_datos`), `cola.vigilar`, `HEALTHCHECK` en `Dockerfile.nodo` |
| **Timeout (plazo)** | Cada llamada gRPC tiene plazo (5 s, 60 s si lleva un modelo). Cada trabajo tiene un plazo según el modelo (lineal 2 min, MLP 15 min, CNN 30 min). Si vence, se reasigna y no se espera indefinidamente a un nodo lento. | `common/config.py` (`PLAZO_S`, `PLAZO_RPC_S`), `cola.vigilar` |
| **Retry con backoff y jitter** | Errores pasajeros de red (`UNAVAILABLE`, `DEADLINE_EXCEEDED`) se reintentan con esperas crecientes y al azar, con un máximo de intentos. Es seguro porque todo es idempotente. | `common/utilidades.py` (`con_reintento`) |
| **Idempotencia (job_id)** | Reenviar, reintentar o reasignar no duplica nada. Ver la sección siguiente. | `common/trabajos.py`, `cola.enviar`, `cola.resultado` |
| **Consumidores competidores** (recomendado) | Los nodos piden trabajo cuando están libres; el coordinador no empuja. Una laptop más rápida toma más trabajos y el reparto se equilibra solo. | `PedirTrabajo`, `Nodo.servir` |
| **Bulkhead** (recomendado) | Cada nodo tiene cupos por modelo (p. ej. 4 lineales, 2 MLP, **1 CNN**) y un tope total, para que las CNN no saturen la laptop. El dashboard corre en su propio contenedor con cola de eventos acotada: si se cae o se satura, el sistema sigue. | `CUPOS` y `MAX_SIMULTANEOS`, `Nodo.cupos_libres`, `coordinador/eventos.py` |
| **Circuit Breaker** (recomendado) | Si un nodo falla o se le vence el plazo 3 veces seguidas, deja de recibir trabajos por 30 s; luego recibe uno de prueba. | `Breaker` en `coordinador/cola.py` |

## Idempotencia: qué cubre y cómo

| Lo que pide el proyecto | Cómo se cumple |
|---|---|
| Identificador determinista | `job_id = sha256(modelo, config completa, versión de datos, semilla)[:16]`. La versión de datos es a su vez el hash del contenido de los datos preparados. |
| Envío repetido | `Enviar` busca el `job_id`; si existe, responde `ya_existian` y no crea otro trabajo. |
| Resultado único | Un resultado por `job_id`. Se descarta si el trabajo ya terminó o si viene de un **intento** que ya fue reemplazado (nodo lento). |
| Escritura atómica | Modelo, métricas y checkpoints se escriben en un temporal y se renombran (`escribir_atomico`). |
| Mismo resultado al repetir | Semillas fijas, un hilo de PyTorch por trabajo y orden de lotes que depende de (semilla, época). Un trabajo retomado desde un checkpoint da exactamente las mismas métricas (lo comprueba `pruebas/prueba_rapida.py`). |

## Tolerancia a fallos

| Falla | Qué pasa |
|---|---|
| Se cae un nodo a media ejecución | A los 10 s sin latidos se marca caído; su trabajo vuelve a la cola y otra laptop lo toma. Si era MLP o CNN, **retoma desde el último checkpoint**, que vive en el coordinador y no en el nodo caído. |
| Nodo lento | Vence el plazo del trabajo; se reasigna a otro nodo y el lento queda excluido de ese trabajo. Si después entrega, su resultado se descarta (intento vencido). Demo: `INYECTAR_RETRASO_S`. |
| Resultados duplicados | Se descartan por `job_id` e intento (resultado único). |
| Falla pasajera de red | Retry con backoff. Si el coordinador no responde, el nodo sigue entrenando y reintenta la entrega. |
| Datos distintos en una laptop | Su hash no coincide: el nodo queda "no listo" y no recibe trabajos. |
| Se cae el coordinador | Docker lo reinicia (`restart: unless-stopped`). La cola está en SQLite y se recarga. Los trabajos que estaban corriendo se respetan: si su nodo sigue vivo, manda su latido y entrega normalmente; si no, a los 10 s se reasignan. Mientras el coordinador está caído, los nodos siguen entrenando y reintentan con backoff. |

## Datos

Se eligió **copia local en cada nodo**: una laptop prepara los datos una sola vez y genera
`datos_preparados.zip`, que se copia a las demás antes de medir. Es la opción más simple y
evita que el coordinador sea cuello de botella. La integridad se garantiza con el hash.
