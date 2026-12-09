"""Utilidades compartidas: retry con backoff, escritura atómica, canal gRPC y código generado."""
import json
import logging
import os
import random
import sys
import tempfile
import time

import grpc

# ---- código gRPC generado (carpeta gen/, se crea con: python -m grpc_tools.protoc ...) ----
_GEN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gen")
if _GEN not in sys.path:
    sys.path.insert(0, _GEN)
import pipelines_pb2 as pb  # noqa: E402
import pipelines_pb2_grpc as pb_grpc  # noqa: E402

log = logging.getLogger("utilidades")

# ------------------------------------------------------------------ canal gRPC
MAX_MENSAJE = 64 * 1024 * 1024          # modelos y checkpoints viajan como bytes
OPCIONES_GRPC = [
    ("grpc.max_send_message_length", MAX_MENSAJE),
    ("grpc.max_receive_message_length", MAX_MENSAJE),
    ("grpc.keepalive_time_ms", 10000),
    ("grpc.keepalive_timeout_ms", 5000),
]


def crear_canal(direccion: str):
    return grpc.insecure_channel(direccion, options=OPCIONES_GRPC)


# ------------------------------------------------------------------ retry con backoff
PASAJEROS = (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED,
             grpc.StatusCode.RESOURCE_EXHAUSTED)


def espera_backoff(intento: int, base: float, tope: float) -> float:
    """Backoff exponencial con jitter completo: al azar entre 0 y min(tope, base*2^intento).
    El azar evita que todos los nodos reintenten al mismo tiempo."""
    return random.uniform(0, min(tope, base * (2 ** intento)))


def con_reintento(fn, *, intentos=5, base=0.3, tope=8.0, que="rpc"):
    """Llama fn() y reintenta solo errores pasajeros. Es seguro porque las operaciones son
    idempotentes (job_id + intento). Si se agotan los intentos, relanza el error."""
    for i in range(intentos):
        try:
            return fn()
        except grpc.RpcError as e:
            if e.code() not in PASAJEROS or i == intentos - 1:
                raise
            espera = espera_backoff(i, base, tope)
            log.warning("%s falló (%s); reintento %d/%d en %.2fs", que, e.code().name,
                        i + 1, intentos - 1, espera)
            time.sleep(espera)


# ------------------------------------------------------------------ escritura atómica
def escribir_atomico(ruta: str, datos: bytes) -> None:
    """Escribe en un temporal y lo renombra: nadie puede leer un archivo a medias."""
    carpeta = os.path.dirname(os.path.abspath(ruta))
    os.makedirs(carpeta, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=carpeta, prefix=".tmp_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(datos)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, ruta)            # renombrar es atómico en el mismo disco
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def escribir_json_atomico(ruta: str, obj) -> None:
    escribir_atomico(ruta, json.dumps(obj, indent=2, sort_keys=True).encode())
