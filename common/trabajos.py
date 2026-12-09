"""job_id determinista, validación de configuraciones, grid search y hash de los datos.

IDEMPOTENCIA: el job_id se calcula con hashlib a partir de
    (modelo, configuración completa, versión de los datos, semilla)
así que el mismo trabajo SIEMPRE tiene el mismo job_id, lo envíe quien lo envíe.
"""
import hashlib
import itertools
import json
import os

from common.config import DEFAULTS, MODELOS, OBJETIVOS

# Archivos que forman los datos preparados. Su contenido define la versión de los datos.
ARCHIVOS_DATOS = ("objetos.csv", "recortes.npy", "recortes_meta.csv")
ARCHIVO_VERSION = "VERSION_DATOS"


def canonico(obj) -> str:
    """JSON con llaves ordenadas: dos dicts iguales siempre dan el mismo texto."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


# ------------------------------------------------------------------ versión de los datos
def hash_datos(carpeta: str) -> str:
    """SHA-256 del contenido de los datos preparados (primeros 16 caracteres).
    Si una laptop tiene un solo byte distinto, su hash no coincide."""
    h = hashlib.sha256()
    for nombre in ARCHIVOS_DATOS:
        h.update(nombre.encode())
        with open(os.path.join(carpeta, nombre), "rb") as f:
            for bloque in iter(lambda: f.read(1 << 20), b""):
                h.update(bloque)
    return h.hexdigest()[:16]


def leer_version(carpeta: str):
    p = os.path.join(carpeta, ARCHIVO_VERSION)
    return open(p).read().strip() if os.path.exists(p) else None


# ------------------------------------------------------------------ validación
def _forzar_tipo(llave, valor, defecto):
    """Convierte el valor al tipo del valor por defecto (1 -> 1.0 si es float)."""
    es_num = isinstance(valor, (int, float)) and not isinstance(valor, bool)
    if isinstance(defecto, bool):
        if not isinstance(valor, bool):
            raise ValueError(f"'{llave}' debe ser true o false")
        return valor
    if isinstance(defecto, int):
        if not es_num or int(valor) != valor:
            raise ValueError(f"'{llave}' debe ser entero")
        return int(valor)
    if isinstance(defecto, float):
        if not es_num:
            raise ValueError(f"'{llave}' debe ser numérico")
        return float(valor)
    if isinstance(defecto, list):
        if not isinstance(valor, list) or not valor or not all(
                isinstance(x, (int, float)) and not isinstance(x, bool) and int(x) == x
                for x in valor):
            raise ValueError(f"'{llave}' debe ser una lista de enteros")
        return [int(x) for x in valor]
    if not isinstance(valor, str):
        raise ValueError(f"'{llave}' debe ser texto")
    return valor


def completar_config(modelo: str, cfg: dict) -> dict:
    """Valida y completa con los valores por defecto. Lanza ValueError si algo está mal."""
    if modelo not in MODELOS:
        raise ValueError(f"modelo '{modelo}' no soportado; use uno de {list(MODELOS)}")
    if not isinstance(cfg, dict):
        raise ValueError("la configuración debe ser un objeto JSON")
    defaults = DEFAULTS[modelo]
    desconocidas = set(cfg) - set(defaults)
    if desconocidas:
        raise ValueError(f"hiperparámetros desconocidos para {modelo}: {sorted(desconocidas)}")
    c = dict(defaults)
    for k, v in cfg.items():
        c[k] = _forzar_tipo(k, v, defaults[k])

    if modelo in ("lineal", "mlp") and c["objetivo"] not in OBJETIVOS:
        raise ValueError(f"objetivo debe ser uno de {list(OBJETIVOS)}")
    if modelo == "lineal":
        if c["tipo"] not in ("lineal", "ridge", "lasso"):
            raise ValueError("tipo debe ser lineal, ridge o lasso")
        if c["alpha"] < 0:
            raise ValueError("alpha debe ser >= 0")
    if modelo == "mlp":
        if c["epocas"] < 1 or c["lote"] < 1 or c["tasa"] <= 0 or min(c["capas"]) < 1:
            raise ValueError("epocas, lote, tasa y capas deben ser positivos")
    if modelo == "cnn":
        if c["tam_imagen"] not in (32, 64):
            raise ValueError("tam_imagen debe ser 32 o 64")
        if min(c["epocas"], c["filtros"], c["capas_conv"], c["lote"]) < 1 or c["tasa"] <= 0:
            raise ValueError("epocas, filtros, capas_conv, lote y tasa deben ser positivos")
    return c


# ------------------------------------------------------------------ job_id y grid
def calcular_job_id(modelo: str, config: dict, version_datos: str, semilla: int) -> str:
    texto = canonico({"modelo": modelo, "config": config, "datos": version_datos,
                      "semilla": int(semilla)})
    return hashlib.sha256(texto.encode()).hexdigest()[:16]


def expandir(modelo, config_base, grid, semilla, version_datos):
    """Petición -> lista de (job_id, config). Con grid hace el producto cartesiano.
    La usan el coordinador y la ejecución base, así ambos calculan los mismos job_id."""
    config_base, grid = dict(config_base or {}), dict(grid or {})
    for k, vals in grid.items():
        if not isinstance(vals, list) or not vals:
            raise ValueError(f"el grid '{k}' debe ser una lista no vacía")
    llaves = sorted(grid)
    salida, vistos = [], set()
    for combinacion in itertools.product(*(grid[k] for k in llaves)):
        cfg = dict(config_base)
        cfg.update(zip(llaves, combinacion))
        cfg = completar_config(modelo, cfg)
        jid = calcular_job_id(modelo, cfg, version_datos, semilla)
        if jid not in vistos:          # un grid con valores repetidos no duplica trabajos
            vistos.add(jid)
            salida.append((jid, cfg))
    return salida


def calcular_peticion_id(job_ids) -> str:
    return hashlib.sha256(",".join(sorted(job_ids)).encode()).hexdigest()[:12]
