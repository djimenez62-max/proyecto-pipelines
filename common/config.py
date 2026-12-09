"""Constantes compartidas por el coordinador, los nodos y el cliente."""
import os

# Solo estos tres modelos. Cualquier otro se rechaza con INVALID_ARGUMENT.
MODELOS = ("lineal", "mlp", "cnn")

# Variables que se pueden predecir con lineal y MLP (la del profesor es puntos_lidar).
OBJETIVOS = ("puntos_lidar", "puntos_radar", "velocidad")

# Valores por defecto. Toda configuración se completa con estos valores ANTES de calcular
# el job_id, así {"alpha": 1} y {"alpha": 1.0, "tipo": "ridge", ...} son el mismo trabajo.
DEFAULTS = {
    "lineal": {"tipo": "ridge", "alpha": 1.0, "normalizar": True, "objetivo": "puntos_lidar"},
    "mlp": {"capas": [64, 32], "tasa": 0.003, "epocas": 30, "lote": 256,
            "objetivo": "puntos_lidar", "normalizar": True},
    "cnn": {"filtros": 8, "capas_conv": 2, "tasa": 0.003, "epocas": 10, "tam_imagen": 32,
            "lote": 64},
}

# Plazo máximo de un trabajo según el modelo (segundos). Si vence, se reasigna.
PLAZO_S = {
    "lineal": int(os.environ.get("PLAZO_LINEAL_S", 120)),
    "mlp": int(os.environ.get("PLAZO_MLP_S", 900)),
    "cnn": int(os.environ.get("PLAZO_CNN_S", 1800)),
}

# Orden de despacho: primero lo pesado. Así los trabajos cortos rellenan los huecos al final
# y el tiempo total baja (es la regla LPT: "longest processing time first").
PRIORIDAD = {"cnn": 3, "mlp": 2, "lineal": 1}

# Bulkhead: cuántos trabajos de cada modelo puede correr un nodo a la vez.
CUPOS_DEFAULT = {"lineal": 4, "mlp": 3, "cnn": 2}

# Plazos de las llamadas gRPC (segundos).
PLAZO_RPC_S = 5.0
PLAZO_RPC_GRANDE_S = 60.0   # llamadas que llevan un modelo o un checkpoint en bytes

# Heartbeat: cada cuánto avisa el nodo y cuánto silencio = nodo caído.
LATIDO_S = float(os.environ.get("LATIDO_S", 2))
NODO_CAIDO_S = float(os.environ.get("NODO_CAIDO_S", 10))

# Intentos máximos de un trabajo antes de marcarlo FALLIDO.
MAX_INTENTOS = int(os.environ.get("MAX_INTENTOS", 5))
