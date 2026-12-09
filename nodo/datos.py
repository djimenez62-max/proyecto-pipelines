"""Carga de los datos YA PREPARADOS y métricas. La usan los tres pipelines."""
import os

import numpy as np
import pandas as pd

VARIABLES = ["distancia", "ancho", "largo", "alto", "visibilidad"]   # + categoría (one-hot)
CLASES = ["vehiculo", "peaton", "otros"]
PARTICIONES = ("entrenamiento", "validacion", "prueba")


class Cancelado(Exception):
    """El coordinador pidió abandonar el trabajo (ya terminó o lo tiene otro intento)."""


def cargar_tabla(carpeta, objetivo):
    """objetos.csv -> {partición: (X, y)} y los nombres de las variables.
    La variable a predecir nunca se usa como entrada."""
    df = pd.read_csv(os.path.join(carpeta, "objetos.csv"))
    columnas = [c for c in VARIABLES if c != objetivo]
    categorias = sorted(df["categoria"].unique())
    onehot = np.stack([(df["categoria"] == c).to_numpy(np.float64) for c in categorias], axis=1)
    X = np.concatenate([df[columnas].to_numpy(np.float64), onehot], axis=1)
    y = df[objetivo].to_numpy(np.float64)
    validas = ~(np.isnan(X).any(axis=1) | np.isnan(y))   # la velocidad puede venir vacía
    salida = {}
    for p in PARTICIONES:
        m = validas & (df["particion"].to_numpy() == p)
        if not m.any():
            raise ValueError(f"la partición '{p}' no tiene filas")
        salida[p] = (X[m], y[m])
    return salida, columnas + [f"cat:{c}" for c in categorias]


def cargar_imagenes(carpeta, tam):
    """recortes.npy (N, 64, 64, 3) -> {partición: (imágenes uint8 N×3×tam×tam, clases)}."""
    import torch
    import torch.nn.functional as F
    meta = pd.read_csv(os.path.join(carpeta, "recortes_meta.csv"))
    imgs = np.load(os.path.join(carpeta, "recortes.npy"), mmap_mode="r")
    salida = {}
    for p in PARTICIONES:
        idx = np.flatnonzero(meta["particion"].to_numpy() == p)
        x = torch.from_numpy(np.ascontiguousarray(imgs[idx])).permute(0, 3, 1, 2).contiguous()
        if tam != x.shape[-1]:                       # reducir 64 -> 32 promediando píxeles
            x = F.avg_pool2d(x.float(), x.shape[-1] // tam).round().to(torch.uint8)
        y = torch.tensor(meta["clase"].to_numpy()[idx], dtype=torch.long)
        salida[p] = (x, y)
    return salida


def metricas_regresion(y, pred):
    err = y - pred
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {"rmse": float(np.sqrt(np.mean(err ** 2))),
            "r2": 1.0 - float(np.sum(err ** 2)) / ss_tot if ss_tot > 0 else 0.0,
            "n": int(len(y))}
