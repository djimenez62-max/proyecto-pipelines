"""Pipeline 1: regresión lineal (LinearRegression, Ridge o Lasso) sobre objetos.csv.

Los tres pipelines tienen la misma interfaz:
    entrenar(config, semilla, carpeta_datos, ctx) -> (metricas, modelo_bytes, formato)
"""
import io
import pickle
import time

from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from nodo.datos import cargar_tabla, metricas_regresion


def entrenar(config, semilla, carpeta, ctx):
    t0 = time.time()
    datos, nombres = cargar_tabla(carpeta, config["objetivo"])            # 1. cargar
    (Xe, ye), (Xv, yv), (Xp, yp) = datos["entrenamiento"], datos["validacion"], datos["prueba"]

    escalador = None                                                       # 2. preparar
    if config["normalizar"]:
        escalador = StandardScaler().fit(Xe)                               # solo con train
        Xe, Xv, Xp = escalador.transform(Xe), escalador.transform(Xv), escalador.transform(Xp)

    if config["tipo"] == "lineal":                                         # 3. entrenar
        modelo = LinearRegression()
    elif config["tipo"] == "ridge":
        modelo = Ridge(alpha=config["alpha"], random_state=semilla)
    else:
        modelo = Lasso(alpha=config["alpha"], max_iter=20000, random_state=semilla)
    ctx.revisar_cancelacion()
    modelo.fit(Xe, ye)

    metricas = {                                                           # 4. evaluar
        "entrenamiento": metricas_regresion(ye, modelo.predict(Xe)),
        "val": metricas_regresion(yv, modelo.predict(Xv)),
        "prueba": metricas_regresion(yp, modelo.predict(Xp)),
        "segundos": time.time() - t0,
    }
    ctx.progreso(1, 1, metricas["entrenamiento"]["rmse"], val_rmse=metricas["val"]["rmse"])

    buf = io.BytesIO()                                                     # 5. guardar
    pickle.dump({"modelo": modelo, "escalador": escalador, "variables": nombres,
                 "config": config}, buf)
    return metricas, buf.getvalue(), "pickle-sklearn"
