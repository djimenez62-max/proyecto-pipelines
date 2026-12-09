"""Pipeline 2: MLP en PyTorch (CPU). Misma tarea que la regresión lineal, para compararlas.

Determinismo: el orden de los lotes de cada época sale de (semilla, época). Por eso un
entrenamiento retomado desde un checkpoint da EXACTAMENTE las mismas métricas que uno que
nunca se interrumpió.
"""
import io
import os
import time

import numpy as np
import torch
from torch import nn

from nodo.datos import cargar_tabla, metricas_regresion

CHECKPOINT_CADA = int(os.environ.get("CHECKPOINT_CADA", 5))   # épocas


def entrenar(config, semilla, carpeta, ctx):
    t0 = time.time()
    torch.set_num_threads(int(os.environ.get("HILOS_TORCH", 1)))
    torch.manual_seed(semilla)

    datos, nombres = cargar_tabla(carpeta, config["objetivo"])
    (Xe, ye), (Xv, yv), (Xp, yp) = datos["entrenamiento"], datos["validacion"], datos["prueba"]
    mu, sd = Xe.mean(0), Xe.std(0)
    sd[sd == 0] = 1.0
    if not config["normalizar"]:
        mu, sd = np.zeros_like(mu), np.ones_like(sd)
    y_mu, y_sd = float(ye.mean()), float(ye.std() or 1.0)

    def tensor(X):
        return torch.tensor((X - mu) / sd, dtype=torch.float32)

    Xe_t, Xv_t, Xp_t = tensor(Xe), tensor(Xv), tensor(Xp)
    ye_t = torch.tensor((ye - y_mu) / y_sd, dtype=torch.float32)

    capas, d = [], Xe_t.shape[1]
    for h in config["capas"]:
        capas += [nn.Linear(d, h), nn.ReLU()]
        d = h
    modelo = nn.Sequential(*capas, nn.Linear(d, 1))
    opt = torch.optim.Adam(modelo.parameters(), lr=config["tasa"])
    perdida_fn = nn.MSELoss()
    epocas, lote, inicio, perdidas = config["epocas"], config["lote"], 0, []

    ck = ctx.cargar_checkpoint()                    # ¿otro nodo ya avanzó este job_id?
    if ck:
        modelo.load_state_dict(ck["modelo"])
        opt.load_state_dict(ck["opt"])
        inicio, perdidas = ck["epoca"], ck["perdidas"]

    n = Xe_t.shape[0]
    for epoca in range(inicio, epocas):
        ctx.revisar_cancelacion()
        modelo.train()
        orden = torch.randperm(n, generator=torch.Generator().manual_seed(semilla * 1000 + epoca))
        total = 0.0
        for i in range(0, n, lote):
            idx = orden[i:i + lote]
            opt.zero_grad()
            perdida = perdida_fn(modelo(Xe_t[idx]).squeeze(1), ye_t[idx])
            perdida.backward()
            opt.step()
            total += perdida.item() * len(idx)
        perdidas.append(total / n)
        ctx.progreso(epoca + 1, epocas, perdidas[-1], retomado_desde=inicio)
        if (epoca + 1) % CHECKPOINT_CADA == 0 and epoca + 1 < epocas:
            ctx.guardar_checkpoint(epoca + 1, {"modelo": modelo.state_dict(),
                                               "opt": opt.state_dict(), "epoca": epoca + 1,
                                               "perdidas": perdidas})

    modelo.eval()

    def predecir(X):
        with torch.no_grad():
            return modelo(X).squeeze(1).numpy().astype(np.float64) * y_sd + y_mu

    metricas = {
        "entrenamiento": metricas_regresion(ye, predecir(Xe_t)),
        "val": metricas_regresion(yv, predecir(Xv_t)),
        "prueba": metricas_regresion(yp, predecir(Xp_t)),
        "perdida_final": perdidas[-1], "retomado_desde_epoca": inicio,
        "segundos": time.time() - t0,
    }
    buf = io.BytesIO()
    torch.save({"estado": modelo.state_dict(), "config": config, "variables": nombres,
                "mu": mu.tolist(), "sd": sd.tolist(), "y_mu": y_mu, "y_sd": y_sd}, buf)
    return metricas, buf.getvalue(), "torch-state-dict"
