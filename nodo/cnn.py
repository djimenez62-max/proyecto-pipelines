"""Pipeline 3: CNN en PyTorch (CPU) que clasifica el recorte de un objeto en
vehículo / peatón / otros. Guarda checkpoint al final de cada época."""
import io
import os
import time

import numpy as np
import torch
from torch import nn

from nodo.datos import CLASES, cargar_imagenes


def construir(filtros, capas_conv):
    capas, canales = [], 3
    for i in range(capas_conv):
        salida = filtros * (2 ** i)
        capas += [nn.Conv2d(canales, salida, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
        canales = salida
    capas += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(canales, len(CLASES))]
    return nn.Sequential(*capas)


def evaluar(modelo, x, y):
    modelo.eval()
    with torch.no_grad():
        pred = torch.cat([modelo(x[i:i + 512].float() / 255).argmax(1)
                          for i in range(0, len(x), 512)]).numpy()
    real = y.numpy()
    matriz = np.zeros((len(CLASES), len(CLASES)), dtype=int)
    np.add.at(matriz, (real, pred), 1)
    return {"exactitud": float((pred == real).mean()), "matriz_confusion": matriz.tolist(),
            "n": int(len(real))}


def entrenar(config, semilla, carpeta, ctx):
    t0 = time.time()
    torch.set_num_threads(int(os.environ.get("HILOS_TORCH", 1)))
    torch.manual_seed(semilla)

    datos = cargar_imagenes(carpeta, config["tam_imagen"])
    (xe, ye), (xv, yv), (xp, yp) = datos["entrenamiento"], datos["validacion"], datos["prueba"]

    modelo = construir(config["filtros"], config["capas_conv"])
    opt = torch.optim.Adam(modelo.parameters(), lr=config["tasa"])
    perdida_fn = nn.CrossEntropyLoss()
    epocas, lote, inicio, perdidas = config["epocas"], config["lote"], 0, []

    ck = ctx.cargar_checkpoint()
    if ck:
        modelo.load_state_dict(ck["modelo"])
        opt.load_state_dict(ck["opt"])
        inicio, perdidas = ck["epoca"], ck["perdidas"]

    n = len(xe)
    for epoca in range(inicio, epocas):
        modelo.train()
        orden = torch.randperm(n, generator=torch.Generator().manual_seed(semilla * 1000 + epoca))
        total = 0.0
        for k, i in enumerate(range(0, n, lote)):
            if k % 20 == 0:
                ctx.revisar_cancelacion()
            idx = orden[i:i + lote]
            opt.zero_grad()
            perdida = perdida_fn(modelo(xe[idx].float() / 255), ye[idx])
            perdida.backward()
            opt.step()
            total += perdida.item() * len(idx)
        perdidas.append(total / n)
        exactitud_val = evaluar(modelo, xv, yv)["exactitud"]
        ctx.progreso(epoca + 1, epocas, perdidas[-1], val_exactitud=exactitud_val,
                     retomado_desde=inicio)
        if epoca + 1 < epocas:
            ctx.guardar_checkpoint(epoca + 1, {"modelo": modelo.state_dict(),
                                               "opt": opt.state_dict(), "epoca": epoca + 1,
                                               "perdidas": perdidas})

    metricas = {"entrenamiento": evaluar(modelo, xe, ye), "val": evaluar(modelo, xv, yv),
                "prueba": evaluar(modelo, xp, yp), "clases": CLASES,
                "perdida_final": perdidas[-1], "retomado_desde_epoca": inicio,
                "segundos": time.time() - t0}
    buf = io.BytesIO()
    torch.save({"estado": modelo.state_dict(), "config": config, "clases": CLASES}, buf)
    return metricas, buf.getvalue(), "torch-state-dict"
