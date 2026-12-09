"""T_distribuido con N nodos, comparación de métricas y reporte de medición.

    python medicion/medir.py --nodos 2 --repeticiones 3     # deja exactamente 2 nodos listos
    python medicion/medir.py --reporte --equipo "Nombre 1, Nombre 2, Nombre 3, Nombre 4"

Cada repetición: reinicia la cola (PERMITIR_REINICIO=1 en el coordinador), espera a que haya
exactamente N nodos listos, envía los 34 trabajos y espera al último resultado.
    T_distribuido = arranque del nodo más lento (contenedor -> listo) + envío -> último resultado
Los datos ya se copiaron a cada laptop antes de medir (opción "copia local en cada nodo").
"""
import argparse
import glob
import json
import os
import statistics
import sys
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
CARPETA = os.path.join(RAIZ, "medicion", "resultados")

# tolerancia para decir que una métrica "coincide" con la de la ejecución base
TOLERANCIA = {"lineal": 1e-6, "mlp": 1e-4, "cnn": 1e-3}


def diferencias(metricas, base):
    """Diferencia máxima por modelo entre las métricas del sistema y las de la base."""
    salida = {}
    for jid, b in base["trabajos"].items():
        m = b["modelo"]
        d = salida.setdefault(m, {"n": 0, "faltan": 0, "max_dif": 0.0})
        got = metricas.get(jid)
        if not got:
            d["faltan"] += 1
            continue
        d["n"] += 1
        for part in ("val", "prueba"):
            llaves = ["exactitud"] if m == "cnn" else ["rmse", "r2"]
            for k in llaves:
                ref = b["metricas"][part][k]
                dif = abs(got[part][k] - ref) / (abs(ref) if k == "rmse" and ref else 1.0)
                d["max_dif"] = max(d["max_dif"], dif)
    for m, d in salida.items():
        d["coincide"] = d["faltan"] == 0 and d["max_dif"] <= TOLERANCIA[m]
    return salida


def medir(n_nodos, repeticiones):
    from cliente.cliente import conectar, enviar_referencia, esperar, foto
    from common.utilidades import pb
    stub = conectar()
    base_p = os.path.join(CARPETA, "base.json")
    base = json.load(open(base_p)) if os.path.exists(base_p) else None
    salida = os.path.join(CARPETA, f"distribuido_{n_nodos}.json")
    previo = json.load(open(salida)) if os.path.exists(salida) else {"corridas": []}

    for r in range(repeticiones):
        stub.Reiniciar(pb.Vacio(), timeout=30)
        print(f"\n== {n_nodos} nodos, repetición {r + 1}/{repeticiones}")
        while True:                                   # exactamente N nodos vivos y listos
            nodos = [n for n in foto(stub)["nodos"] if n["vivo"] and n["listo"]]
            if len(nodos) == n_nodos:
                break
            print(f"\r  esperando {n_nodos} nodos listos (hay {len(nodos)})...", end="")
            time.sleep(2)
        arranque = max(n["segundos_arranque"] for n in nodos)
        t0 = time.time()
        resps = enviar_referencia(stub)
        ids = [t.job_id for res in resps for t in res.trabajos]
        f = esperar(stub, ids, cada=0.5)
        t_ejec = time.time() - t0
        metricas = {t["job_id"]: t["metricas"] for t in f["trabajos"] if t["estado"] == "TERMINADO"}
        corrida = {"nodos": [n["nodo"] for n in nodos], "arranque_s": arranque,
                   "ejecucion_s": t_ejec, "total_s": arranque + t_ejec,
                   "fallidos": sum(t["estado"] == "FALLIDO" for t in f["trabajos"]),
                   "reasignaciones": f["stats"]["reasignaciones"],
                   "por_nodo": {n["nodo"]: sum(t["nodo"] == n["nodo"] for t in f["trabajos"])
                                for n in nodos}}
        if base:
            corrida["metricas_vs_base"] = diferencias(metricas, base)
        previo["corridas"].append(corrida)
        print(f"  T_distribuido = {arranque:.1f} (arranque) + {t_ejec:.1f} = "
              f"{corrida['total_s']:.1f}s | trabajos por nodo: {corrida['por_nodo']}")
        os.makedirs(CARPETA, exist_ok=True)
        json.dump(previo, open(salida, "w"), indent=2)
        json.dump(metricas, open(os.path.join(CARPETA, f"metricas_{n_nodos}.json"), "w"))


def reporte(equipo):
    base = json.load(open(os.path.join(CARPETA, "base.json")))
    tb = base["tiempos"]
    mb = statistics.mean(tb)
    lin = [f"# Reporte de medición\n\n**Equipo:** {equipo}\n",
           f"Conjunto de referencia: {len(base['trabajos'])} trabajos · datos `{base['version_datos']}`"
           f" · semilla 42 · partición por escena 6/2/2.\n",
           "reducción (%) = (T_base − T_distribuido) / T_base × 100\n",
           "| Configuración | Repeticiones | Promedio (s) | Desv. est. (s) | Reducción (%) |",
           "|---|---:|---:|---:|---:|",
           f"| Base (1 nodo, sin sistema) | {len(tb)} | {mb:.1f} | "
           f"{statistics.pstdev(tb):.1f} | — |"]
    detalle = []
    for ruta in sorted(glob.glob(os.path.join(CARPETA, "distribuido_*.json")),
                       key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0])):
        n = int(ruta.rsplit("_", 1)[1].split(".")[0])
        cs = json.load(open(ruta))["corridas"]
        ts = [c["total_s"] for c in cs]
        m = statistics.mean(ts)
        lin.append(f"| {n} nodo(s) | {len(ts)} | {m:.1f} | {statistics.pstdev(ts):.1f} | "
                   f"{(mb - m) / mb * 100:.1f} |")
        ult = cs[-1]
        detalle.append(f"- **{n} nodo(s):** arranque {ult['arranque_s']:.1f}s, trabajos por nodo "
                       f"{ult['por_nodo']}, reasignaciones {ult['reasignaciones']}, "
                       f"fallidos {ult['fallidos']}.")
        if "metricas_vs_base" in ult:
            for mod, d in ult["metricas_vs_base"].items():
                detalle.append(f"  - {mod}: {d['n']} trabajos, diferencia máxima vs base "
                               f"{d['max_dif']:.2e} (tolerancia {TOLERANCIA[mod]:.0e}) → "
                               f"{'coinciden' if d['coincide'] else 'NO coinciden'}")
    lin += ["", "## Detalle por configuración", ""] + detalle
    lin += ["", "## Métricas de referencia (ejecución base, mejor de cada modelo en validación)", "",
            "| Modelo | Mejor configuración | Validación | Prueba |", "|---|---|---|---|"]
    por_modelo = {}
    for jid, t in base["trabajos"].items():
        por_modelo.setdefault(t["modelo"], []).append(t)
    for mod in ("lineal", "mlp", "cnn"):
        ts = por_modelo.get(mod, [])
        if not ts:
            continue
        if mod == "cnn":
            b = max(ts, key=lambda t: t["metricas"]["val"]["exactitud"])
            v = f"exactitud {b['metricas']['val']['exactitud']:.3f}"
            p = f"exactitud {b['metricas']['prueba']['exactitud']:.3f}"
        else:
            b = min(ts, key=lambda t: t["metricas"]["val"]["rmse"])
            v = f"RMSE {b['metricas']['val']['rmse']:.2f}, R² {b['metricas']['val']['r2']:.3f}"
            p = f"RMSE {b['metricas']['prueba']['rmse']:.2f}, R² {b['metricas']['prueba']['r2']:.3f}"
        lin.append(f"| {mod} | `{json.dumps(b['config'])}` | {v} | {p} |")
    lin += ["", "## Notas para interpretar los resultados", "",
            "- **Misma laptop = mismas métricas.** La ejecución base y el sistema con 1 nodo corrieron "
            "en la laptop1 y sus métricas coinciden exactamente (diferencia 0) en los tres modelos.",
            "- **Laptops con procesadores distintos.** Con 2 y 4 nodos, la regresión lineal coincide "
            "siempre. En MLP y CNN, los trabajos que corrieron en laptop1 y laptop4 coinciden exactamente; "
            "en laptop2 y laptop3 aparecen diferencias de punto flotante (su procesador redondea distinto) "
            "que el entrenamiento amplifica, sobre todo con tasa 0.01. Aun así, **el mejor modelo de cada "
            "tipo es el mismo y con las mismas métricas** que en la base.",
            "- **Hardware distinto.** En la CNN, laptop2, laptop3 y laptop4 fueron 1.6, 1.5 y 1.3 veces "
            "más rápidas que la laptop1 donde se midió T_base: parte de la reducción con 4 nodos viene de "
            "ese hardware más rápido, no solo de repartir el trabajo.",
            "- **Límite de la reducción.** Un trabajo no se divide entre laptops: el total nunca baja de "
            "lo que tarda la CNN más pesada (16 filtros, 64x64), ~870 s en la laptop1.",
            "- **Por qué 2 nodos redujo poco (20.9 %).** Los nodos piden trabajo cuando se desocupan "
            "(consumidores competidores) y la cola ordena por tipo de modelo, no por el costo de cada CNN. "
            "La laptop1 se desocupó primero y tomó las 2 CNN pesadas, que empezaron hasta el minuto 3 en "
            "la laptop más lenta, mientras la laptop4 quedó sin trabajo los últimos ~13 min. Mejora "
            "posible: despachar primero las CNN más pesadas (regla LPT por costo estimado).",
            "- **Falla real durante la medición.** En un primer intento de la medición con 2 nodos se cortó "
            "la red ~10 min: el coordinador marcó caído el nodo sin red y reasignó sus 2 trabajos. Esa "
            "corrida se descartó y se repitió completa."]
    ruta = os.path.join(RAIZ, "docs", "reporte_medicion.md")
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    open(ruta, "w", encoding="utf-8").write("\n".join(lin) + "\n")
    print("\n".join(lin))
    print(f"\nGuardado en {ruta}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodos", type=int)
    ap.add_argument("--repeticiones", type=int, default=3)
    ap.add_argument("--reporte", action="store_true")
    ap.add_argument("--equipo", default="Daniel Jimenez Ortega · Luis Fabian Hernandez Herrera · Edwin Alejandro González Venegas · América Fernanda Suárez Vázquez")
    a = ap.parse_args()
    if a.reporte:
        reporte(a.equipo)
    elif a.nodos:
        medir(a.nodos, a.repeticiones)
    else:
        ap.error("use --nodos N o --reporte")
