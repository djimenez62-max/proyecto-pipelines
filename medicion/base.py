"""T_base: el conjunto de referencia SIN el sistema distribuido (un solo nodo, sin coordinador
ni gRPC). Usa los mismos pipelines, datos, semillas y job_id que el sistema, y la misma forma
de correr de un nodo (un proceso por trabajo, mismos cupos). Sus métricas son la REFERENCIA
contra la que se comparan las del sistema distribuido.

    python medicion/base.py --repeticiones 3
    python medicion/base.py --solo cnn --limite 1        # ¿cuánto dura UNA CNN? (calibrar)

Para que sea justo se corre con los MISMOS límites de CPU y memoria que un nodo:
    docker compose -f compose.nodo.yml run --rm base
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

from common.config import PRIORIDAD  # noqa: E402
from common.trabajos import expandir, leer_version  # noqa: E402


def un_trabajo(jid, modelo, cfg, semilla, carpeta, cola):
    from nodo.nodo import Contexto, correr_pipeline
    t = time.time()
    metricas, _, _ = correr_pipeline(modelo, cfg, semilla, carpeta, Contexto(jid))
    cola.put((jid, modelo, cfg, metricas, time.time() - t))


def correr(trabajos, semilla, carpeta, cupos, max_simultaneos):
    """Mismo reparto que un nodo: un proceso por trabajo, respetando cupos por modelo."""
    ctx = mp.get_context("spawn")
    cola = ctx.Queue()
    pendientes, activos, resultados = list(trabajos), {}, {}
    t0 = time.time()
    while pendientes or activos:
        for jid, (p, modelo) in list(activos.items()):
            if not p.is_alive():
                p.join()
                del activos[jid]
        usados = {}
        for _, m in activos.values():
            usados[m] = usados.get(m, 0) + 1
        for tr in list(pendientes):
            if len(activos) >= max_simultaneos:
                break
            jid, modelo, cfg = tr
            if usados.get(modelo, 0) < cupos.get(modelo, 1):
                p = ctx.Process(target=un_trabajo, args=(jid, modelo, cfg, semilla, carpeta, cola))
                p.start()
                activos[jid] = (p, modelo)
                usados[modelo] = usados.get(modelo, 0) + 1
                pendientes.remove(tr)
        while not cola.empty():
            jid, modelo, cfg, metricas, seg = cola.get()
            resultados[jid] = {"modelo": modelo, "config": cfg, "metricas": metricas,
                               "segundos": seg}
            print(f"  {modelo:6s} {jid} {seg:7.1f}s")
        time.sleep(0.2)
    while not cola.empty():
        jid, modelo, cfg, metricas, seg = cola.get()
        resultados[jid] = {"modelo": modelo, "config": cfg, "metricas": metricas, "segundos": seg}
    return time.time() - t0, resultados


def calibrar(a):
    """Mide la CNN MÁS LIGERA del conjunto de referencia y ajusta las épocas de todas las CNN
    para que esa dure al menos a.calibrar segundos (el PDF pide >= 1 minuto)."""
    import math
    from nodo.nodo import Contexto, correr_pipeline
    ref = json.load(open(a.referencia))
    p = next(x for x in ref["peticiones"] if x["modelo"] == "cnn")
    cfg = dict(p["config"])
    for k, vals in p.get("grid", {}).items():
        cfg[k] = min(vals) if k in ("filtros", "tam_imagen", "capas_conv") else vals[0]
    epocas = cfg.get("epocas", 8)
    t = time.time()
    correr_pipeline("cnn", __import__("common.trabajos", fromlist=["x"]).completar_config("cnn", cfg),
                    ref["semilla"], a.datos, Contexto("calibracion"))
    t = time.time() - t
    nuevas = max(epocas, math.ceil(epocas * a.calibrar / t))
    print(f"CNN más ligera {cfg}: {t:.1f}s con {epocas} épocas -> {nuevas} épocas "
          f"(~{t * nuevas / epocas:.0f}s)")
    p["config"]["epocas"] = nuevas
    with open(a.referencia, "w") as f:
        json.dump(ref, f, indent=2, ensure_ascii=False)
    print(f"Actualizado {a.referencia}")


def main():
    from nodo.nodo import leer_cupos
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default=os.environ.get("CARPETA_DATOS", "datos_preparados"))
    ap.add_argument("--referencia", default=os.environ.get("REFERENCIA", os.path.join(RAIZ, "medicion", "referencia.json")))
    ap.add_argument("--salida", default=os.path.join(RAIZ, "medicion", "resultados", "base.json"))
    ap.add_argument("--repeticiones", type=int, default=1)
    ap.add_argument("--solo", choices=["lineal", "mlp", "cnn"])
    ap.add_argument("--limite", type=int, default=0)
    ap.add_argument("--calibrar", type=float, default=0, metavar="SEG",
                    help="ajusta las épocas de la CNN para que la más ligera dure al menos SEG")
    a = ap.parse_args()
    if a.calibrar:
        return calibrar(a)

    ref = json.load(open(a.referencia))
    version = leer_version(a.datos)
    trabajos = [(jid, p["modelo"], cfg)
                for p in ref["peticiones"] if not a.solo or p["modelo"] == a.solo
                for jid, cfg in expandir(p["modelo"], p.get("config"), p.get("grid"),
                                         ref["semilla"], version)]
    trabajos.sort(key=lambda t: -PRIORIDAD[t[1]])       # mismo orden que el coordinador
    if a.limite:
        trabajos = trabajos[:a.limite]
    cupos = leer_cupos(os.environ.get("CUPOS"))
    maxs = int(os.environ.get("MAX_SIMULTANEOS", 3))
    print(f"Base: {len(trabajos)} trabajos | cupos={cupos} max_simultaneos={maxs} | datos={version}")

    corridas = []
    for r in range(a.repeticiones):
        total, resultados = correr(trabajos, ref["semilla"], a.datos, cupos, maxs)
        print(f"Repetición {r + 1}: T_base = {total:.1f}s")
        corridas.append(total)
    if not a.solo and not a.limite:
        os.makedirs(os.path.dirname(a.salida), exist_ok=True)
        json.dump({"tiempos": corridas, "version_datos": version, "cupos": cupos,
                   "max_simultaneos": maxs, "cpus": os.cpu_count(), "trabajos": resultados},
                  open(a.salida, "w"), indent=2)
        print(f"Guardado en {a.salida}")


if __name__ == "__main__":
    main()
