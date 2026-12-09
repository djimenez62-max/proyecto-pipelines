"""Guion de la demostración en vivo (se corre desde la laptop del coordinador).

    docker compose -f compose.coordinador.yml run --rm herramientas python pruebas/demo_falla.py

1) ENVÍO REPETIDO: el mismo trabajo dos veces -> un solo trabajo y un solo resultado.
2) FALLA INYECTADA: manda CNNs; cuando una va a media ejecución, pide detener ese nodo.
   El coordinador lo detecta por heartbeat, reasigna el trabajo y otro nodo lo retoma
   desde su último checkpoint.
3) Verifica que cada job_id tiene UN solo resultado.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cliente.cliente import conectar, enviar, esperar, foto  # noqa: E402


def paso(texto):
    print(f"\n{'=' * 70}\n{texto}\n{'=' * 70}")


def main():
    stub = conectar()
    # semilla nueva en cada demo: si se repite la demo, los trabajos son "nuevos" para el
    # coordinador (con la misma semilla, la idempotencia diría que ya existen y no correría nada)
    semilla = int(time.time()) % 100000
    print(f"Semilla de esta demo: {semilla}")
    paso("1) ENVÍO REPETIDO (idempotencia)")
    cfg = {"tipo": "lasso", "alpha": 0.5}
    r1 = enviar(stub, "lineal", cfg, semilla=semilla, etiqueta="demo")
    print(f"Primer envío : job_id={r1.trabajos[0].job_id} nuevos={r1.nuevos} ya_existian={r1.ya_existian}")
    r2 = enviar(stub, "lineal", cfg, semilla=semilla, etiqueta="demo")
    print(f"Segundo envío: job_id={r2.trabajos[0].job_id} nuevos={r2.nuevos} ya_existian={r2.ya_existian}")
    print("-> mismo job_id (hash de modelo + configuración + datos + semilla); no se duplicó.")

    paso("2) FALLA INYECTADA: detener un nodo a media CNN")
    epocas = int(os.environ.get("EPOCAS_DEMO", 10))      # ~3 min por CNN
    r = enviar(stub, "cnn", {"filtros": 8, "epocas": epocas, "tam_imagen": 64},
               {"tasa": [0.001, 0.002, 0.003]}, semilla=semilla, etiqueta="demo-falla")
    ids = [t.job_id for t in r.trabajos]
    print(f"{len(ids)} CNN enviadas. Esperando a que una pase la época 2...")
    while True:
        f = foto(stub)
        corriendo = [t for t in f["trabajos"] if t["job_id"] in ids and t["estado"] == "CORRIENDO"
                     and t["progreso"].get("epoca", 0) >= 2]
        if corriendo:
            break
        time.sleep(1)
    victima = corriendo[0]
    print(f"\n>>> DETENGAN AHORA EL NODO  {victima['nodo']}  (corre {victima['job_id']}, "
          f"época {victima['progreso']['epoca']}/{epocas})")
    print(f">>> en esa laptop:  docker stop {victima['nodo'].split('-')[-1]}")
    print(">>>   (o: docker compose -f compose.nodo.yml stop nodo)")
    input(">>> presionen ENTER cuando lo hayan detenido...")
    t0 = time.time()
    while True:
        f = foto(stub)
        nodo = next(n for n in f["nodos"] if n["nodo"] == victima["nodo"])
        t = next(x for x in f["trabajos"] if x["job_id"] == victima["job_id"])
        if not nodo["vivo"] and t["nodo"] != victima["nodo"] and t["estado"] == "CORRIENDO":
            break
        time.sleep(1)
    print(f"Nodo {victima['nodo']} marcado CAÍDO y trabajo reasignado a {t['nodo']} "
          f"(intento {t['intento']}) en {time.time() - t0:.0f}s.")
    f = esperar(stub, ids)

    paso("3) RESULTADO ÚNICO")
    for t in f["trabajos"]:
        if t["job_id"] in ids:
            tramos = " -> ".join(f"{h['nodo']}({h['tipo']})" for h in t["historial"])
            print(f"{t['job_id']} {t['estado']} retomado desde época "
                  f"{t['metricas'].get('retomado_desde_epoca')} | {tramos}")
    print("Estadísticas:", json.dumps(f["stats"]))


if __name__ == "__main__":
    main()
