"""Prueba automática de punta a punta, SIN Docker, con datos sintéticos (unos 2 minutos).

    python preparacion/preparar_datos.py --sinteticos --salida datos_prueba
    python pruebas/prueba_rapida.py

Levanta un coordinador y 2 nodos como procesos y comprueba:
  1. modelo inválido -> INVALID_ARGUMENT
  2. envío repetido -> no duplica
  3. matar un nodo a media CNN -> se reasigna y se retoma desde el checkpoint
  4. el trabajo retomado da las MISMAS métricas que uno sin interrumpir
  5. un resultado de un intento viejo se descarta (resultado único)
  6. reiniciar el coordinador a media ejecución -> la cola se recupera de disco
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
import grpc  # noqa: E402

from cliente.cliente import conectar, enviar, esperar, foto  # noqa: E402
from common.utilidades import pb  # noqa: E402

DATOS = os.path.join(RAIZ, "datos_prueba")
PUERTO = "50077"
procesos = {}


def lanzar(nombre, modulo, **env):
    e = dict(os.environ, CARPETA_DATOS=DATOS, NODO_CAIDO_S="5", LATIDO_S="1",
             DIRECCION_COORDINADOR=f"localhost:{PUERTO}", PUERTO=PUERTO, **env)
    log = open(os.path.join(TMP, f"{nombre}.log"), "a")
    procesos[nombre] = subprocess.Popen([sys.executable, "-m", modulo], cwd=RAIZ, env=e,
                                        stdout=log, stderr=log, start_new_session=True)


def matar(nombre):
    os.killpg(procesos.pop(nombre).pid, signal.SIGKILL)   # nodo y sus procesos hijos


def ok(cond, texto):
    print(("  OK   " if cond else "  FALLA ") + texto)
    if not cond:
        raise SystemExit(1)


def esperar_nodos(stub, n):
    while len([x for x in foto(stub)["nodos"] if x["vivo"] and x["listo"]]) < n:
        time.sleep(0.5)


if __name__ == "__main__":
    TMP = tempfile.mkdtemp()
    estado = os.path.join(TMP, "estado")
    try:
        lanzar("coord", "coordinador.servidor", CARPETA_ESTADO=estado)
        for i in (1, 2):
            lanzar(f"n{i}", "nodo.nodo", NODO_ID=f"n{i}", MAX_SIMULTANEOS="1")
        time.sleep(2)
        s = conectar(f"localhost:{PUERTO}")
        esperar_nodos(s, 2)

        print("1. Modelo inválido")
        try:
            enviar(s, "xgboost")
            ok(False, "debió rechazarse")
        except grpc.RpcError as e:
            ok(e.code() == grpc.StatusCode.INVALID_ARGUMENT, "rechazado con INVALID_ARGUMENT")

        print("2. Envío repetido")
        a, b = enviar(s, "lineal", {"alpha": 0.3}), enviar(s, "lineal", {"alpha": 0.3})
        ok(a.nuevos == 1 and b.nuevos == 0 and a.trabajos[0].job_id == b.trabajos[0].job_id,
           "mismo job_id y no se duplicó")

        print("3. Matar un nodo a media CNN")
        cfg = {"filtros": 8, "epocas": 8, "tam_imagen": 64}
        r = enviar(s, "cnn", cfg, {"tasa": [0.001, 0.003]})
        ids = [t.job_id for t in r.trabajos]
        while True:
            corr = [t for t in foto(s)["trabajos"] if t["job_id"] in ids
                    and t["estado"] == "CORRIENDO" and t["progreso"].get("epoca", 0) >= 3]
            if corr:
                break
            time.sleep(0.3)
        v = corr[0]
        matar(v["nodo"].split("-")[0])
        print(f"     se mató {v['nodo']} en la época {v['progreso']['epoca']}")
        f = esperar(s, ids, mostrar=False)
        t = next(x for x in f["trabajos"] if x["job_id"] == v["job_id"])
        ok(t["estado"] == "TERMINADO" and t["intento"] == 2, "reasignado y terminado (intento 2)")
        ok(t["metricas"]["retomado_desde_epoca"] >= 3,
           f"retomado desde la época {t['metricas']['retomado_desde_epoca']} (checkpoint)")
        ok([h["tipo"] for h in t["historial"]] == ["nodo_caido", "terminado"],
           "el historial registra la caída y la reasignación")

        print("4. Mismas métricas que sin interrumpir")
        from nodo.nodo import Contexto, correr_pipeline
        m, _, _ = correr_pipeline("cnn", t["config"], t["semilla"], DATOS, Contexto("x"))
        ok(abs(m["perdida_final"] - t["metricas"]["perdida_final"]) < 1e-6 and
           m["val"]["exactitud"] == t["metricas"]["val"]["exactitud"],
           f"pérdida final {m['perdida_final']:.6f} = {t['metricas']['perdida_final']:.6f}")

        print("5. Resultado de un intento viejo")
        ack = s.ReportarResultado(pb.ResultadoNodo(job_id=t["job_id"], nodo=v["nodo"], intento=1,
                                                   metricas_json="{}"))
        ok(not ack.aceptado, f"descartado: {ack.motivo}")

        print("6. Reiniciar el coordinador a media ejecución")
        lanzar("n1", "nodo.nodo", NODO_ID="n1", MAX_SIMULTANEOS="1")
        r = enviar(s, "mlp", {"epocas": 40}, {"tasa": [0.001, 0.003, 0.01]})
        ids = [x.job_id for x in r.trabajos]
        time.sleep(4)
        matar("coord")
        time.sleep(2)
        lanzar("coord", "coordinador.servidor", CARPETA_ESTADO=estado)
        f = esperar(s, ids, mostrar=False)
        ok(all(x["estado"] == "TERMINADO" for x in f["trabajos"] if x["job_id"] in ids),
           "los trabajos terminaron después del reinicio")
        ok(len([x for x in f["trabajos"] if x["job_id"] in ids]) == 3, "sin duplicados")
        print("\nTODAS LAS PRUEBAS PASARON")
    finally:
        for n in list(procesos):
            matar(n)
        shutil.rmtree(TMP, ignore_errors=True)
