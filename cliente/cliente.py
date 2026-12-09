"""Cliente del sistema (línea de comandos y funciones que usan medicion/ y experimentos/).

    python -m cliente.cliente enviar --modelo mlp --config '{"epocas": 20}' \
                                     --grid '{"tasa": [0.001, 0.01]}' --semilla 42
    python -m cliente.cliente referencia            # los 34 trabajos de referencia
    python -m cliente.cliente estado                # conteo de trabajos y nodos
    python -m cliente.cliente trabajos [--peticion ID] [--estado TERMINADO]
    python -m cliente.cliente resumen --peticion ID # mejor configuración del grid
    python -m cliente.cliente resultado --job ID [--guardar modelo.bin]

Dirección del coordinador: variable DIRECCION_COORDINADOR (por defecto localhost:50051).
"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import grpc  # noqa: E402

from common.utilidades import con_reintento, crear_canal, pb, pb_grpc  # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCIA = os.environ.get("REFERENCIA", os.path.join(RAIZ, "medicion", "referencia.json"))


def leer_json(texto):
    """Lee JSON aunque PowerShell le haya quitado las comillas: {epocas: 20, tipo: lasso}."""
    for t in (texto, texto.replace('\\"', '"')):
        try:
            return json.loads(t)
        except json.JSONDecodeError:
            pass
    t = re.sub(r'([{,\[]\s*)([A-Za-z_]\w*)\s*:', r'\1"\2":', texto)          # llaves
    t = re.sub(r'(:\s*|[\[,]\s*)(?!true|false|null)([A-Za-z_]\w*)(?=\s*[,}\]])',
               r'\1"\2"', t)                                                     # textos
    return json.loads(t)


def conectar(direccion=None):
    direccion = direccion or os.environ.get("DIRECCION_COORDINADOR", "localhost:50051")
    return pb_grpc.CoordinadorStub(crear_canal(direccion))


def enviar(stub, modelo, config=None, grid=None, semilla=42, etiqueta=""):
    return con_reintento(lambda: stub.Enviar(pb.Peticion(
        modelo=modelo, config_json=json.dumps(config or {}), grid_json=json.dumps(grid or {}),
        semilla=semilla, etiqueta=etiqueta), timeout=30), que="Enviar")


def enviar_referencia(stub, ruta=REFERENCIA, etiqueta="referencia"):
    ref = json.load(open(ruta))
    return [enviar(stub, p["modelo"], p.get("config"), p.get("grid"), ref["semilla"],
                   f"{etiqueta}:{p['modelo']}") for p in ref["peticiones"]]


def foto(stub):
    return json.loads(con_reintento(lambda: stub.Estado(pb.Vacio(), timeout=10)).json)


def esperar(stub, job_ids, cada=2.0, mostrar=True):
    """Espera a que todos los trabajos terminen (o fallen). Devuelve la última foto."""
    pendientes = set(job_ids)
    while True:
        f = foto(stub)
        estados = {t["job_id"]: t["estado"] for t in f["trabajos"]}
        listos = [j for j in pendientes if estados.get(j) in ("TERMINADO", "FALLIDO")]
        if mostrar:
            print(f"\r  {len(listos)}/{len(pendientes)} terminados | {f['conteo']}   ",
                  end="", flush=True)
        if len(listos) == len(pendientes):
            if mostrar:
                print()
            return f
        time.sleep(cada)


def main():
    ap = argparse.ArgumentParser(description="Cliente del servidor distribuido de pipelines")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("enviar")
    e.add_argument("--modelo", required=True)
    e.add_argument("--config", default="{}")
    e.add_argument("--grid", default="{}")
    e.add_argument("--semilla", type=int, default=42)
    e.add_argument("--etiqueta", default="")
    e.add_argument("--esperar", action="store_true")
    r = sub.add_parser("referencia")
    r.add_argument("--esperar", action="store_true")
    sub.add_parser("estado")
    t = sub.add_parser("trabajos")
    t.add_argument("--peticion", default="")
    t.add_argument("--estado", default="")
    s = sub.add_parser("resumen")
    s.add_argument("--peticion", required=True)
    g = sub.add_parser("resultado")
    g.add_argument("--job", required=True)
    g.add_argument("--guardar", default="")
    a = ap.parse_args()
    stub = conectar()

    try:
        if a.cmd == "enviar":
            res = enviar(stub, a.modelo, leer_json(a.config), leer_json(a.grid), a.semilla,
                         a.etiqueta)
            print(f"peticion_id={res.peticion_id}  nuevos={res.nuevos}  "
                  f"ya_existian={res.ya_existian}")
            for ti in res.trabajos:
                print(f"  {ti.job_id}  {ti.estado:10s} {ti.config_json}")
            if a.esperar:
                esperar(stub, [ti.job_id for ti in res.trabajos])
        elif a.cmd == "referencia":
            resps = enviar_referencia(stub)
            for res in resps:
                print(f"peticion_id={res.peticion_id}  {len(res.trabajos)} trabajos  "
                      f"nuevos={res.nuevos} ya_existian={res.ya_existian}")
            if a.esperar:
                esperar(stub, [ti.job_id for res in resps for ti in res.trabajos])
        elif a.cmd == "estado":
            f = foto(stub)
            print("Trabajos:", f["conteo"], "| stats:", f["stats"])
            print("Versión de datos:", f["version_datos"])
            for n in f["nodos"]:
                print(f"  {n['nodo']:18s} {'VIVO ' if n['vivo'] else 'CAÍDO'} "
                      f"listo={n['listo']} corre={len(n['corriendo'])} "
                      f"terminados={n['terminados']} breaker={n['breaker']} {n['motivo_no_listo']}")
        elif a.cmd == "trabajos":
            for ti in stub.ListarTrabajos(pb.FiltroTrabajos(peticion_id=a.peticion,
                                                            estado=a.estado)).trabajos:
                print(f"{ti.job_id} {ti.modelo:6s} {ti.estado:10s} intento={ti.intento} "
                      f"nodo={ti.nodo:16s} {ti.config_json}")
        elif a.cmd == "resumen":
            r = stub.ResumenPeticion(pb.RefPeticion(peticion_id=a.peticion))
            print(f"{r.etiqueta}: {r.total} trabajos {dict(r.por_estado)} completa={r.completa}")
            if r.mejor_job_id:
                print(f"Mejor ({r.criterio}): {r.mejor_job_id}\n  config: {r.mejor_config_json}")
                m = json.loads(r.mejor_metricas_json)
                print("  val:", m["val"], "\n  prueba:", m["prueba"])
        elif a.cmd == "resultado":
            r = stub.ObtenerResultado(pb.PideResultado(job_id=a.job,
                                                       incluir_modelo=bool(a.guardar)))
            print(f"{r.trabajo.job_id} {r.trabajo.estado} nodo={r.trabajo.nodo}")
            print(json.dumps(json.loads(r.trabajo.metricas_json or "{}"), indent=2))
            if a.guardar and r.modelo:
                open(a.guardar, "wb").write(r.modelo)
                print(f"Modelo ({r.formato_modelo}) guardado en {a.guardar}")
    except grpc.RpcError as ex:
        sys.exit(f"Error {ex.code().name}: {ex.details()}")


if __name__ == "__main__":
    main()
