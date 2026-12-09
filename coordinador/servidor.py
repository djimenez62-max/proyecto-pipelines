"""Coordinador: servidor gRPC + hilo de vigilancia.   python -m coordinador.servidor

Traduce cada llamada gRPC a la cola (cola.py) y cada segundo revisa latidos y plazos.
"""
import json
import logging
import os
import queue
import signal
import threading
from concurrent import futures

import grpc

from common.trabajos import leer_version
from common.utilidades import OPCIONES_GRPC, pb, pb_grpc
from coordinador.cola import Almacen, Cola, TERMINADO
from coordinador.eventos import BusEventos

logging.basicConfig(level=logging.INFO, format="%(asctime)s [coordinador] %(message)s")
log = logging.getLogger("coordinador")


def info(t) -> "pb.InfoTrabajo":
    return pb.InfoTrabajo(
        job_id=t.job_id, modelo=t.modelo, config_json=json.dumps(t.config), semilla=t.semilla,
        version_datos=t.version_datos, estado=t.estado, nodo=t.nodo, intento=t.intento,
        reasignaciones=t.reasignaciones, progreso_json=json.dumps(t.progreso),
        metricas_json=json.dumps(t.metricas), error=t.error, creado=t.creado,
        inicio=t.inicio, fin=t.fin, segundos_entrenamiento=t.segundos)


class Servicio(pb_grpc.CoordinadorServicer):
    def __init__(self, cola: Cola, bus: BusEventos, permitir_reinicio=False):
        self.cola, self.bus, self.permitir_reinicio = cola, bus, permitir_reinicio

    # ---------------------------------------------------------------- usuario
    def Enviar(self, req, ctx):
        try:
            cfg = json.loads(req.config_json or "{}")
            grid = json.loads(req.grid_json or "{}")
            pid, ts, nuevos, existian = self.cola.enviar(req.modelo, cfg, grid, req.semilla,
                                                         req.etiqueta)
        except (ValueError, json.JSONDecodeError) as e:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        except RuntimeError as e:
            ctx.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))
        with self.cola.lock:
            infos = [info(t) for t in ts]
        return pb.RespuestaEnvio(peticion_id=pid, trabajos=infos, nuevos=nuevos,
                                 ya_existian=existian)

    def ConsultarTrabajo(self, req, ctx):
        with self.cola.lock:
            t = self.cola.trabajos.get(req.job_id)
            if t is None:
                ctx.abort(grpc.StatusCode.NOT_FOUND, "job_id desconocido")
            return info(t)

    def ListarTrabajos(self, req, ctx):
        with self.cola.lock:
            if req.peticion_id:
                p = self.cola.peticiones.get(req.peticion_id)
                if p is None:
                    ctx.abort(grpc.StatusCode.NOT_FOUND, "peticion_id desconocido")
                ts = [self.cola.trabajos[j] for j in p["job_ids"] if j in self.cola.trabajos]
            else:
                ts = sorted(self.cola.trabajos.values(), key=lambda t: t.orden)
            if req.estado:
                ts = [t for t in ts if t.estado == req.estado]
            return pb.ListaTrabajos(trabajos=[info(t) for t in ts])

    def ObtenerResultado(self, req, ctx):
        with self.cola.lock:
            t = self.cola.trabajos.get(req.job_id)
            if t is None:
                ctx.abort(grpc.StatusCode.NOT_FOUND, "job_id desconocido")
            r = pb.Resultado(trabajo=info(t))
            terminado = t.estado == TERMINADO
        if terminado and req.incluir_modelo:
            alm = self.cola.almacen
            r.modelo = open(alm.ruta_resultado(req.job_id, "modelo.bin"), "rb").read()
            r.formato_modelo = open(alm.ruta_resultado(req.job_id, "formato.txt")).read()
        return r

    def ResumenPeticion(self, req, ctx):
        r = self.cola.resumen(req.peticion_id)
        if r is None:
            ctx.abort(grpc.StatusCode.NOT_FOUND, "peticion_id desconocido")
        res = pb.Resumen(peticion_id=r["peticion_id"], etiqueta=r["etiqueta"], total=r["total"],
                         por_estado=r["por_estado"], completa=r["completa"],
                         criterio=r.get("criterio", ""))
        if "mejor" in r:
            m = r["mejor"]
            res.mejor_job_id = m.job_id
            res.mejor_config_json = json.dumps(m.config)
            res.mejor_metricas_json = json.dumps(m.metricas)
        return res

    def Estado(self, req, ctx):
        return pb.FotoEstado(json=json.dumps(self.cola.foto()))

    def ObservarEventos(self, req, ctx):
        q = self.bus.suscribir()
        if q is None:
            ctx.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "demasiados observadores")
        try:
            while ctx.is_active():
                try:
                    tipo, ts, datos = q.get(timeout=1.0)
                except queue.Empty:
                    continue
                yield pb.Evento(tipo=tipo, ts=ts, datos_json=datos)
        finally:
            self.bus.desuscribir(q)

    def Reiniciar(self, req, ctx):
        if not self.permitir_reinicio:
            ctx.abort(grpc.StatusCode.PERMISSION_DENIED, "reinicio deshabilitado")
        self.cola.reiniciar()
        log.warning("Cola reiniciada (medición)")
        return pb.Ack(aceptado=True)

    # ---------------------------------------------------------------- nodos
    def Latido(self, req, ctx):
        cancelar = self.cola.latido(req.nodo, req.listo, list(req.corriendo), dict(req.cupos),
                                    req.max_simultaneos, req.version_datos,
                                    req.segundos_arranque, req.motivo_no_listo)
        return pb.RespuestaLatido(cancelar=cancelar,
                                  version_datos_esperada=self.cola.version_datos)

    def PedirTrabajo(self, req, ctx):
        t = self.cola.pedir(req.nodo, dict(req.cupos_libres))
        if t is None:
            return pb.Asignacion(hay_trabajo=False)
        return pb.Asignacion(hay_trabajo=True, job_id=t.job_id, modelo=t.modelo,
                             config_json=json.dumps(t.config), semilla=t.semilla,
                             version_datos=t.version_datos,
                             plazo_s=self.cola.plazos[t.modelo], intento=t.intento)

    def ReportarProgreso(self, req, ctx):
        datos = {"epoca": req.epoca, "total_epocas": req.total_epocas, "perdida": req.perdida,
                 **json.loads(req.extra_json or "{}")}
        ok = self.cola.progreso(req.job_id, req.nodo, req.intento, datos)
        return pb.Ack(aceptado=ok, motivo="" if ok else "asignación no vigente")

    def GuardarCheckpoint(self, req, ctx):
        ok = self.cola.guardar_checkpoint(req.job_id, req.nodo, req.intento, req.datos)
        return pb.Ack(aceptado=ok, motivo="" if ok else "asignación no vigente")

    def ObtenerCheckpoint(self, req, ctx):
        return pb.Checkpoint(job_id=req.job_id, datos=self.cola.obtener_checkpoint(req.job_id))

    def ReportarResultado(self, req, ctx):
        ok, motivo = self.cola.resultado(req.job_id, req.nodo, req.intento,
                                         json.loads(req.metricas_json), req.modelo,
                                         req.formato_modelo, req.segundos_entrenamiento)
        return pb.Ack(aceptado=ok, motivo=motivo)

    def ReportarFallo(self, req, ctx):
        ok = self.cola.fallo(req.job_id, req.nodo, req.intento, req.error)
        return pb.Ack(aceptado=ok)


def main():
    e = os.environ.get
    carpeta = e("CARPETA_ESTADO", "./estado")
    version = e("VERSION_DATOS") or leer_version(e("CARPETA_DATOS", "./datos_preparados")) or ""
    bus = BusEventos()
    cola = Cola(Almacen(carpeta), publicar=bus.publicar, version_datos=version)
    servicio = Servicio(cola, bus, permitir_reinicio=e("PERMITIR_REINICIO") == "1")

    servidor = grpc.server(futures.ThreadPoolExecutor(max_workers=32), options=OPCIONES_GRPC)
    pb_grpc.add_CoordinadorServicer_to_server(servicio, servidor)
    puerto = int(e("PUERTO", 50051))
    servidor.add_insecure_port(f"[::]:{puerto}")
    servidor.start()
    log.info("Escuchando en :%d | estado en %s | versión de datos: %s", puerto, carpeta,
             version or "(se aprende del primer nodo)")

    alto = threading.Event()

    def vigilancia():
        while not alto.is_set():
            try:
                cola.vigilar()
            except Exception:
                log.exception("error en la vigilancia")
            alto.wait(1.0)

    threading.Thread(target=vigilancia, daemon=True).start()
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: alto.set())
    alto.wait()
    servidor.stop(2)


if __name__ == "__main__":
    main()
