"""Nodo (worker).   python -m nodo.nodo

- HEARTBEAT cada LATIDO_S segundos: dice si está listo, qué corre y su versión de datos.
- HEALTH CHECK: solo está "listo" si sus datos existen y su hash coincide con el esperado.
- CONSUMIDOR COMPETIDOR: pide trabajo cuando tiene cupo libre.
- BULKHEAD: cupos por modelo (p. ej. 4 lineales, 2 MLP, 1 CNN) y un tope total.
- TIMEOUT + RETRY con backoff en todas las llamadas.
- CHECKPOINTS en el coordinador, para que otra laptop pueda retomar el trabajo.
"""
import io
import json
import logging
import multiprocessing as mp
import os
import signal
import socket
import threading
import time
import traceback

INICIO_PROCESO = time.time()

import grpc  # noqa: E402

from common import config  # noqa: E402
from common.trabajos import hash_datos, leer_version  # noqa: E402
from common.utilidades import con_reintento, crear_canal, pb, pb_grpc  # noqa: E402
from nodo.datos import Cancelado  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [nodo] %(message)s")
log = logging.getLogger("nodo")


def correr_pipeline(modelo, cfg, semilla, carpeta, ctx):
    """Despacha al pipeline correcto. Los tres tienen la misma interfaz."""
    if modelo == "lineal":
        from nodo import lineal as p
    elif modelo == "mlp":
        from nodo import mlp as p
    elif modelo == "cnn":
        from nodo import cnn as p
    else:
        raise ValueError(f"modelo no soportado: {modelo}")
    return p.entrenar(cfg, semilla, carpeta, ctx)


class Contexto:
    """Lo que el nodo le ofrece a un pipeline: progreso, cancelación y checkpoints.
    Sin `stub` (ejecución base, sin sistema) todo eso no hace nada."""

    def __init__(self, job_id, stub=None, nodo="", intento=0, cancelar=None, retraso=0.0):
        self.job_id, self.stub, self.nodo, self.intento = job_id, stub, nodo, intento
        self.cancelar, self.retraso = cancelar, retraso

    def revisar_cancelacion(self):
        if self.cancelar is not None and self.cancelar.is_set():
            raise Cancelado(self.job_id)

    def progreso(self, epoca, total, perdida, **extra):
        if self.retraso:
            time.sleep(self.retraso)              # solo para la demo de "nodo lento"
        if not self.stub:
            return
        try:                                       # el progreso nunca debe tumbar el trabajo
            self.stub.ReportarProgreso(pb.Progreso(
                job_id=self.job_id, nodo=self.nodo, intento=self.intento, epoca=epoca,
                total_epocas=total, perdida=float(perdida), extra_json=json.dumps(extra)),
                timeout=config.PLAZO_RPC_S)
        except grpc.RpcError:
            pass

    def guardar_checkpoint(self, epoca, estado: dict):
        if not self.stub:
            return
        import torch
        buf = io.BytesIO()
        torch.save(estado, buf)
        try:
            con_reintento(lambda: self.stub.GuardarCheckpoint(pb.Checkpoint(
                job_id=self.job_id, nodo=self.nodo, intento=self.intento, epoca=epoca,
                datos=buf.getvalue()), timeout=config.PLAZO_RPC_GRANDE_S),
                intentos=3, que="GuardarCheckpoint")
        except grpc.RpcError as e:
            log.warning("No se guardó el checkpoint de %s: %s", self.job_id, e.code().name)

    def cargar_checkpoint(self):
        if not self.stub:
            return None
        import torch
        try:
            r = con_reintento(lambda: self.stub.ObtenerCheckpoint(
                pb.RefTrabajo(job_id=self.job_id), timeout=config.PLAZO_RPC_GRANDE_S),
                intentos=3, que="ObtenerCheckpoint")
        except grpc.RpcError:
            return None                            # sin checkpoint: se empieza de cero
        if not r.datos:
            return None
        estado = torch.load(io.BytesIO(r.datos), weights_only=True)
        log.info("Trabajo %s retoma desde la época %d (checkpoint)", self.job_id, estado["epoca"])
        return estado


def proceso_trabajo(a: dict, direccion, nodo, carpeta, retraso):
    """Corre UN trabajo en su propio proceso (así usa su propio núcleo, sin el GIL de Python,
    y cancelarlo es simplemente terminar el proceso). Entrega el resultado al coordinador."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [nodo] %(message)s")
    stub = pb_grpc.CoordinadorStub(crear_canal(direccion))
    jid, t0 = a["job_id"], time.time()
    try:
        ctx = Contexto(jid, stub, nodo, a["intento"], None, retraso)
        log.info("Inicia %s (%s, intento %d) %s", jid, a["modelo"], a["intento"], a["config_json"])
        metricas, modelo, formato = correr_pipeline(a["modelo"], json.loads(a["config_json"]),
                                                    a["semilla"], carpeta, ctx)
        segundos = time.time() - t0
        msg = pb.ResultadoNodo(job_id=jid, nodo=nodo, intento=a["intento"],
                               metricas_json=json.dumps(metricas), modelo=modelo,
                               formato_modelo=formato, segundos_entrenamiento=segundos)
        # si el coordinador no responde se reintenta con backoff; repetirlo es seguro
        # porque el coordinador guarda un solo resultado por job_id
        ack = con_reintento(lambda: stub.ReportarResultado(msg, timeout=config.PLAZO_RPC_GRANDE_S),
                            intentos=10, base=0.5, tope=15.0, que="ReportarResultado")
        if ack.aceptado:
            log.info("Terminó %s en %.1fs", jid, segundos)
        else:
            log.warning("Resultado de %s descartado por el coordinador: %s", jid, ack.motivo)
    except Exception as ex:
        log.error("Trabajo %s falló: %s\n%s", jid, ex, traceback.format_exc())
        try:
            con_reintento(lambda: stub.ReportarFallo(pb.FalloNodo(
                job_id=jid, nodo=nodo, intento=a["intento"], error=str(ex)[:500]),
                timeout=config.PLAZO_RPC_S), que="ReportarFallo")
        except grpc.RpcError:
            pass


def leer_cupos(texto):
    cupos = dict(config.CUPOS_DEFAULT)
    for parte in filter(None, (texto or "").split(",")):
        k, v = parte.split("=")
        cupos[k.strip()] = int(v)
    return cupos


class Nodo:
    def __init__(self):
        e = os.environ.get
        prefijo = e("NODO_ID", "nodo")
        self.nodo = f"{prefijo}-{socket.gethostname()[:6]}"
        self.carpeta = e("CARPETA_DATOS", "./datos_preparados")
        self.direccion = e("DIRECCION_COORDINADOR", "localhost:50051")
        self.cupos = leer_cupos(e("CUPOS"))
        self.max_simultaneos = int(e("MAX_SIMULTANEOS", 3))
        self.retraso = float(e("INYECTAR_RETRASO_S", 0))
        self.stub = pb_grpc.CoordinadorStub(crear_canal(self.direccion))
        self.alto = threading.Event()
        self.lock = threading.Lock()
        self.corriendo = {}              # job_id -> (modelo, proceso)
        self.listo, self.motivo, self.version, self.arranque = False, "", "", 0.0

    # ------------------------------------------------------------------ health check
    def revisar_datos(self):
        """Listo = existen los datos y su hash coincide con el registrado en VERSION_DATOS."""
        registrada = leer_version(self.carpeta)
        if registrada is None:
            return False, f"faltan datos en {self.carpeta}"
        try:
            self.version = hash_datos(self.carpeta)
        except OSError as ex:
            return False, f"datos incompletos: {ex}"
        if self.version != registrada:
            return False, f"datos alterados (hash {self.version} != {registrada})"
        return True, ""

    # ------------------------------------------------------------------ heartbeat
    def bucle_latido(self):
        while not self.alto.is_set():
            with self.lock:
                corriendo = list(self.corriendo)
            try:
                r = self.stub.Latido(pb.LatidoNodo(
                    nodo=self.nodo, listo=self.listo, corriendo=corriendo, cupos=self.cupos,
                    max_simultaneos=self.max_simultaneos, version_datos=self.version,
                    segundos_arranque=self.arranque, motivo_no_listo=self.motivo),
                    timeout=config.PLAZO_RPC_S)
                if r.version_datos_esperada and self.listo and \
                        r.version_datos_esperada != self.version:
                    self.listo = False
                    self.motivo = f"datos distintos a los del coordinador ({self.version})"
                    log.error("NO LISTO: %s", self.motivo)
                for jid in r.cancelar:
                    with self.lock:
                        entrada = self.corriendo.get(jid)
                    if entrada and entrada[1].is_alive():
                        log.warning("El coordinador pidió cancelar %s", jid)
                        entrada[1].terminate()
                if self.listo:
                    open("/tmp/listo", "w").write(str(time.time()))   # para el HEALTHCHECK
            except grpc.RpcError as ex:
                log.warning("Latido falló: %s", ex.code().name)
            except OSError:
                pass
            self.alto.wait(config.LATIDO_S)

    # ------------------------------------------------------------------ cupos (bulkhead)
    def cupos_libres(self):
        with self.lock:
            for jid, (_, p) in list(self.corriendo.items()):
                if not p.is_alive():
                    p.join()
                    del self.corriendo[jid]
            if len(self.corriendo) >= self.max_simultaneos:
                return {}
            usados = {}
            for modelo, _ in self.corriendo.values():
                usados[modelo] = usados.get(modelo, 0) + 1
        return {m: c - usados.get(m, 0) for m, c in self.cupos.items() if c - usados.get(m, 0) > 0}

    # ------------------------------------------------------------------ bucle principal
    def servir(self):
        # cargar las bibliotecas pesadas ANTES de declararse listo
        import sklearn.linear_model  # noqa: F401
        import torch  # noqa: F401
        from nodo import cnn, lineal, mlp  # noqa: F401
        self.listo, self.motivo = self.revisar_datos()
        self.arranque = time.time() - INICIO_PROCESO
        log.info("Nodo %s -> %s | listo=%s %s | datos=%s | arranque %.1fs | cupos=%s",
                 self.nodo, self.direccion, self.listo, self.motivo, self.version,
                 self.arranque, self.cupos)
        threading.Thread(target=self.bucle_latido, daemon=True).start()
        ctx_mp = mp.get_context("spawn")
        while not self.alto.is_set():
            libres = self.cupos_libres()
            if self.listo and libres:
                try:
                    a = con_reintento(lambda: self.stub.PedirTrabajo(
                        pb.PideTrabajo(nodo=self.nodo, cupos_libres=libres),
                        timeout=config.PLAZO_RPC_S), intentos=3, que="PedirTrabajo")
                except grpc.RpcError:
                    a = None
                if a is not None and a.hay_trabajo:
                    datos = {"job_id": a.job_id, "modelo": a.modelo, "config_json": a.config_json,
                             "semilla": a.semilla, "intento": a.intento}
                    if a.version_datos != self.version:
                        log.error("Trabajo %s con otra versión de datos; se rechaza", a.job_id)
                        self.stub.ReportarFallo(pb.FalloNodo(
                            job_id=a.job_id, nodo=self.nodo, intento=a.intento,
                            error="versión de datos distinta"), timeout=config.PLAZO_RPC_S)
                        continue
                    p = ctx_mp.Process(target=proceso_trabajo, daemon=True, args=(
                        datos, self.direccion, self.nodo, self.carpeta, self.retraso))
                    p.start()
                    with self.lock:
                        self.corriendo[a.job_id] = (a.modelo, p)
                    continue
            self.alto.wait(0.5)


def main():
    n = Nodo()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: n.alto.set())
    n.servir()
    with n.lock:
        for _, p in n.corriendo.values():
            p.terminate()


if __name__ == "__main__":
    main()
