"""Cola de trabajos del coordinador: estados, asignación, reasignación e idempotencia.

Esta parte no sabe nada de gRPC (eso está en servidor.py), así se puede probar sola.

Estados de un trabajo:   PENDIENTE -> CORRIENDO -> TERMINADO
                                  ^         |
                                  +---------+  (nodo caído, plazo vencido o fallo)
                         tras MAX_INTENTOS  -> FALLIDO

Todo cambio se guarda en SQLite: si el coordinador se cae, al volver recupera la cola.
"""
import json
import logging
import os
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field

from common import config
from common.trabajos import calcular_peticion_id, expandir
from common.utilidades import escribir_atomico, escribir_json_atomico

log = logging.getLogger("cola")

PENDIENTE, CORRIENDO, TERMINADO, FALLIDO = "PENDIENTE", "CORRIENDO", "TERMINADO", "FALLIDO"


@dataclass
class Trabajo:
    job_id: str
    modelo: str
    config: dict
    semilla: int
    version_datos: str
    orden: int = 0
    estado: str = PENDIENTE
    nodo: str = ""
    intento: int = 0                 # ficha de la asignación vigente
    reasignaciones: int = 0
    excluidos: list = field(default_factory=list)   # nodos donde le venció el plazo o falló
    creado: float = 0.0
    inicio: float = 0.0
    plazo: float = 0.0               # hora límite del intento actual
    fin: float = 0.0
    segundos: float = 0.0
    progreso: dict = field(default_factory=dict)
    metricas: dict = field(default_factory=dict)
    error: str = ""
    historial: list = field(default_factory=list)   # un tramo por intento (para la gráfica)
    curva: list = field(default_factory=list)       # [época, pérdida] para el dashboard


class Breaker:
    """CIRCUIT BREAKER por nodo.
    CERRADO: recibe trabajos.  ABIERTO: tras `umbral` fallos seguidos no recibe nada durante
    `espera` segundos.  SEMI: pasado ese tiempo recibe UN trabajo de prueba; si sale bien se
    cierra, si falla se vuelve a abrir."""

    def __init__(self, umbral=3, espera=30.0):
        self.umbral, self.espera = umbral, espera
        self.estado, self.fallos, self.abierto_en, self.prueba = "CERRADO", 0, 0.0, False

    def permite(self, ahora):
        if self.estado == "ABIERTO" and ahora - self.abierto_en >= self.espera:
            self.estado, self.prueba = "SEMI", False
        if self.estado == "ABIERTO":
            return False
        return not (self.estado == "SEMI" and self.prueba)

    def asignado(self):
        if self.estado == "SEMI":
            self.prueba = True

    def exito(self):
        self.estado, self.fallos, self.prueba = "CERRADO", 0, False

    def fallo(self, ahora):
        self.fallos += 1
        self.prueba = False
        if self.estado == "SEMI" or self.fallos >= self.umbral:
            self.estado, self.abierto_en = "ABIERTO", ahora


@dataclass
class Nodo:
    nodo: str
    ultimo_latido: float = 0.0
    vivo: bool = True
    listo: bool = False
    motivo_no_listo: str = ""
    cupos: dict = field(default_factory=dict)
    max_simultaneos: int = 1
    corriendo: list = field(default_factory=list)
    terminados: int = 0
    fallos: int = 0
    version_datos: str = ""
    segundos_arranque: float = 0.0
    breaker: Breaker = field(default_factory=Breaker)

    def a_dict(self):
        d = {k: v for k, v in asdict(self).items() if k != "breaker"}
        d["breaker"] = self.breaker.estado
        return d


class Almacen:
    """Persistencia en disco: SQLite para la cola, archivos para resultados y checkpoints."""

    def __init__(self, carpeta):
        self.carpeta = carpeta
        os.makedirs(os.path.join(carpeta, "resultados"), exist_ok=True)
        os.makedirs(os.path.join(carpeta, "checkpoints"), exist_ok=True)
        self.db = sqlite3.connect(os.path.join(carpeta, "cola.db"), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS trabajos (job_id TEXT PRIMARY KEY, datos TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS peticiones (id TEXT PRIMARY KEY, datos TEXT)")
        self.db.commit()

    def guardar(self, t: Trabajo):
        self.db.execute("INSERT OR REPLACE INTO trabajos VALUES (?, ?)",
                        (t.job_id, json.dumps(asdict(t))))
        self.db.commit()

    def guardar_peticion(self, pid, datos):
        self.db.execute("INSERT OR REPLACE INTO peticiones VALUES (?, ?)", (pid, json.dumps(datos)))
        self.db.commit()

    def cargar(self):
        trabajos = [Trabajo(**json.loads(r[0]))
                    for r in self.db.execute("SELECT datos FROM trabajos")]
        peticiones = {r[0]: json.loads(r[1])
                      for r in self.db.execute("SELECT id, datos FROM peticiones")}
        return trabajos, peticiones

    def borrar_todo(self):
        self.db.execute("DELETE FROM trabajos")
        self.db.execute("DELETE FROM peticiones")
        self.db.commit()
        for sub in ("resultados", "checkpoints"):
            raiz = os.path.join(self.carpeta, sub)
            for actual, _, archivos in os.walk(raiz, topdown=False):
                for a in archivos:
                    os.unlink(os.path.join(actual, a))
                if actual != raiz:
                    os.rmdir(actual)

    def ruta_resultado(self, job_id, nombre):
        return os.path.join(self.carpeta, "resultados", job_id, nombre)

    def ruta_checkpoint(self, job_id):
        return os.path.join(self.carpeta, "checkpoints", f"{job_id}.ckpt")


class Cola:
    def __init__(self, almacen: Almacen, publicar=lambda tipo, **d: None, version_datos="",
                 nodo_caido_s=config.NODO_CAIDO_S, max_intentos=config.MAX_INTENTOS,
                 plazos=None):
        self.almacen = almacen
        self.publicar = publicar
        self.version_datos = version_datos     # hash esperado de los datos ("" = se aprende)
        self.nodo_caido_s = nodo_caido_s
        self.max_intentos = max_intentos
        self.plazos = plazos or config.PLAZO_S
        self.lock = threading.RLock()
        self.nodos: dict[str, Nodo] = {}
        self.stats = {"envios": 0, "envios_repetidos": 0, "reasignaciones": 0,
                      "duplicados_descartados": 0}
        trabajos, self.peticiones = almacen.cargar()
        self.trabajos = {t.job_id: t for t in trabajos}
        self._orden = max((t.orden for t in trabajos), default=0)
        self._recuperar()

    # ------------------------------------------------------------------ recuperación
    def _recuperar(self):
        """Tras un reinicio, lo que estaba CORRIENDO se respeta: se crea el nodo con un
        latido "de cortesía". Si ese nodo sigue vivo, manda su latido y continúa; si no,
        en NODO_CAIDO_S segundos se marca caído y su trabajo vuelve a la cola."""
        ahora = time.time()
        corriendo = [t for t in self.trabajos.values() if t.estado == CORRIENDO]
        for t in corriendo:
            n = self.nodos.setdefault(t.nodo, Nodo(t.nodo, ultimo_latido=ahora))
            n.corriendo.append(t.job_id)
            t.plazo = max(t.plazo, ahora + self.nodo_caido_s)
        if self.trabajos:
            log.info("Cola recuperada de disco: %d trabajos (%d corriendo)",
                     len(self.trabajos), len(corriendo))

    # ------------------------------------------------------------------ utilidades
    def _cerrar_tramo(self, t: Trabajo, tipo: str, ahora: float):
        if t.historial and t.historial[-1]["fin"] is None:
            t.historial[-1]["fin"] = ahora
            t.historial[-1]["tipo"] = tipo

    def _devolver_a_cola(self, t: Trabajo, motivo: str, excluir: bool, ahora: float):
        """REASIGNACIÓN: el trabajo vuelve a PENDIENTE (o FALLIDO si agotó intentos)."""
        anterior = t.nodo
        self._cerrar_tramo(t, motivo, ahora)
        if excluir and anterior and anterior not in t.excluidos:
            t.excluidos.append(anterior)
        t.nodo, t.plazo, t.progreso = "", 0.0, {}
        t.reasignaciones += 1
        self.stats["reasignaciones"] += 1
        if t.intento >= self.max_intentos:
            t.estado, t.fin = FALLIDO, ahora
            t.error = f"agotó {self.max_intentos} intentos (último: {motivo})"
            self.publicar("trabajo_fallido", job_id=t.job_id, error=t.error)
        else:
            t.estado = PENDIENTE
            self.publicar("trabajo_reasignado", job_id=t.job_id, desde=anterior,
                          motivo=motivo, modelo=t.modelo)
        self.almacen.guardar(t)
        log.warning("Trabajo %s devuelto a la cola (%s) desde %s", t.job_id, motivo, anterior)

    def _vigente(self, job_id, nodo, intento):
        """¿Este nodo tiene la asignación vigente de este trabajo?"""
        t = self.trabajos.get(job_id)
        ok = t is not None and t.estado == CORRIENDO and t.nodo == nodo and t.intento == intento
        return t, ok

    # ------------------------------------------------------------------ usuario
    def enviar(self, modelo, config_base, grid, semilla, etiqueta=""):
        """Crea los trabajos de una petición. Si alguno ya existe, NO se duplica: se
        devuelve el existente (envío repetido = idempotente). Lanza ValueError si es inválida."""
        if not self.version_datos:
            raise RuntimeError("todavía no se conoce la versión de los datos (ningún nodo listo)")
        pares = expandir(modelo, config_base, grid, semilla, self.version_datos)
        ahora = time.time()
        nuevos = existentes = 0
        salida = []
        with self.lock:
            self.stats["envios"] += 1
            for jid, cfg in pares:
                t = self.trabajos.get(jid)
                if t is None:
                    self._orden += 1
                    t = Trabajo(jid, modelo, cfg, int(semilla), self.version_datos,
                                orden=self._orden, creado=ahora)
                    self.trabajos[jid] = t
                    self.almacen.guardar(t)
                    nuevos += 1
                    self.publicar("trabajo_nuevo", job_id=jid, modelo=modelo, config=cfg)
                else:
                    existentes += 1
                salida.append(t)
            if nuevos == 0:
                self.stats["envios_repetidos"] += 1
            pid = calcular_peticion_id([p[0] for p in pares])
            if pid not in self.peticiones:
                self.peticiones[pid] = {"etiqueta": etiqueta, "modelo": modelo,
                                        "job_ids": [p[0] for p in pares], "creado": ahora}
                self.almacen.guardar_peticion(pid, self.peticiones[pid])
        log.info("Petición %s (%s): %d nuevos, %d ya existían", pid, modelo, nuevos, existentes)
        return pid, salida, nuevos, existentes

    def resumen(self, pid):
        """Estado de una petición y, si es un grid, la mejor configuración en validación."""
        with self.lock:
            p = self.peticiones.get(pid)
            if p is None:
                return None
            ts = [self.trabajos[j] for j in p["job_ids"] if j in self.trabajos]
            por_estado = {}
            for t in ts:
                por_estado[t.estado] = por_estado.get(t.estado, 0) + 1
            r = {"peticion_id": pid, "etiqueta": p["etiqueta"], "total": len(ts),
                 "por_estado": por_estado,
                 "completa": all(t.estado in (TERMINADO, FALLIDO) for t in ts)}
            hechos = [t for t in ts if t.estado == TERMINADO]
            if hechos:
                if p["modelo"] == "cnn":
                    mejor = max(hechos, key=lambda t: t.metricas["val"]["exactitud"])
                    r["criterio"] = "mayor exactitud en validación"
                else:
                    mejor = min(hechos, key=lambda t: t.metricas["val"]["rmse"])
                    r["criterio"] = "menor RMSE en validación"
                r["mejor"] = mejor
            return r

    def foto(self):
        """Todo el estado para el dashboard."""
        with self.lock:
            conteo = {PENDIENTE: 0, CORRIENDO: 0, TERMINADO: 0, FALLIDO: 0}
            for t in self.trabajos.values():
                conteo[t.estado] += 1
            trabajos = []
            for t in sorted(self.trabajos.values(), key=lambda x: x.orden):
                d = asdict(t)
                d.pop("excluidos")
                trabajos.append(d)
            return {"ahora": time.time(), "conteo": conteo, "stats": dict(self.stats),
                    "version_datos": self.version_datos,
                    "nodos": [n.a_dict() for n in self.nodos.values()], "trabajos": trabajos}

    def reiniciar(self):
        """Borra cola, resultados y checkpoints (solo para repetir mediciones)."""
        with self.lock:
            self.trabajos.clear()
            self.peticiones.clear()
            self.almacen.borrar_todo()
            for k in self.stats:
                self.stats[k] = 0
            self._orden = 0
            self.publicar("reinicio")

    # ------------------------------------------------------------------ nodos
    def latido(self, nodo, listo, corriendo, cupos, max_simultaneos, version, arranque,
               motivo=""):
        """HEARTBEAT. Registra al nodo y le dice qué trabajos ya no debe seguir corriendo."""
        ahora = time.time()
        cancelar = []
        with self.lock:
            n = self.nodos.get(nodo)
            nuevo = n is None or not n.vivo
            if n is None:
                n = self.nodos[nodo] = Nodo(nodo)
            if not self.version_datos and listo and version:
                self.version_datos = version          # primer nodo listo define la versión
                log.info("Versión de datos aprendida del nodo %s: %s", nodo, version)
            if listo and self.version_datos and version != self.version_datos:
                listo, motivo = False, f"datos distintos ({version} != {self.version_datos})"
            n.ultimo_latido, n.vivo, n.listo, n.motivo_no_listo = ahora, True, listo, motivo
            n.cupos, n.max_simultaneos = dict(cupos), max(1, max_simultaneos)
            n.corriendo, n.version_datos = list(corriendo), version
            if arranque:
                n.segundos_arranque = arranque
            if nuevo:
                self.publicar("nodo_arriba", nodo=nodo, listo=listo)
                log.info("Nodo %s conectado (listo=%s %s)", nodo, listo, motivo)
            for jid in corriendo:
                t = self.trabajos.get(jid)
                if t is not None and t.nodo == nodo and t.estado in (CORRIENDO, TERMINADO):
                    continue                          # lo está corriendo o acaba de entregarlo
                cancelar.append(jid)                  # ya no es suyo: otro intento lo tiene
        return cancelar

    def pedir(self, nodo, cupos_libres):
        """CONSUMIDORES COMPETIDORES: el nodo pide trabajo cuando tiene cupo libre."""
        ahora = time.time()
        with self.lock:
            n = self.nodos.get(nodo)
            if n is None or not n.vivo or not n.listo:
                return None                           # health check: no listo = no recibe
            antes = n.breaker.estado
            permitido = n.breaker.permite(ahora)
            if n.breaker.estado != antes:
                self.publicar("breaker", nodo=nodo, estado=n.breaker.estado)
            if not permitido:
                return None
            hay_otros = any(m.vivo and m.listo and m.nodo != nodo for m in self.nodos.values())
            pendientes = sorted((t for t in self.trabajos.values() if t.estado == PENDIENTE),
                                key=lambda t: (-config.PRIORIDAD[t.modelo], t.orden))
            for t in pendientes:
                if cupos_libres.get(t.modelo, 0) <= 0:
                    continue                          # BULKHEAD: sin cupo para ese modelo
                if nodo in t.excluidos and hay_otros:
                    continue                          # no regresarlo al nodo que falló
                t.estado, t.nodo = CORRIENDO, nodo
                t.intento += 1
                t.inicio = t.inicio or ahora
                t.plazo = ahora + self.plazos[t.modelo]      # TIMEOUT según el modelo
                t.historial.append({"nodo": nodo, "intento": t.intento, "inicio": ahora,
                                    "fin": None, "tipo": None})
                n.breaker.asignado()
                self.almacen.guardar(t)
                self.publicar("trabajo_asignado", job_id=t.job_id, nodo=nodo,
                              modelo=t.modelo, intento=t.intento)
                return t
        return None

    def progreso(self, job_id, nodo, intento, datos):
        with self.lock:
            t, ok = self._vigente(job_id, nodo, intento)
            if ok:
                t.progreso = datos
                t.curva = [c for c in t.curva if c[0] < datos["epoca"]] + \
                    [[datos["epoca"], datos["perdida"]]]
                self.publicar("progreso", job_id=job_id, nodo=nodo, **datos)
            return ok

    def guardar_checkpoint(self, job_id, nodo, intento, datos: bytes):
        """El checkpoint vive en el coordinador, no en el nodo: si la laptop se apaga,
        otra laptop puede retomar el entrenamiento desde la última época."""
        with self.lock:
            _, ok = self._vigente(job_id, nodo, intento)
        if ok:
            escribir_atomico(self.almacen.ruta_checkpoint(job_id), datos)
        return ok

    def obtener_checkpoint(self, job_id):
        p = self.almacen.ruta_checkpoint(job_id)
        return open(p, "rb").read() if os.path.exists(p) else b""

    def resultado(self, job_id, nodo, intento, metricas, modelo_bytes, formato, segundos):
        """RESULTADO ÚNICO por job_id. Se descarta si el trabajo ya terminó (duplicado) o si
        viene de un intento que ya fue reemplazado (nodo lento)."""
        ahora = time.time()
        with self.lock:
            t = self.trabajos.get(job_id)
            if t is None:
                return False, "job_id desconocido"
            if t.estado == TERMINADO or t.intento != intento:
                self.stats["duplicados_descartados"] += 1
                motivo = ("ya existe un resultado" if t.estado == TERMINADO
                          else f"intento {intento} vencido (vigente: {t.intento})")
                self.publicar("duplicado_descartado", job_id=job_id, nodo=nodo, motivo=motivo)
                log.warning("Resultado de %s desde %s DESCARTADO: %s", job_id, nodo, motivo)
                return False, motivo
            escribir_atomico(self.almacen.ruta_resultado(job_id, "modelo.bin"), modelo_bytes)
            escribir_atomico(self.almacen.ruta_resultado(job_id, "formato.txt"), formato.encode())
            escribir_json_atomico(self.almacen.ruta_resultado(job_id, "metricas.json"), metricas)
            self._cerrar_tramo(t, "terminado", ahora)
            t.estado, t.fin, t.metricas, t.segundos = TERMINADO, ahora, metricas, segundos
            t.nodo, t.plazo, t.error = nodo, 0.0, ""
            self.almacen.guardar(t)
            ck = self.almacen.ruta_checkpoint(job_id)
            if os.path.exists(ck):
                os.unlink(ck)
            n = self.nodos.get(nodo)
            if n:
                n.terminados += 1
                n.breaker.exito()
            self.publicar("trabajo_terminado", job_id=job_id, nodo=nodo, modelo=t.modelo,
                          segundos=segundos, metricas=metricas)
            return True, ""

    def fallo(self, job_id, nodo, intento, error):
        with self.lock:
            t, ok = self._vigente(job_id, nodo, intento)
            if not ok:
                return False
            t.error = error
            n = self.nodos.get(nodo)
            if n:
                n.fallos += 1
                n.breaker.fallo(time.time())
            self._devolver_a_cola(t, "fallo", excluir=True, ahora=time.time())
            return True

    # ------------------------------------------------------------------ vigilancia
    def vigilar(self, ahora=None):
        """Se llama cada segundo. Detecta nodos sin latido y trabajos con plazo vencido."""
        ahora = ahora or time.time()
        with self.lock:
            for n in self.nodos.values():
                if n.vivo and ahora - n.ultimo_latido > self.nodo_caido_s:
                    n.vivo, n.listo = False, False
                    log.warning("Nodo %s CAÍDO (%.0fs sin latido)", n.nodo,
                                ahora - n.ultimo_latido)
                    self.publicar("nodo_caido", nodo=n.nodo)
                    for t in self.trabajos.values():
                        if t.estado == CORRIENDO and t.nodo == n.nodo:
                            self._devolver_a_cola(t, "nodo_caido", excluir=False, ahora=ahora)
            for t in self.trabajos.values():
                if t.estado == CORRIENDO and t.plazo and ahora > t.plazo:
                    n = self.nodos.get(t.nodo)
                    if n:
                        n.fallos += 1
                        n.breaker.fallo(ahora)
                    self._devolver_a_cola(t, "plazo_vencido", excluir=True, ahora=ahora)
