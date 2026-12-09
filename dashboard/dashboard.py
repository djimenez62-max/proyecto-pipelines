"""Dashboard en tiempo real (contenedor propio).   python dashboard/dashboard.py

El navegador no habla gRPC, así que este servidor hace de puente:
    coordinador --(gRPC streaming ObservarEventos + Estado)--> dashboard.py --(SSE)--> navegador
Está AISLADO del sistema: si el dashboard se cae o se llena de visitas, el coordinador sigue
igual (su cola de eventos tiene tope y descarta lo viejo).
"""
import collections
import json
import logging
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import grpc  # noqa: E402

from common.utilidades import crear_canal, espera_backoff, pb, pb_grpc  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [dashboard] %(message)s")
log = logging.getLogger("dashboard")
HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")

stub = pb_grpc.CoordinadorStub(crear_canal(
    os.environ.get("DIRECCION_COORDINADOR", "localhost:50051")))
eventos = collections.deque(maxlen=500)     # (id, tipo, ts, datos)
estado = {"foto": None, "conectado": False, "contador": 0}
lock = threading.Lock()


def seguir_eventos():
    """Se suscribe al stream de eventos; si se corta, reintenta con backoff."""
    intento = 0
    while True:
        try:
            for ev in stub.ObservarEventos(pb.Vacio()):
                intento = 0
                with lock:
                    estado["contador"] += 1
                    eventos.append((estado["contador"], ev.tipo, ev.ts, json.loads(ev.datos_json)))
        except grpc.RpcError as e:
            log.warning("stream de eventos cortado (%s); reintentando", e.code().name)
        time.sleep(espera_backoff(min(intento, 5), 0.5, 10))
        intento += 1


def refrescar_foto():
    """Cada segundo pide la foto completa del estado (nodos, trabajos, historial)."""
    while True:
        try:
            f = json.loads(stub.Estado(pb.Vacio(), timeout=3).json)
            with lock:
                estado["foto"], estado["conectado"] = f, True
        except grpc.RpcError:
            with lock:
                estado["conectado"] = False
        time.sleep(1)


class Manejador(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/":
            datos = open(HTML, "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(datos)
        elif self.path == "/flujo":
            self.flujo()
        else:
            self.send_error(404)

    def flujo(self):
        """Server-Sent Events: manda la foto y los eventos nuevos cada segundo."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        visto = 0
        try:
            while True:
                with lock:
                    nuevos = [e for e in eventos if e[0] > visto]
                    msg = {"conectado": estado["conectado"], "foto": estado["foto"],
                           "eventos": [{"tipo": t, "ts": ts, "datos": d} for _, t, ts, d in nuevos]}
                if nuevos:
                    visto = nuevos[-1][0]
                self.wfile.write(f"data: {json.dumps(msg)}\n\n".encode())
                self.wfile.flush()
                time.sleep(1)
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    threading.Thread(target=seguir_eventos, daemon=True).start()
    threading.Thread(target=refrescar_foto, daemon=True).start()
    puerto = int(os.environ.get("PUERTO_WEB", 8080))
    log.info("Dashboard en http://localhost:%d", puerto)
    ThreadingHTTPServer(("0.0.0.0", puerto), Manejador).serve_forever()
