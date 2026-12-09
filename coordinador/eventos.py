"""Bus de eventos para el streaming del dashboard (rpc ObservarEventos).

Cada suscriptor tiene una cola con tope. Si el dashboard es lento o se llena de visitas, se
tiran sus eventos más viejos y el coordinador nunca se frena (BULKHEAD: el dashboard está
aislado del sistema). También hay un tope de suscriptores.
"""
import json
import queue
import threading
import time


class BusEventos:
    def __init__(self, max_suscriptores=5, tam_cola=1000):
        self.max_suscriptores, self.tam_cola = max_suscriptores, tam_cola
        self._subs = []
        self._lock = threading.Lock()

    def suscribir(self):
        with self._lock:
            if len(self._subs) >= self.max_suscriptores:
                return None
            q = queue.Queue(maxsize=self.tam_cola)
            self._subs.append(q)
            return q

    def desuscribir(self, q):
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def publicar(self, tipo, **datos):
        evento = (tipo, time.time(), json.dumps(datos, default=str))
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(evento)
            except queue.Full:            # suscriptor lento: se tira el evento más viejo
                try:
                    q.get_nowait()
                    q.put_nowait(evento)
                except (queue.Empty, queue.Full):
                    pass
