"""Empaqueta los datos preparados en un zip para pasarlo a las otras laptops.

    python preparacion/empaquetar.py                         -> datos_preparados.zip
    python preparacion/empaquetar.py --verificar datos_preparados

Las otras laptops descomprimen el zip en la raíz del proyecto (queda datos_preparados/).
Al arrancar, cada nodo recalcula el hash: si el zip llegó dañado, el nodo sale "no listo".
"""
import argparse
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.trabajos import ARCHIVO_VERSION, ARCHIVOS_DATOS, hash_datos, leer_version  # noqa: E402


def verificar(carpeta):
    esperado, real = leer_version(carpeta), hash_datos(carpeta)
    ok = esperado == real
    print(f"{carpeta}: hash {real} | registrado {esperado} -> {'OK' if ok else 'NO COINCIDE'}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--carpeta", default="datos_preparados")
    ap.add_argument("--zip", default="datos_preparados.zip")
    ap.add_argument("--verificar", metavar="CARPETA")
    a = ap.parse_args()
    if a.verificar:
        sys.exit(0 if verificar(a.verificar) else 1)
    if not verificar(a.carpeta):
        sys.exit("Los datos no coinciden con su VERSION_DATOS; vuelva a prepararlos.")
    nombre = os.path.basename(os.path.normpath(a.carpeta))
    with zipfile.ZipFile(a.zip, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ARCHIVOS_DATOS + (ARCHIVO_VERSION, "particion.json"):
            z.write(os.path.join(a.carpeta, f), f"{nombre}/{f}")
    print(f"Listo: {a.zip} ({os.path.getsize(a.zip) / 1e6:.0f} MB)")
