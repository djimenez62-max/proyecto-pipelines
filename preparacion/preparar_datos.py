"""PASO PREVIO: preparación de datos (se hace UNA sola vez, en UNA laptop, antes de medir).

    python preparacion/preparar_datos.py --nuscenes nuscenes --salida datos_preparados
    python preparacion/preparar_datos.py --sinteticos --salida datos_prueba   (sin nuScenes)

Genera en la carpeta de salida:
    objetos.csv        una fila por objeto anotado (categoría, tamaño, distancia, visibilidad,
                       puntos de lidar y de radar, velocidad, escena y partición)
    recortes.npy       recorte de cámara de cada objeto, 64x64x3 (uint8)
    recortes_meta.csv  clase agrupada (vehiculo / peaton / otros) y partición de cada recorte
    particion.json     escena -> partición
    VERSION_DATOS      hash SHA-256 del contenido: entra al job_id y lo verifica cada nodo

Partición POR ESCENA (no al azar): las escenas se ordenan por nombre;
las 6 primeras = entrenamiento, 2 siguientes = validación, 2 últimas = prueba.
Los demás nodos NO corren esto: reciben esta carpeta ya hecha (empaquetar.py).
No modifica la base original de nuScenes, solo la lee.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.trabajos import ARCHIVO_VERSION, hash_datos  # noqa: E402

CAMARAS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
TAM = 64           # tamaño fijo de los recortes
MIN_PIXELES = 8    # recortes más chicos se descartan (objeto casi invisible)
NOMBRES_CLASE = ["vehiculo", "peaton", "otros"]


def clase_agrupada(categoria: str) -> int:
    if categoria.startswith("vehicle."):
        return 0
    if categoria.startswith("human.pedestrian"):
        return 1
    return 2


def particion_por_escena(escenas):
    nombres = sorted(escenas)
    n = len(nombres)
    n_prueba = n_val = max(1, round(n * 0.2))
    return {e: ("entrenamiento" if i < n - n_val - n_prueba else
                "validacion" if i < n - n_prueba else "prueba")
            for i, e in enumerate(nombres)}


def guardar(salida, filas, recortes, meta, particion):
    os.makedirs(salida, exist_ok=True)
    pd.DataFrame(filas).to_csv(os.path.join(salida, "objetos.csv"), index=False,
                               lineterminator="\n")
    pd.DataFrame(meta).to_csv(os.path.join(salida, "recortes_meta.csv"), index=False,
                              lineterminator="\n")
    np.save(os.path.join(salida, "recortes.npy"), np.stack(recortes))
    with open(os.path.join(salida, "particion.json"), "w") as f:
        json.dump(particion, f, indent=2)
    version = hash_datos(salida)
    with open(os.path.join(salida, ARCHIVO_VERSION), "w") as f:
        f.write(version)
    df = pd.DataFrame(filas)
    print(f"\nLISTO: {len(filas)} objetos, {len(recortes)} recortes -> {salida}")
    print(f"VERSION_DATOS = {version}")
    print(df.groupby("particion").size().to_string())
    print(pd.DataFrame(meta).groupby(["particion", "clase_nombre"]).size().to_string())


def abrir_nuscenes(raiz, version_ns):
    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(version=version_ns, dataroot=raiz, verbose=True)
    return nusc, particion_por_escena([s["name"] for s in nusc.scene])


def procesar_muestras(nusc, particion, desde, hasta, primer_recorte=0):
    """Procesa las muestras [desde, hasta). Devuelve filas, recortes y meta.
    `primer_recorte` permite procesar por tramos y obtener exactamente lo mismo."""
    from PIL import Image
    from nuscenes.utils.geometry_utils import BoxVisibility, view_points
    filas, recortes, meta = [], [], []
    for i in range(desde, hasta):
        muestra = nusc.sample[i]
        escena = nusc.get("scene", muestra["scene_token"])["name"]
        part = particion[escena]
        lidar = nusc.get("sample_data", muestra["data"]["LIDAR_TOP"])
        ego = np.array(nusc.get("ego_pose", lidar["ego_pose_token"])["translation"])

        # para cada objeto, la cámara donde su caja proyectada se ve más grande
        mejor = {}
        for cam in CAMARAS:
            ruta, cajas, K = nusc.get_sample_data(muestra["data"][cam],
                                                  box_vis_level=BoxVisibility.ANY)
            for c in cajas:
                esquinas = c.corners()
                esquinas = esquinas[:, esquinas[2] > 0.1]       # solo lo que está enfrente
                if esquinas.shape[1] == 0:
                    continue
                pts = view_points(esquinas, K, normalize=True)[:2]
                caja = (pts[0].min(), pts[1].min(), pts[0].max(), pts[1].max())
                area = max(0, caja[2] - caja[0]) * max(0, caja[3] - caja[1])
                if c.token not in mejor or area > mejor[c.token][0]:
                    mejor[c.token] = (area, ruta, caja)

        abiertas = {}
        for token in muestra["anns"]:
            ann = nusc.get("sample_annotation", token)
            ancho, largo, alto = ann["size"]
            vel = nusc.box_velocity(token)[:2]
            recorte = -1
            if token in mejor:
                _, ruta, (x0, y0, x1, y1) = mejor[token]
                if ruta not in abiertas:
                    abiertas[ruta] = Image.open(ruta).convert("RGB")
                img = abiertas[ruta]
                x0, y0 = max(0, int(x0)), max(0, int(y0))
                x1, y1 = min(img.width, int(x1)), min(img.height, int(y1))
                if x1 - x0 >= MIN_PIXELES and y1 - y0 >= MIN_PIXELES:
                    recorte = primer_recorte + len(recortes)
                    recortes.append(np.asarray(img.crop((x0, y0, x1, y1))
                                               .resize((TAM, TAM), Image.BILINEAR), np.uint8))
                    clase = clase_agrupada(ann["category_name"])
                    meta.append({"recorte": recorte, "escena": escena, "particion": part,
                                 "clase": clase, "clase_nombre": NOMBRES_CLASE[clase]})
            filas.append({
                "escena": escena, "particion": part, "categoria": ann["category_name"],
                "ancho": ancho, "largo": largo, "alto": alto,
                "distancia": float(np.linalg.norm(np.array(ann["translation"][:2]) - ego[:2])),
                "visibilidad": int(ann["visibility_token"]),
                "puntos_lidar": ann["num_lidar_pts"], "puntos_radar": ann["num_radar_pts"],
                "velocidad": float(np.linalg.norm(vel)) if not np.isnan(vel).any() else np.nan,
                "recorte": recorte})
        if i % 40 == 0:
            print(f"  muestra {i}/{len(nusc.sample)}")
    return filas, recortes, meta


def desde_nuscenes(raiz, version_ns, salida):
    nusc, particion = abrir_nuscenes(raiz, version_ns)
    print("Partición por escena:", json.dumps(particion, indent=1))
    filas, recortes, meta = procesar_muestras(nusc, particion, 0, len(nusc.sample))
    guardar(salida, filas, recortes, meta, particion)


def sinteticos(salida, n=4000, semilla=0):
    """Datos de mentira con el mismo formato, para probar el sistema sin nuScenes."""
    rng = np.random.default_rng(semilla)
    cats = {"vehicle.car": (1.9, 4.5, 1.7), "vehicle.truck": (2.5, 7.0, 3.0),
            "human.pedestrian.adult": (0.7, 0.7, 1.75), "movable_object.barrier": (2.3, 0.5, 1.0)}
    nombres = list(cats)
    escenas = [f"scene-{k:04d}" for k in range(10)]
    particion = particion_por_escena(escenas)
    filas, recortes, meta = [], [], []
    for k in range(n):
        cat = nombres[int(rng.integers(len(nombres)))]
        escena = escenas[int(rng.integers(10))]
        ancho, largo, alto = (np.array(cats[cat]) * rng.uniform(0.85, 1.15, 3)).tolist()
        dist, vis = float(rng.uniform(3, 60)), int(rng.integers(1, 5))
        lidar = int(rng.poisson(max(0.0, 400 * ancho * largo * alto / dist ** 1.6 * (0.4 + 0.2 * vis))))
        clase = clase_agrupada(cat)
        img = rng.integers(60, 120, (TAM, TAM, 3)).astype(np.float32)
        h, w = [(16, 44), (48, 12), (18, 18)][clase]
        y0, x0 = int(rng.integers(0, TAM - h)), int(rng.integers(0, TAM - w))
        img[y0:y0 + h, x0:x0 + w] = [(200, 60, 60), (60, 200, 60), (60, 60, 200)][clase]
        recortes.append(np.clip(img + rng.normal(0, 20, img.shape), 0, 255).astype(np.uint8))
        meta.append({"recorte": k, "escena": escena, "particion": particion[escena],
                     "clase": clase, "clase_nombre": NOMBRES_CLASE[clase]})
        filas.append({"escena": escena, "particion": particion[escena], "categoria": cat,
                      "ancho": ancho, "largo": largo, "alto": alto, "distancia": dist,
                      "visibilidad": vis, "puntos_lidar": lidar,
                      "puntos_radar": int(rng.poisson(2)), "velocidad": float(rng.uniform(0, 10)),
                      "recorte": k})
    guardar(salida, filas, recortes, meta, particion)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nuscenes", default="nuscenes", help="carpeta con v1.0-mini/, samples/")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--salida", default="datos_preparados")
    ap.add_argument("--sinteticos", action="store_true")
    a = ap.parse_args()
    if a.sinteticos:
        sinteticos(a.salida)
    else:
        desde_nuscenes(a.nuscenes, a.version, a.salida)
