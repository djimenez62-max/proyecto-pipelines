"""Corre un experimento de la bitácora POR EL SISTEMA DISTRIBUIDO y agrega su entrada.

    python experimentos/correr_experimento.py experimentos/exp1.json

El JSON trae: id, hipotesis, y una lista de "peticiones" (modelo, config, grid, semilla).
Se llenan solos: ID y job_id, modelo y datos, configuración y resultados (validación, prueba,
tiempo y nodo). La CONCLUSIÓN la escribe el equipo a mano en docs/bitacora.md.
"""
import json
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

from cliente.cliente import conectar, enviar, esperar  # noqa: E402

BITACORA = os.path.join(RAIZ, "docs", "bitacora.md")


def resumen_metricas(modelo, m):
    if modelo == "cnn":
        return (f"val exactitud {m['val']['exactitud']:.3f} · "
                f"prueba exactitud {m['prueba']['exactitud']:.3f}")
    return (f"val RMSE {m['val']['rmse']:.2f} R² {m['val']['r2']:.3f} · "
            f"prueba RMSE {m['prueba']['rmse']:.2f} R² {m['prueba']['r2']:.3f}")


def main(ruta):
    exp = json.load(open(ruta, encoding="utf-8"))
    stub = conectar()
    filas, ids, version = [], [], ""
    for p in exp["peticiones"]:
        res = enviar(stub, p["modelo"], p.get("config"), p.get("grid"), p.get("semilla", 42),
                     exp["id"])
        ids += [t.job_id for t in res.trabajos]
        print(f"{exp['id']}: {len(res.trabajos)} trabajos ({res.nuevos} nuevos)")
    foto = esperar(stub, ids)
    por_id = {t["job_id"]: t for t in foto["trabajos"]}
    for jid in ids:
        t = por_id[jid]
        version = t["version_datos"]
        if t["estado"] != "TERMINADO":
            filas.append(f"| `{jid}` | {t['modelo']} | `{json.dumps(t['config'])}` | "
                         f"{t['estado']} | — | — |")
            continue
        filas.append(f"| `{jid}` | {t['modelo']} | `{json.dumps(t['config'])}` (semilla "
                     f"{t['semilla']}) | {resumen_metricas(t['modelo'], t['metricas'])} | "
                     f"{t['segundos']:.1f}s | {t['nodo']} |")

    entrada = [
        f"\n## {exp['id']} — {exp['titulo']}\n",
        f"- **ID:** {exp['id']} · job_id: " + ", ".join(f"`{j}`" for j in ids),
        f"- **Hipótesis:** {exp['hipotesis']}",
        f"- **Modelo y datos:** {', '.join(sorted({p['modelo'] for p in exp['peticiones']}))} · "
        f"nuScenes v1.0-mini (versión de datos `{version}`) · partición por escena 6/2/2 · "
        f"variables: {exp.get('variables', 'distancia, tamaño, visibilidad y categoría')}",
        "- **Configuración y resultados:**\n",
        "| job_id | Modelo | Configuración | Métricas | Tiempo | Nodo |",
        "|---|---|---|---|---|---|", *filas,
        "\n- **Conclusión:** _(escribir: ¿se cumplió la hipótesis? ¿qué aprendimos?)_\n",
    ]
    with open(BITACORA, "a", encoding="utf-8") as f:
        f.write("\n".join(entrada))
    print(f"Entrada agregada a {BITACORA}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("uso: python experimentos/correr_experimento.py experimentos/expN.json")
    main(sys.argv[1])
