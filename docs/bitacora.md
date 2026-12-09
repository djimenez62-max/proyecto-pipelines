# Bitácora de experimentos

**Equipo:** Daniel Jimenez Ortega · Luis Fabian Hernandez Herrera · Edwin Alejandro González Venegas · América Fernanda Suárez Vázquez

Todos los trabajos se enviaron **por el sistema distribuido**:

```
docker compose -f compose.coordinador.yml run --rm herramientas python experimentos/correr_experimento.py experimentos/exp1.json
```

El script agrega una entrada con el ID, los job_id, el modelo y los datos, la configuración y
los resultados (validación, prueba, tiempo y nodo). La **conclusión** la escribe el equipo.

## REF — Conjunto de referencia (34 trabajos)

- **ID:** REF · job_id: ver `medicion/resultados/base.json` (los mismos en todas las mediciones)
- **Hipótesis:** _(escribir; p. ej. qué modelo esperan que gane y por qué)_
- **Modelo y datos:** 8 lineales + 18 MLP + 8 CNN · nuScenes v1.0-mini · partición por escena
  6/2/2 · objetivo: puntos de lidar (lineal y MLP), clase agrupada vehículo/peatón/otros (CNN)
- **Configuración:** `medicion/referencia.json` · semilla 42
- **Resultados:** ver `docs/reporte_medicion.md` (mejor configuración de cada modelo y tiempos)
- **Conclusión:** _(escribir)_
