# Corrida nocturna en UNA laptop (la del coordinador). Hace sola, en orden:
#   1) calibra la CNN (la más ligera dura >= 75 s) y ajusta medicion/referencia.json
#   2) T_base: 3 repeticiones sin el sistema, con los límites de un nodo
#   3) T_distribuido con 1 nodo: 3 repeticiones por el sistema
#   4) reporte preliminar en docs/reporte_medicion.md
# Uso (en PowerShell, dentro de la carpeta del proyecto):   .\medicion\noche.ps1
# Todo queda también en medicion\resultados\noche.log
$inicio = Get-Date
Start-Transcript -Path "medicion\resultados\noche.log" -Append
Write-Host "== $(Get-Date -Format T) Levantando coordinador y 1 nodo"
docker compose -f compose.coordinador.yml up -d
docker compose -f compose.nodo.yml up -d --scale nodo=1
Write-Host "== $(Get-Date -Format T) 1) Calibrando CNN"
docker compose -f compose.nodo.yml run --rm base python medicion/base.py --datos /datos --calibrar 75
Write-Host "== $(Get-Date -Format T) 2) T_base (3 repeticiones)"
docker compose -f compose.nodo.yml run --rm base
Write-Host "== $(Get-Date -Format T) 3) T_distribuido con 1 nodo (3 repeticiones)"
docker compose -f compose.coordinador.yml run --rm herramientas python medicion/medir.py --nodos 1 --repeticiones 3
Write-Host "== $(Get-Date -Format T) 4) Reporte preliminar"
docker compose -f compose.coordinador.yml run --rm herramientas python medicion/medir.py --reporte
Write-Host "== $(Get-Date -Format T) 5) Guardando logs como evidencia"
docker compose -f compose.coordinador.yml logs --no-color coordinador | Out-File -Encoding utf8 "medicion\resultados\log_coordinador_noche.txt"
docker compose -f compose.nodo.yml logs --no-color | Out-File -Encoding utf8 "medicion\resultados\log_nodos_noche.txt"
docker compose -f compose.coordinador.yml run --rm herramientas python -m cliente.cliente estado | Out-File -Encoding utf8 "medicion\resultados\estado_final_noche.txt"
Write-Host "== Terminado en $([int]((Get-Date) - $inicio).TotalMinutes) minutos"
Stop-Transcript
