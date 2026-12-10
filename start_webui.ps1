# start_webui.ps1
$ErrorActionPreference = "Stop"

Set-Location -Path $PSScriptRoot
$HostAddress = if ($env:PROJECT_ERO_HOST) { $env:PROJECT_ERO_HOST } else { "127.0.0.1" }
$Port = if ($env:PROJECT_ERO_PORT) { $env:PROJECT_ERO_PORT } else { "8000" }

Write-Host "Starting Project Ero — Atelier Backend Server..." -ForegroundColor Cyan
Write-Host "Server will be available at http://$HostAddress`:$Port" -ForegroundColor Green

python -m uvicorn webui.app:app --host $HostAddress --port $Port
