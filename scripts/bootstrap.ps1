<#
.SYNOPSIS
  LayerLab one-click Windows bootstrap and launcher (FR-M00-03).
  Verifies Node/pnpm/uv/Python 3.12, installs dependencies, syncs OpenAPI, and starts API + Web UI.
#>
param(
    [switch]$InstallOnly
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "==> LayerLab Bootstrap (Windows)" -ForegroundColor Cyan

if (-not (Get-Command node -ErrorAction SilentlyContinue)) { throw "Node.js is required." }
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw "uv is required." }
if (-not (Get-Command pnpm -ErrorAction SilentlyContinue)) {
    Write-Host "Installing pnpm..." -ForegroundColor Yellow
    npm install -g pnpm
}

Write-Host "==> Ensuring Python 3.12 via uv..." -ForegroundColor Cyan
uv python install 3.12
uv sync --project apps/api

Write-Host "==> Installing JS workspace dependencies..." -ForegroundColor Cyan
pnpm install

Write-Host "==> Building shared protocol & shape engine..." -ForegroundColor Cyan
pnpm --filter @layerlab/protocol build
pnpm --filter @layerlab/shape-engine build
node scripts/gen-protocol.mjs

Write-Host "==> Diagnostics check:" -ForegroundColor Green
uv run --project apps/api python -c "import json; from layerlab_api.diagnostics import collect_diagnostics; print(json.dumps(collect_diagnostics(), indent=2))"

if ($InstallOnly) {
    Write-Host "Bootstrap complete (-InstallOnly)." -ForegroundColor Green
    exit 0
}

Write-Host "==> Launching LayerLab API (http://127.0.0.1:8420) and Web Studio (http://127.0.0.1:5173)..." -ForegroundColor Green
$apiProc = Start-Process -FilePath "uv" -ArgumentList "run","--project","apps/api","uvicorn","layerlab_api.main:app","--port","8420" -PassThru -NoNewWindow
try {
    pnpm --filter @layerlab/web dev
} finally {
    if ($apiProc -and -not $apiProc.HasExited) {
        Stop-Process -Id $apiProc.Id -Force
    }
}
