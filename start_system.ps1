$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$RedisDir = "D:\Redis-x64-3.0.504"
$RedisExe = Join-Path $RedisDir "redis-server.exe"
$RedisConfig = Join-Path $Root "redis-dev.conf"
$FrontendDir = Join-Path $Root "frontend"
$LogsDir = Join-Path $Root "logs"

function Quote-PSLiteral([string]$Value) {
    return "'" + ($Value -replace "'", "''") + "'"
}

function Start-ServiceWindow {
    param(
        [string]$Title,
        [string]$WorkingDirectory,
        [string]$Command
    )

    $quotedDir = Quote-PSLiteral $WorkingDirectory
    $quotedTitle = Quote-PSLiteral $Title
    $script = "`$Host.UI.RawUI.WindowTitle = $quotedTitle; Set-Location -LiteralPath $quotedDir; $Command"

    Start-Process powershell.exe -ArgumentList @(
        "-NoExit",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        $script
    )
}

if (-not (Test-Path $RedisExe)) {
    Write-Host "Redis executable not found: $RedisExe" -ForegroundColor Red
    Write-Host "Please edit start_system.ps1 and set `$RedisDir to your Redis directory."
    Read-Host "Press Enter to exit"
    exit 1
}

if (-not (Test-Path $RedisConfig)) {
    Write-Host "Redis config not found: $RedisConfig" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

if (-not (Test-Path $FrontendDir)) {
    Write-Host "Frontend directory not found: $FrontendDir" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null

Write-Host "Starting WatermarkSystem..." -ForegroundColor Cyan
Write-Host "Project root: $Root"
Write-Host "Logs: $LogsDir"

Start-ServiceWindow -Title "WatermarkSystem - Redis" -WorkingDirectory $RedisDir -Command ".\redis-server.exe $(Quote-PSLiteral $RedisConfig) 2>&1 | Tee-Object -FilePath $(Quote-PSLiteral (Join-Path $LogsDir 'redis.log')) -Append"
Start-Sleep -Seconds 1

Start-ServiceWindow -Title "WatermarkSystem - FastAPI Backend" -WorkingDirectory $Root -Command "python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000 2>&1 | Tee-Object -FilePath $(Quote-PSLiteral (Join-Path $LogsDir 'backend.log')) -Append"
Start-Sleep -Seconds 1

Start-ServiceWindow -Title "WatermarkSystem - Celery Worker" -WorkingDirectory $Root -Command "celery -A backend.app.celery_app.celery_app worker --loglevel=info --pool=solo 2>&1 | Tee-Object -FilePath $(Quote-PSLiteral (Join-Path $LogsDir 'celery.log')) -Append"
Start-Sleep -Seconds 1

Start-ServiceWindow -Title "WatermarkSystem - React Frontend" -WorkingDirectory $FrontendDir -Command "npm run dev -- --host 127.0.0.1 2>&1 | Tee-Object -FilePath $(Quote-PSLiteral (Join-Path $LogsDir 'frontend.log')) -Append"

Write-Host ""
Write-Host "All services are starting in separate PowerShell windows." -ForegroundColor Green
Write-Host "Frontend: http://127.0.0.1:5173"
Write-Host "Backend:  http://127.0.0.1:8000"
Write-Host ""
Write-Host "Close the service windows to stop the system."
Read-Host "Press Enter to close this launcher window"
