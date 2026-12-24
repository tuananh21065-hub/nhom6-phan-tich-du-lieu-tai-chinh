# ============================================================
# FinBERT Market Intelligence (2026 Edition) - One-Click Launcher
# ============================================================

param(
    [int]$Port = 8080,
    [switch]$NoBrowser,
    [switch]$CpuOnly
)

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectDir

$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PORT = "$Port"
if ($CpuOnly) {
    $env:FINBERT_DEVICE = "cpu"
}

Write-Host ""
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  FinBERT Market Intelligence Server (2026 Edition)" -ForegroundColor Cyan
Write-Host "  Dashboard : http://127.0.0.1:$Port/" -ForegroundColor Green
Write-Host "  API Docs  : http://127.0.0.1:$Port/api/docs" -ForegroundColor Gray
Write-Host "  Press Ctrl+C to stop" -ForegroundColor Yellow
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""

if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($url)
        Start-Sleep -Seconds 3
        Start-Process $url
    } -ArgumentList "http://127.0.0.1:$Port/" | Out-Null
}

python main.py
