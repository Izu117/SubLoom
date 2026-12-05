[CmdletBinding()]
param(
    [ValidateSet("auto", "gtx-low", "gtx-8gb", "rtx-mid", "rtx-high")]
    [string]$Profile = "auto",
    [int]$Port = 8766,
    [string]$Asr = "",
    [string]$Llm = ""
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$VenvPy = Join-Path $Root "Engine\venv\Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    Write-Host "[ERROR] Virtual environment not found. Run setup.ps1 first!" -ForegroundColor Red
    exit 1
}

$ArgsList = @("-X", "utf8", "-m", "Engine.live_server", "--port", "$Port", "--profile", $Profile)
if ($Asr) { $ArgsList += @("--asr", $Asr) }
if ($Llm) { $ArgsList += @("--llm", $Llm) }

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Subtitles-Open Live Server (127.0.0.1:$Port)" -ForegroundColor Cyan
Write-Host "  Profile: $Profile | Press Ctrl+C to stop" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

Push-Location $Root
try {
    & $VenvPy @ArgsList
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
