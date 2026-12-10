[CmdletBinding()]
param(
    [ValidateSet("auto", "lite", "gtx-low", "gtx-8gb", "rtx-mid", "rtx-high")]
    [string]$Profile = "auto",
    [int]$Port = 8766,
    [string]$Asr = "",
    [string]$Llm = "",
    [int]$GpuLayers = -1,
    [ValidateSet("auto", "local", "google", "openai")]
    [string]$Translator = "auto",
    [string]$LlmUrl = "",
    [string]$LlmModel = ""
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$VenvPy = Join-Path $Root "Engine\venv\Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    Write-Host "[ERROR] Virtual environment not found. Double-click Install.bat (or run setup.ps1) first!" -ForegroundColor Red
    exit 1
}

$ArgsList = @("-X", "utf8", "-m", "Engine.live_server", "--port", "$Port", "--profile", $Profile, "--translator", $Translator)
if ($Asr) { $ArgsList += @("--asr", $Asr) }
if ($Llm) { $ArgsList += @("--llm", $Llm) }
if ($LlmUrl) { $ArgsList += @("--llm-url", $LlmUrl) }
if ($LlmModel) { $ArgsList += @("--llm-model", $LlmModel) }
if ($GpuLayers -ge 0) { $ArgsList += @("--gpu-layers", "$GpuLayers") }

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  SubLoom Live Server & Web UI (http://127.0.0.1:$Port)" -ForegroundColor Cyan
Write-Host "  Profile: $Profile | Press Ctrl+C to stop" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

Push-Location $Root
try {
    & $VenvPy @ArgsList
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
