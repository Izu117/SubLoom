[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$FilePath,
    [ValidateSet("auto", "ja", "ko", "zh", "en")]
    [string]$SourceLang = "auto",
    [ValidateSet("en", "vi", "es", "fr", "de", "pt", "id", "th", "ja", "ko", "zh")]
    [string]$TargetLang = "en",
    [ValidateSet("auto", "gtx-low", "gtx-8gb", "rtx-mid", "rtx-high")]
    [string]$Profile = "auto",
    [string]$Pronouns = "",
    [switch]$Fast,
    [switch]$Bilingual,
    [switch]$Mux
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$VenvPy = Join-Path $Root "Engine\venv\Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    Write-Host "[ERROR] Virtual environment not found. Double-click Install.bat (or run setup.ps1) first!" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path -LiteralPath $FilePath)) {
    Write-Host "[ERROR] File not found: $FilePath" -ForegroundColor Red
    exit 1
}

$Resolved = (Resolve-Path -LiteralPath $FilePath).Path
$Ext = [System.IO.Path]::GetExtension($Resolved).ToLowerInvariant()
$AllowedExts = @(".mp4", ".mkv", ".mov", ".avi", ".wmv", ".ts", ".webm", ".srt", ".vtt", ".ass", ".ssa")
if ($Ext -notin $AllowedExts) {
    Write-Host "[WARN] Unsupported extension '$Ext'. Supported: $($AllowedExts -join ', ')" -ForegroundColor Yellow
}

$ArgsList = @(
    "-X", "utf8", "-m", "Engine.pipeline",
    "--input", $Resolved,
    "--source-lang", $SourceLang,
    "--target-lang", $TargetLang,
    "--profile", $Profile
)
if ($Pronouns) { $ArgsList += @("--pronouns", $Pronouns) }
if ($Fast) { $ArgsList += "--no-demucs" }
if ($Bilingual) { $ArgsList += "--bilingual" }
if ($Mux) { $ArgsList += "--mux" }

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  SubLoom Offline Pipeline" -ForegroundColor Cyan
Write-Host "  Input  : $Resolved" -ForegroundColor White
Write-Host "  Lang   : $SourceLang -> $TargetLang | Profile: $Profile" -ForegroundColor White
Write-Host "==========================================================" -ForegroundColor Cyan

Push-Location $Root
try {
    & $VenvPy @ArgsList
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
