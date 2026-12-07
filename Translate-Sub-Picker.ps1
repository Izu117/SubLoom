Add-Type -AssemblyName System.Windows.Forms
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot

$dialog = New-Object System.Windows.Forms.OpenFileDialog
$dialog.Title = "Select a video or subtitle file to translate (JA / KO / ZH / EN -> 11 Languages)"
$dialog.Filter = "Video & Subtitles|*.mp4;*.mkv;*.mov;*.avi;*.wmv;*.ts;*.webm;*.srt;*.vtt;*.ass;*.ssa|Video Files|*.mp4;*.mkv;*.mov;*.avi;*.wmv;*.ts;*.webm|Subtitle Files|*.srt;*.vtt;*.ass;*.ssa|All Files|*.*"
$videosDir = [Environment]::GetFolderPath("MyVideos")
if ($videosDir -and (Test-Path $videosDir)) {
    $dialog.InitialDirectory = $videosDir
}

if ($dialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) {
    Write-Host "Cancelled."
    exit 0
}

$selectedFile = $dialog.FileName
$ext = [System.IO.Path]::GetExtension($selectedFile).ToLowerInvariant()
$isSub = $ext -in @(".srt", ".vtt", ".ass", ".ssa")

Write-Host ""
Write-Host "Selected file: $selectedFile" -ForegroundColor Cyan
Write-Host ""
Write-Host "Source language:"
Write-Host "  [1] Auto-detect (JA / KO / ZH / EN) [default]"
Write-Host "  [2] Japanese (ja)"
Write-Host "  [3] Korean (ko)"
Write-Host "  [4] Chinese (zh)"
Write-Host "  [5] English (en)"
$srcPick = Read-Host "Choose 1-5 [1]"
$srcLang = switch ($srcPick.Trim()) {
    "2" { "ja" }
    "3" { "ko" }
    "4" { "zh" }
    "5" { "en" }
    default { "auto" }
}

Write-Host ""
Write-Host "Target language:"
Write-Host "  [1]  English (en) [default]"
Write-Host "  [2]  Vietnamese (vi)"
Write-Host "  [3]  Spanish (es)"
Write-Host "  [4]  French (fr)"
Write-Host "  [5]  German (de)"
Write-Host "  [6]  Portuguese (pt)"
Write-Host "  [7]  Indonesian (id)"
Write-Host "  [8]  Thai (th)"
Write-Host "  [9]  Japanese (ja)"
Write-Host "  [10] Korean (ko)"
Write-Host "  [11] Chinese (zh)"
$tgtPick = Read-Host "Choose 1-11 or code (en/vi/es/fr/de/pt/id/th/ja/ko/zh) [1]"
$tgtLang = switch ($tgtPick.Trim().ToLowerInvariant()) {
    "2"  { "vi" }
    "vi" { "vi" }
    "3"  { "es" }
    "es" { "es" }
    "4"  { "fr" }
    "fr" { "fr" }
    "5"  { "de" }
    "de" { "de" }
    "6"  { "pt" }
    "pt" { "pt" }
    "7"  { "id" }
    "id" { "id" }
    "8"  { "th" }
    "th" { "th" }
    "9"  { "ja" }
    "ja" { "ja" }
    "10" { "ko" }
    "ko" { "ko" }
    "11" { "zh" }
    "zh" { "zh" }
    default { "en" }
}

$fastMode = $false
if (-not $isSub) {
    $demucsPick = Read-Host "Skip Demucs vocal isolation for faster run? (y/N)"
    $fastMode = $demucsPick.Trim().ToLowerInvariant() -eq "y"
}

$bilingualPick = Read-Host "Also export bilingual .bilingual.srt (translated + original)? (y/N)"
$bilingualMode = $bilingualPick.Trim().ToLowerInvariant() -eq "y"

$pronouns = Read-Host "Optional style/tone hint (press Enter to skip)"

$params = @{
    FilePath   = $selectedFile
    SourceLang = $srcLang
    TargetLang = $tgtLang
}
if ($pronouns.Trim()) { $params["Pronouns"] = $pronouns.Trim() }
if ($fastMode) { $params["Fast"] = $true }
if ($bilingualMode) { $params["Bilingual"] = $true }

& (Join-Path $Root "Translate-Sub.ps1") @params
exit $LASTEXITCODE
