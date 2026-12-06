Add-Type -AssemblyName System.Windows.Forms
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot

$dialog = New-Object System.Windows.Forms.OpenFileDialog
$dialog.Title = "Select a video or subtitle file to translate (JA / KO / ZH / EN -> EN / VI)"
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
Write-Host "  [1] English (en) [default]"
Write-Host "  [2] Vietnamese (vi)"
$tgtPick = Read-Host "Choose 1-2 [1]"
$tgtLang = if ($tgtPick.Trim() -eq "2") { "vi" } else { "en" }

$fastMode = $false
if (-not $isSub) {
    $demucsPick = Read-Host "Skip Demucs vocal isolation for faster run? (y/N)"
    $fastMode = $demucsPick.Trim().ToLowerInvariant() -eq "y"
}

$pronouns = Read-Host "Optional style/tone hint (press Enter to skip)"

$params = @{
    FilePath   = $selectedFile
    SourceLang = $srcLang
    TargetLang = $tgtLang
}
if ($pronouns.Trim()) { $params["Pronouns"] = $pronouns.Trim() }
if ($fastMode) { $params["Fast"] = $true }

& (Join-Path $Root "Translate-Sub.ps1") @params
exit $LASTEXITCODE
