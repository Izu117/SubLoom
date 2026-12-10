[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$dist = Join-Path $root 'dist'
& (Join-Path $root 'tray\Build-SubLoomTray.ps1')

# Only ship runtime files, the extension, and source needed to rebuild the tray.
$paths = @(
    'Install.bat', 'setup.ps1', 'Live-Sub.bat', 'Live-Sub.ps1',
    'Translate-Sub.bat', 'Translate-Sub.ps1', 'Translate-Sub-Picker.ps1',
    'SubLoomTray.exe', 'requirements.txt', 'requirements-rtx.txt', 'README.md', 'LICENSE',
    'docs/logo.png', 'docs/demo-live.gif', 'docs/preview-live.png',
    'tray/Build-SubLoomTray.ps1', 'tray/SubLoomTray.cs', 'tray/SubLoom.ico',
    'Extension/manifest.json'
)
$runtimeFiles = @{
    'Engine' = @('.py')
    'Engine/web' = @('.html', '.css', '.js')
    'Extension' = @('.html', '.css', '.js')
    'Extension/icons' = @('.png')
}
foreach ($directory in ($runtimeFiles.Keys | Sort-Object)) {
    foreach ($file in (Get-ChildItem -LiteralPath (Join-Path $root $directory) -File)) {
        if ($file.Extension -in $runtimeFiles[$directory]) { $paths += "$directory/$($file.Name)" }
    }
}

New-Item -ItemType Directory -Path $dist -Force | Out-Null
$output = Join-Path $dist 'SubLoom-v1.3.0-Windows.zip'
$temporary = Join-Path $dist ('.SubLoom-' + [guid]::NewGuid().ToString('N') + '.zip')
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
try {
    $zip = [IO.Compression.ZipFile]::Open($temporary, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($path in $paths) {
            [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $zip, (Join-Path $root $path), $path, [IO.Compression.CompressionLevel]::Optimal
            ) | Out-Null
        }
    } finally {
        $zip.Dispose()
    }
    Move-Item -LiteralPath $temporary -Destination $output -Force
} finally {
    if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary -Force }
}
Write-Host "Packaged dist\SubLoom-v1.3.0-Windows.zip ($($paths.Count) files)" -ForegroundColor Green
