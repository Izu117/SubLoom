#Requires -Version 7.0
[CmdletBinding()]
param(
    [string]$Version,
    [string]$OutDir
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
if (-not $Version) {
    $versionSource = Get-Content -LiteralPath (Join-Path $root 'Engine/__init__.py') -Raw
    if ($versionSource -notmatch '(?m)^__version__\s*=\s*"([^"]+)"') {
        throw 'Could not read __version__ from Engine/__init__.py.'
    }
    $Version = $Matches[1]
}
if ($Version -notmatch '^v?(\d+\.\d+\.\d+(?:[-+][0-9A-Za-z]+(?:[.\-+][0-9A-Za-z]+)*)?)$') {
    throw 'Version must be a release number such as 1.2.3 or v1.2.3.'
}
$Version = $Matches[1]
if (-not $OutDir) { $OutDir = Join-Path $root 'dist' }

# Only ship runtime files, the extension, and source needed to rebuild the tray.
$paths = @(
    'Install.bat', 'setup.ps1', 'Live-Sub.bat', 'Live-Sub.ps1',
    'Translate-Sub.bat', 'Translate-Sub.ps1', 'Translate-Sub-Picker.ps1',
    'requirements.txt', 'requirements-rtx.txt', 'README.md', 'LICENSE', 'docs/logo.png',
    'tray/Build-SubLoomTray.ps1', 'tray/SubLoomTray.cs', 'tray/SubLoom.ico',
    'Engine/__init__.py', 'Engine/asr.py', 'Engine/asr_guards.py', 'Engine/audio.py',
    'Engine/config.py', 'Engine/downloader.py', 'Engine/hardware.py', 'Engine/live_draft.py',
    'Engine/live_server.py', 'Engine/live_translator.py', 'Engine/live_vad.py', 'Engine/llm.py',
    'Engine/offline_jobs.py', 'Engine/pipeline.py', 'Engine/srt_utils.py', 'Engine/translate.py',
    'Engine/web/app.css', 'Engine/web/app.js', 'Engine/web/index.html',
    'Extension/manifest.json', 'Extension/background.js', 'Extension/content.js',
    'Extension/offscreen.html', 'Extension/offscreen.js', 'Extension/pcm-worklet.js',
    'Extension/popup.css', 'Extension/popup.html', 'Extension/popup.js', 'Extension/srt_export.js',
    'Extension/icons/icon128.png', 'Extension/icons/icon16.png', 'Extension/icons/icon48.png'
)
foreach ($path in $paths) {
    if (-not (Test-Path -LiteralPath (Join-Path $root $path) -PathType Leaf)) {
        throw "Missing runtime file: $path"
    }
}

function Set-DeterministicTrayMetadata([string]$Path) {
    # The .NET Framework compiler emits a build timestamp and a random module ID.
    $bytes = [IO.File]::ReadAllBytes($Path)
    $reader = [System.Reflection.PortableExecutable.PEReader]::new([IO.MemoryStream]::new($bytes))
    try {
        $metadata = [System.Reflection.Metadata.PEReaderExtensions]::GetMetadataReader($reader)
        $guidHeap = [System.Reflection.Metadata.Ecma335.MetadataReaderExtensions]::GetHeapMetadataOffset(
            $metadata, [System.Reflection.Metadata.Ecma335.HeapIndex]::Guid
        )
        $guidIndex = [System.Reflection.Metadata.Ecma335.MetadataTokens]::GetHeapOffset(
            $metadata.GetModuleDefinition().Mvid
        )
        $mvidOffset = $reader.PEHeaders.MetadataStartOffset + $guidHeap + ($guidIndex - 1) * 16
        [Array]::Clear($bytes, $reader.PEHeaders.CoffHeaderStartOffset + 4, 4)
        [Array]::Clear($bytes, $mvidOffset, 16)
        $sha = [Security.Cryptography.SHA256]::Create()
        try { $digest = $sha.ComputeHash($bytes) } finally { $sha.Dispose() }
        [Array]::Copy($digest, 0, $bytes, $mvidOffset, 16)
    } finally {
        $reader.Dispose()
    }
    [IO.File]::WriteAllBytes($Path, $bytes)
}

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
Add-Type -AssemblyName System.Reflection.Metadata
$outFolder = New-Item -ItemType Directory -Path $OutDir -Force
$output = Join-Path $outFolder.FullName "SubLoom-v$Version-Windows.zip"
$stage = Join-Path $outFolder.FullName ('.SubLoom-' + [guid]::NewGuid().ToString('N'))
$temporary = Join-Path $stage 'release.zip'
$trayName = 'SubLoomTray.exe'
$trayPath = Join-Path $stage $trayName
$entryTime = [DateTimeOffset]::new(2000, 1, 1, 0, 0, 0, [TimeSpan]::Zero)
New-Item -ItemType Directory -Path $stage | Out-Null
try {
    & (Join-Path $root 'tray/Build-SubLoomTray.ps1') -OutputPath $trayPath
    Set-DeterministicTrayMetadata $trayPath
    $paths += $trayName
    [Array]::Sort($paths, [StringComparer]::Ordinal)

    $zip = [IO.Compression.ZipFile]::Open($temporary, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($path in $paths) {
            $source = if ($path -eq $trayName) { $trayPath } else { Join-Path $root $path }
            $entry = $zip.CreateEntry($path, [IO.Compression.CompressionLevel]::Optimal)
            $entry.LastWriteTime = $entryTime
            $sourceStream = [IO.File]::OpenRead($source)
            try {
                $entryStream = $entry.Open()
                try { $sourceStream.CopyTo($entryStream) } finally { $entryStream.Dispose() }
            } finally {
                $sourceStream.Dispose()
            }
        }
    } finally {
        $zip.Dispose()
    }
    Move-Item -LiteralPath $temporary -Destination $output -Force
} finally {
    if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary -Force }
    if (Test-Path -LiteralPath $trayPath) { Remove-Item -LiteralPath $trayPath -Force }
    Remove-Item -LiteralPath $stage
}
$size = (Get-Item -LiteralPath $output).Length
$checksum = (Get-FileHash -LiteralPath $output -Algorithm SHA256).Hash
Write-Host "Packaged $([IO.Path]::GetFileName($output)) ($($paths.Count) files, $size bytes)" -ForegroundColor Green
Write-Host "SHA-256: $checksum"
