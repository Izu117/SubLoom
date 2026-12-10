[CmdletBinding()]
param(
    [ValidateSet("auto", "lite", "gtx-low", "gtx-8gb", "rtx-mid", "rtx-high")]
    [string]$Profile = "auto",
    [switch]$Lite,
    [switch]$LiveOnly,
    [switch]$SkipModelDownload
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$VenvDir = Join-Path $Root "Engine\venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
$PortableUvDir = Join-Path $Root "Engine\vendor\uv"
$PortableUvExe = Join-Path $PortableUvDir "uv.exe"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Root "Engine\vendor\python"
$env:UV_CACHE_DIR = Join-Path $Root "Cache\uv"
$env:UV_LINK_MODE = "copy"
$env:PYTHONNOUSERSITE = "1"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  SubLoom Setup (JA / KO / ZH / EN -> 11 Global Languages)" -ForegroundColor Cyan
Write-Host "  Live Subtitles for NVIDIA GPUs and No-GPU Laptops" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Detect GPU via nvidia-smi
$GpuName = "No NVIDIA GPU detected (CPU fallback)"
$GpuVramMb = 0
$GpuSm = 0
$AutoProfile = "lite"

$nvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
    try {
        $raw = & $nvidiaSmi.Source --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits 2>$null
        if ($raw) {
            $firstLine = ($raw | Select-Object -First 1).Trim()
            $parts = $firstLine -split ","
            if ($parts.Count -ge 2) {
                $GpuName = $parts[0].Trim()
                $GpuVramMb = [int][double]($parts[1].Trim())
                if ($parts.Count -ge 3 -and $parts[2].Trim() -match "^(\d+)\.(\d+)$") {
                    $GpuSm = ([int]$Matches[1]) * 10 + ([int]$Matches[2])
                }
            }
        }
    } catch {}
}

$isGtx = ($GpuSm -gt 0 -and $GpuSm -lt 75) -or ($GpuName -match "(?i)\bGTX\b")
$isRtx = ($GpuName -match "(?i)\bRTX\b") -or ($GpuSm -ge 80)
if ($GpuVramMb -eq 0) {
    $AutoProfile = "lite"
} elseif ($isRtx -and (-not $isGtx)) {
    if ($GpuVramMb -ge 14848) {
        $AutoProfile = "rtx-high"
    } elseif ($GpuVramMb -ge 7680) {
        $AutoProfile = "rtx-mid"
    } else {
        $AutoProfile = "gtx-low"
    }
} else {
    if ($GpuVramMb -ge 7680) { $AutoProfile = "gtx-8gb" } else { $AutoProfile = "gtx-low" }
}

Write-Host "Detected GPU : $GpuName ($GpuVramMb MiB, sm_$GpuSm)" -ForegroundColor Yellow
Write-Host "Recommended  : $AutoProfile" -ForegroundColor Green
Write-Host ""

$ChosenProfile = $Profile
if ($Lite) {
    $ChosenProfile = "lite"
} elseif (-not $PSBoundParameters.ContainsKey("Profile")) {
    Write-Host "Choose your hardware profile:"
    Write-Host "  [0] lite     - No-GPU Laptop -> CPU Whisper int8 + Free Google Translate (0 VRAM, ~500 MB ASR model)"
    Write-Host "  [1] Auto-detect (Recommended: $AutoProfile)"
    Write-Host "  [2] gtx-low  - GTX 4-6 GB  (GTX 1050 Ti / 1060 / 1650 / 1660) -> Whisper int8 + Vulkan Qwen2.5-3B"
    Write-Host "  [3] gtx-8gb  - GTX 8-11 GB (GTX 1070 / 1080 / 1080 Ti)        -> Whisper int8 + Vulkan Qwen2.5-7B"
    Write-Host "  [4] rtx-mid  - RTX 8-12 GB (RTX 2060 / 3060 / 3070 / 4060 / 4070) -> Qwen3-ASR + CUDA HY-MT/7B"
    Write-Host "  [5] rtx-high - RTX 16+ GB  (RTX 4080 / 4090 / 5070 Ti / 5080 / 5090) -> Qwen3-ASR bf16 + CUDA 7B/14B"
    $pick = Read-Host "Select 0-5 [default 1]"
    switch ($pick.Trim()) {
        "0" { $ChosenProfile = "lite" }
        "2" { $ChosenProfile = "gtx-low" }
        "3" { $ChosenProfile = "gtx-8gb" }
        "4" { $ChosenProfile = "rtx-mid" }
        "5" { $ChosenProfile = "rtx-high" }
        default { $ChosenProfile = $AutoProfile }
    }
} elseif ($ChosenProfile -eq "auto") {
    $ChosenProfile = $AutoProfile
}

Write-Host "Active profile: $ChosenProfile" -ForegroundColor Cyan
Write-Host ""

# 2. Bootstrap a checksum-verified uv inside the project.
function Get-Sha256Hex([string]$FilePath) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $stream = [System.IO.File]::OpenRead($FilePath)
    try {
        return ([System.BitConverter]::ToString($sha.ComputeHash($stream)) -replace '-', '').ToLowerInvariant()
    } finally {
        $stream.Dispose()
        $sha.Dispose()
    }
}

function Ensure-PortableUv {
    if (Test-Path -LiteralPath $PortableUvExe -PathType Leaf) { return $PortableUvExe }

    $version = "0.13.13"
    $url = "https://github.com/astral-sh/uv/releases/download/$version/uv-x86_64-pc-windows-msvc.zip"
    $checksum = "b656d0fee47bfac6d2656743c74131b248aaadcfa7359fa0b0c05b07d8ed576a"
    $downloadDir = Join-Path $Root "Cache\downloads"
    $zip = Join-Path $downloadDir "uv-$version-win64.zip"
    $stage = Join-Path $downloadDir "uv-$version-win64"
    New-Item -ItemType Directory -Path $downloadDir, $PortableUvDir -Force | Out-Null
    if (-not (Test-Path -LiteralPath $zip -PathType Leaf) -or (Get-Sha256Hex $zip) -ne $checksum) {
        Write-Host "[setup] Downloading portable uv $version..." -ForegroundColor Cyan
        $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
        if ($curl) {
            & $curl.Source -fLsS --retry 2 --connect-timeout 10 --max-time 120 -o $zip $url
            if ($LASTEXITCODE -ne 0) { throw "Could not download portable uv." }
        } else {
            [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
            Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing -TimeoutSec 120
        }
    }
    if ((Get-Sha256Hex $zip) -ne $checksum) {
        Remove-Item -LiteralPath $zip -Force
        throw "SHA-256 mismatch for the portable uv archive."
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
    [System.IO.Compression.ZipFile]::ExtractToDirectory($zip, $stage)
    $binary = Get-ChildItem -LiteralPath $stage -Filter uv.exe -File -Recurse | Select-Object -First 1
    if (-not $binary) { throw "Portable uv.exe is missing from the archive." }
    Copy-Item -LiteralPath $binary.FullName -Destination $PortableUvExe -Force
    return $PortableUvExe
}

$uvExe = $null
try {
    $uvExe = Ensure-PortableUv
} catch {
    Write-Warning "$($_.Exception.Message) Trying system uv or Python 3.11."
}
$systemUv = (Get-Command uv.exe -ErrorAction SilentlyContinue).Source
if (-not $systemUv) {
    $userUv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (Test-Path -LiteralPath $userUv -PathType Leaf) { $systemUv = $userUv }
}
if (-not $uvExe) { $uvExe = $systemUv }

# 3. Create an isolated Python 3.11 environment (uv provisions Python as needed).
if (-not (Test-Path -LiteralPath $VenvPy -PathType Leaf)) {
    Write-Host "[setup] Creating Python 3.11 virtual environment in Engine\venv..." -ForegroundColor Cyan
    $venvCode = 1
    if ($uvExe) {
        $uvVenvArgs = @("--no-config", "venv", "--python", "3.11")
        if ($uvExe -eq $PortableUvExe) { $uvVenvArgs += "--managed-python" }
        & $uvExe @uvVenvArgs $VenvDir
        $venvCode = $LASTEXITCODE
        if ($venvCode -ne 0 -and $systemUv -and $systemUv -ne $uvExe) {
            & $systemUv --no-config venv --python 3.11 $VenvDir
            $venvCode = $LASTEXITCODE
            if ($venvCode -eq 0) { $uvExe = $systemUv }
        }
    }
    if ($venvCode -ne 0) {
        $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
        $systemPython = Get-Command python.exe -ErrorAction SilentlyContinue
        if ($launcher) {
            & $launcher.Source -3.11 -m venv $VenvDir
            $venvCode = $LASTEXITCODE
        }
        if ($venvCode -ne 0 -and $systemPython) {
            $pythonVersion = & $systemPython.Source --version
            if ($LASTEXITCODE -eq 0 -and $pythonVersion -match '^Python 3\.11\.') {
                & $systemPython.Source -m venv $VenvDir
                $venvCode = $LASTEXITCODE
            }
        }
        if ($venvCode -ne 0) { throw "Could not create the Python 3.11 environment. Connect to the internet and run Install.bat again." }
        $uvExe = $null
    }
}

if (-not $uvExe) {
    & $VenvPy -m ensurepip --upgrade
    if ($LASTEXITCODE -ne 0) { throw "Could not provision pip in the virtual environment." }
}

function Install-PythonPackages([string[]]$Packages, [string]$FailureMessage) {
    if ($uvExe) {
        & $uvExe --no-config pip install --python $VenvPy @Packages
    } else {
        & $VenvPy -m pip install @Packages
    }
    if ($LASTEXITCODE -ne 0) { throw $FailureMessage }
}

# 4. Install matched PyTorch wheel (CPU fallback; cu124 keeps GTX 10xx sm_61; cu128 required for RTX 50xx sm_120)
$TorchIndex = if ($ChosenProfile -eq "lite" -or $GpuVramMb -eq 0) {
    "https://download.pytorch.org/whl/cpu"
} elseif ($GpuSm -gt 0 -and $GpuSm -lt 75) {
    "https://download.pytorch.org/whl/cu124"
} elseif ($GpuSm -ge 120 -or $ChosenProfile -eq "rtx-high") {
    "https://download.pytorch.org/whl/cu128"
} else {
    "https://download.pytorch.org/whl/cu124"
}
Write-Host "[setup] Installing PyTorch ($TorchIndex)..." -ForegroundColor Cyan
$TorchArgs = @("torch", "torchaudio", "--index-url", $TorchIndex)
$torchTag = ($TorchIndex -split '/')[-1]
$installedTorch = & $VenvPy -c "import importlib.metadata as m; print(next((d.version for d in m.distributions(name='torch')), ''))"
if ($installedTorch -match '\+(cpu|cu\d+)$' -and $Matches[1] -ne $torchTag) {
    $TorchArgs += "--force-reinstall"
}
Install-PythonPackages $TorchArgs "PyTorch installation failed."

# 5. Install core runtime dependencies from requirements.txt
$CoreReq = Join-Path $Root "requirements.txt"
$RtxReq = Join-Path $Root "requirements-rtx.txt"
Write-Host "[setup] Installing core Python dependencies..." -ForegroundColor Cyan
Install-PythonPackages @("-r", $CoreReq) "Core dependency installation failed."

# Install Qwen3-ASR stack for RTX profiles
if ($ChosenProfile -eq "rtx-mid" -or $ChosenProfile -eq "rtx-high") {
    Write-Host "[setup] Installing Qwen3-ASR dependencies for RTX profile..." -ForegroundColor Cyan
    Install-PythonPackages @("-r", $RtxReq) "Qwen3-ASR dependency installation failed."
}

# 6. Download matched ffmpeg, llama-server (Vulkan for GTX / CUDA for RTX / CPU fallback), and models
$DlArgs = @("-X", "utf8", "-m", "Engine.downloader", "--profile", $ChosenProfile)
if ($LiveOnly) { $DlArgs += "--live-only" }
if ($SkipModelDownload) { $DlArgs += "--skip-models" }

$CheckArgs = @("-X", "utf8", "-m", "Engine.config", "--check", "--profile", $ChosenProfile)
if ($LiveOnly) { $CheckArgs += "--live-only" }
if ($SkipModelDownload) { $CheckArgs += "--skip-models" }
if ($ChosenProfile -eq "lite") {
    $DlArgs += "--no-llm"
    $CheckArgs += "--no-llm"
}

Write-Host "[setup] Downloading binaries and models for profile '$ChosenProfile'..." -ForegroundColor Cyan
Push-Location $Root
try {
    & $VenvPy @DlArgs
    if ($LASTEXITCODE -ne 0) { throw "Asset download failed." }

    Write-Host ""
    Write-Host "[setup] Running environment self-check..." -ForegroundColor Cyan
    & $VenvPy @CheckArgs
    $CheckCode = $LASTEXITCODE
} finally {
    Pop-Location
}

try {
    & (Join-Path $Root "tray\Build-SubLoomTray.ps1")
} catch {
    Write-Warning "Tray build could not run. The release ZIP includes SubLoomTray.exe. $($_.Exception.Message)"
}

Write-Host ""
if ($CheckCode -eq 0) {
    Write-Host "Setup complete! Next steps:" -ForegroundColor Green
    Write-Host "  1. Double-click SubLoomTray.exe to start the live server and open its Web Console from the tray."
    Write-Host "  2. In Chrome/Edge, open chrome://extensions -> Enable Developer Mode -> Load unpacked -> select the 'Extension' folder."
    if ($ChosenProfile -ne "lite") {
        Write-Host "  3. Drop files into the Web Console or onto Translate-Sub.bat for offline SRT generation."
    }
} else {
    Write-Host "Setup finished with warnings (exit code $CheckCode). Review output above." -ForegroundColor Yellow
}
exit $CheckCode
