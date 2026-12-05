[CmdletBinding()]
param(
    [ValidateSet("auto", "gtx-low", "gtx-8gb", "rtx-mid", "rtx-high")]
    [string]$Profile = "auto",
    [switch]$LiveOnly,
    [switch]$SkipModelDownload
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$VenvDir = Join-Path $Root "Engine\venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Subtitles-Open Setup (JA / KO / ZH -> EN / VI)" -ForegroundColor Cyan
Write-Host "  100% Local Offline & Live Subtitles for GTX & RTX GPUs" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Detect GPU via nvidia-smi
$GpuName = "No NVIDIA GPU detected (CPU fallback)"
$GpuVramMb = 0
$GpuSm = 0
$AutoProfile = "gtx-low"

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
if ($GpuVramMb -eq 0) {
    $AutoProfile = "gtx-low"
} elseif ($isGtx) {
    if ($GpuVramMb -ge 7800) { $AutoProfile = "gtx-8gb" } else { $AutoProfile = "gtx-low" }
} else {
    if ($GpuVramMb -ge 15000) {
        $AutoProfile = "rtx-high"
    } elseif ($GpuVramMb -ge 7500) {
        $AutoProfile = "rtx-mid"
    } else {
        $AutoProfile = "gtx-low"
    }
}

Write-Host "Detected GPU : $GpuName ($GpuVramMb MiB, sm_$GpuSm)" -ForegroundColor Yellow
Write-Host "Recommended  : $AutoProfile" -ForegroundColor Green
Write-Host ""

$ChosenProfile = $Profile
if (-not $PSBoundParameters.ContainsKey("Profile")) {
    Write-Host "Choose your hardware profile:"
    Write-Host "  [1] Auto-detect (Recommended: $AutoProfile)"
    Write-Host "  [2] gtx-low  - GTX 4-6 GB  (GTX 1050 Ti / 1060 / 1650 / 1660) -> Whisper int8 + Vulkan Qwen2.5-3B"
    Write-Host "  [3] gtx-8gb  - GTX 8-11 GB (GTX 1070 / 1080 / 1080 Ti)        -> Whisper int8 + Vulkan Qwen2.5-7B"
    Write-Host "  [4] rtx-mid  - RTX 8-12 GB (RTX 2060 / 3060 / 3070 / 4060 / 4070) -> Qwen3-ASR + CUDA HY-MT/7B"
    Write-Host "  [5] rtx-high - RTX 16+ GB  (RTX 4080 / 4090 / 5070 Ti / 5080 / 5090) -> Qwen3-ASR bf16 + CUDA 7B/14B"
    $pick = Read-Host "Select 1-5 [default 1]"
    switch ($pick.Trim()) {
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

# 2. Locate or install uv
$uvCmd = Get-Command "uv" -ErrorAction SilentlyContinue
if (-not $uvCmd) {
    $candidateUv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (Test-Path $candidateUv) {
        $uvExe = $candidateUv
    } else {
        Write-Host "[setup] Installing uv package manager..." -ForegroundColor Cyan
        powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
        if (Test-Path $candidateUv) {
            $uvExe = $candidateUv
        } else {
            $uvCmd2 = Get-Command "uv" -ErrorAction SilentlyContinue
            if (-not $uvCmd2) {
                throw "uv could not be found after install. Re-open PowerShell and re-run setup.ps1."
            }
            $uvExe = $uvCmd2.Source
        }
    }
} else {
    $uvExe = $uvCmd.Source
}

# 3. Create isolated Python 3.11 venv inside Engine/venv
if (-not (Test-Path $VenvPy)) {
    Write-Host "[setup] Creating Python 3.11 virtual environment in Engine\venv..." -ForegroundColor Cyan
    & $uvExe venv --python 3.11 $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to create virtual environment." }
}

# 4. Install matched PyTorch wheel (cu124 keeps GTX 10xx/16xx sm_61/sm_75; cu128 supports RTX 50xx sm_120)
$TorchIndex = if ($ChosenProfile -eq "rtx-high") {
    "https://download.pytorch.org/whl/cu128"
} else {
    "https://download.pytorch.org/whl/cu124"
}
Write-Host "[setup] Installing PyTorch ($TorchIndex)..." -ForegroundColor Cyan
& $uvExe pip install --python $VenvPy torch torchaudio --index-url $TorchIndex
if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed." }

# 5. Install core runtime dependencies
$CorePkgs = @(
    "faster-whisper>=1.1.0",
    "silero-vad>=5.1.2",
    "demucs>=4.0.1",
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.32.0",
    "websockets>=13.0",
    "huggingface-hub>=0.26.0",
    "numpy>=1.26.0",
    "soundfile>=0.12.1",
    "scipy>=1.13.0",
    "pytest>=8.0.0",
    "httpx>=0.27.0"
)
Write-Host "[setup] Installing core Python dependencies..." -ForegroundColor Cyan
& $uvExe pip install --python $VenvPy @CorePkgs
if ($LASTEXITCODE -ne 0) { throw "Core dependency installation failed." }

# Install Qwen3-ASR stack for RTX profiles
if ($ChosenProfile -eq "rtx-mid" -or $ChosenProfile -eq "rtx-high") {
    Write-Host "[setup] Installing Qwen3-ASR dependencies for RTX profile..." -ForegroundColor Cyan
    & $uvExe pip install --python $VenvPy "qwen-asr>=0.0.6" "transformers>=4.49.0" "accelerate>=1.0.0" "safetensors>=0.4.5"
    if ($LASTEXITCODE -ne 0) { throw "Qwen3-ASR dependency installation failed." }
}

# 6. Download matched ffmpeg, llama-server (Vulkan for GTX / CUDA for RTX), and models
$DlArgs = @("-X", "utf8", "-m", "Engine.downloader", "--profile", $ChosenProfile)
if ($LiveOnly) { $DlArgs += "--live-only" }
if ($SkipModelDownload) { $DlArgs += "--skip-models" }

Write-Host "[setup] Downloading binaries and models for profile '$ChosenProfile'..." -ForegroundColor Cyan
Push-Location $Root
try {
    & $VenvPy @DlArgs
    if ($LASTEXITCODE -ne 0) { throw "Asset download failed." }

    Write-Host ""
    Write-Host "[setup] Running environment self-check..." -ForegroundColor Cyan
    & $VenvPy -X utf8 -m Engine.config --check --profile $ChosenProfile
    $CheckCode = $LASTEXITCODE
} finally {
    Pop-Location
}

Write-Host ""
if ($CheckCode -eq 0) {
    Write-Host "Setup complete! Next steps:" -ForegroundColor Green
    Write-Host "  1. Double-click Live-Sub.bat to start the local live subtitle server (port 8766)."
    Write-Host "  2. In Chrome/Edge, open chrome://extensions -> Enable Developer Mode -> Load unpacked -> select the 'Extension' folder."
    Write-Host "  3. Or drag-and-drop any video/subtitle onto Translate-Sub.bat for offline SRT generation."
} else {
    Write-Host "Setup finished with warnings (exit code $CheckCode). Review output above." -ForegroundColor Yellow
}
exit $CheckCode
