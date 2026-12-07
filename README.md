<div align="center">

<img src="docs/logo.png" alt="SubLoom Logo" width="84" height="84" />

# SubLoom

**100% Local AI Subtitles & Real-Time Browser Overlay (JA / KO / ZH / EN → 11 Global Languages)**
*Tuned automatically for both NVIDIA GTX (Vulkan) and NVIDIA RTX (CUDA) GPUs*

[![CI](https://github.com/Izu117/SubLoom/actions/workflows/ci.yml/badge.svg)](https://github.com/Izu117/SubLoom/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Izu117/SubLoom?color=2563eb)](https://github.com/Izu117/SubLoom/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Windows](https://img.shields.io/badge/Windows-10%20%2F%2011-0078D6?logo=windows&logoColor=white)](#quick-start-windows-10--11)
[![GPU: GTX & RTX](https://img.shields.io/badge/GPU-GTX%20Vulkan%20%7C%20RTX%20CUDA-76B900?logo=nvidia&logoColor=white)](#gpu-hardware-tiers-gtx-vs-rtx)
[![Privacy: 100% Local](https://img.shields.io/badge/Privacy-100%25%20Local-16a34a)](#features)

[Demo](#live-youtube-demo) • [Features](#features) • [Benchmarks](#benchmarks--comparison) • [GPU Tiers](#gpu-hardware-tiers-gtx-vs-rtx) • [Quick Start](#quick-start-windows-10--11) • [Web Console](#3-local-web-console-http1270018766) • [Architecture](#architecture) • [Contributing](#contributing)

<br />

<img src="docs/preview-live.png" alt="SubLoom Live Browser Overlay and Extension Popup Preview" width="100%" />

*No cloud API keys, no subscriptions, no data leaves your machine.*

</div>

---

## Live YouTube Demo

<div align="center">

<img src="docs/demo-live.gif" alt="SubLoom Live YouTube Subtitle Overlay Demo (Japanese to English on RTX 5070 Ti)" width="100%" />

*Unedited 15-second real-time capture on YouTube (`JA → EN` via Tab Audio Capture: live italic drafts while speaking + finalized translation + original text + latency badge, running 100% locally on an RTX 5070 Ti with `Qwen3-ASR-0.6B` + `HY-MT1.5-7B` CUDA).*

</div>

---

## Features

- **4 Source Languages → 11 Global Target Languages:** Japanese (`ja`), Korean (`ko`), Chinese (`zh`), English (`en`), or `auto` detection → **English (`en`)**, **Vietnamese (`vi`)**, **Spanish (`es`)**, **French (`fr`)**, **German (`de`)**, **Portuguese (`pt`)**, **Indonesian (`id`)**, **Thai (`th`)**, **Japanese (`ja`)**, **Korean (`ko`)**, and **Chinese (`zh`)**.
- **Two Modes in One Repo:**
  1. **Real-Time Browser Overlay (`Extension/` + `Live-Sub.bat`):** Chrome & Edge MV3 extension capturing tab audio (`tabCapture`) + fast-path HTML5 `<track>` / YouTube CC capture (`< 0.3s`), live draft captions while speaking (`< 0.8s`), adjustable font size & vertical offset, fullscreen-safe Top-Layer Popover rendering, and automatic session transcript recording with 1-click **Export `.srt`** (target-only or bilingual) right on the popup.
  2. **Offline Video & Subtitle Pipeline (`Translate-Sub.bat`):** Generates clean `.srt` (and optional `.bilingual.srt` via `--bilingual` / `-Bilingual`) files from videos (`.mp4`, `.mkv`, `.mov`, `.avi`, `.ts`, `.webm`) or translates existing `.srt`, `.vtt`, `.ass`, `.ssa` files with contextual batching, automatic term consistency, and strict 1-to-1 timestamp preservation.
- **GTX & RTX Hardware Profiles (Auto-Detect + Manual Override):**
  - Automatically avoids `bfloat16` / `--flash-attn` crashes on GTX 10xx (`sm_61`) & GTX 16xx (`sm_75`).
  - Automatically installs PyTorch `cu128` for Blackwell RTX 50xx (`sm_120`, including 8–12 GB models like RTX 5060/5070), `cu124` for GTX 10xx–RTX 40xx, and CPU fallback when no NVIDIA GPU is detected.
  - Automatically downloads matching `ffmpeg.exe`, `llama-server.exe` (**Vulkan** for GTX, **CUDA** for RTX, **CPU** fallback), ASR models, and quantized GGUF translation models with retry & progress output.

---

## GPU Hardware Tiers (GTX vs RTX)

| Profile | Target GPUs | VRAM | PyTorch | `llama.cpp` | Live ASR | Offline ASR | Live LLM | Offline LLM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`gtx-low`** | GTX 1050 Ti / 1060 / 1650 / 1660 (Super/Ti) | 4–6 GB | `cu124` | **Vulkan** (`-fa off`) | `whisper-small` (`int8`) | `whisper-medium` (`int8`) | `Qwen2.5-3B` Q4 | `Qwen2.5-3B` Q4 |
| **`gtx-8gb`** | GTX 1070 / 1080 / 1080 Ti | 8–11 GB | `cu124` | **Vulkan** (`-fa off`) | `whisper-medium` (`int8`) | `whisper-large-v3` (`int8`) | `Qwen2.5-7B` Q4 | `Qwen2.5-7B` Q4 |
| **`rtx-mid`** | RTX 2060 / 3060 / 3070 / 4060 / 4070 / 5060 / 5070 | 8–12 GB | `cu124` (`cu128` on `sm_120`) | **CUDA** (auto `-fa`) | `Qwen3-ASR-0.6B` | `Qwen3-ASR-1.7B` + Aligner | `HY-MT1.5-7B` Q4 | `Qwen2.5-7B` Q4 |
| **`rtx-high`** | RTX 4080 / 4090 / 5070 Ti / 5080 / 5090 | 16+ GB | `cu128` | **CUDA** (`-fa on`) | `Qwen3-ASR-0.6B` (`bf16`) | `Qwen3-ASR-1.7B` + Aligner | `HY-MT1.5-7B` Q4 | `Qwen2.5-14B` Q4 |

> **Why Vulkan for GTX?** CUDA 12.8 drops Pascal (`sm_61`, GTX 10xx), and GTX 10xx/16xx lack native `bfloat16` Tensor Cores. Running CTranslate2 `faster-whisper` (`int8`) + `llama.cpp` Vulkan keeps GTX GPUs fast, stable, and free of `NaN` or illegal-instruction errors. On RTX 20xx (`sm_75`), `resolve_runtime_flags()` automatically keeps `float16` and disables `--flash-attn`.

---

## Benchmarks & Comparison

### Measured GPU Latency & VRAM

Measured directly on **Windows 11** with an **NVIDIA GeForce RTX 5070 Ti (16 GB VRAM, Blackwell `sm_120`, Driver `621.40`, PyTorch `2.11.0+cu128`, `llama.cpp` CUDA `b12306`)** using a real 60-second Japanese talk recording (*TEDxSapporo*) and 14 multilingual subtitle cues (`JA / KO / ZH / EN → EN / VI / ES / JA`).

| Mode / Workload | Models & Backend (`rtx-high`) | Median Latency | Min / P95 | Throughput | GPU VRAM Delta\* |
| --- | --- | --- | --- | --- | --- |
| **Live Draft ASR** *(while speaking)* | `Qwen3-ASR-0.6B` (`bf16`) | **333 ms** | 155 ms / 894 ms | Real-time streaming | **+2.06 GiB** (`2,110 MiB`) |
| **Live Fast-Path CC** *(YouTube / HTML5 CC)* | `HY-MT1.5-7B` `Q4_K_M` (CUDA + Flash-Attn) | **343 ms** | 215 ms / 577 ms | Real-time CC | **+4.74 GiB** (`4,856 MiB`) |
| **Live Tab-Audio End-to-End** *(ASR + LLM)* | `Silero VAD` + `Qwen3-ASR-0.6B` + `HY-MT1.5-7B` | **912 ms** *(ASR 525 + LLM 343)* | 351 ms / 1,247 ms | Real-time tab audio | **+6.80 GiB** resident / **+7.05 GiB** peak |
| **Offline ASR + Forced Aligner** *(60s JA audio)* | `Qwen3-ASR-1.7B` (`bf16`) + `Aligner-0.6B` | — | — | **9.81 s** (**6.1× real-time**) | **+4.80 GiB** peak (`4,917 MiB`) |
| **Offline ASR (CTranslate2 `int8`)** *(60s JA audio)* | `faster-whisper-large-v3` (`int8`) | — | — | **12.25 s** (**4.9× real-time**) | **+3.58 GiB** peak (`3,666 MiB`) |

<sub>*VRAM Delta is measured via 150 ms `nvidia-smi` polling above an idle Windows desktop baseline (`2.55 GiB`). Live mode keeps both `Qwen3-ASR-0.6B` and `HY-MT1.5-7B` resident simultaneously (`+6.80 GiB`), fitting comfortably on 8–12 GB RTX cards as well. Offline timings include Silero VAD + cold model loading. Have a GTX 10xx/16xx or RTX 20xx/30xx/40xx card? Share your numbers via the [Hardware Report template](.github/ISSUE_TEMPLATE/hardware_report.yml).*</sub>

### How SubLoom Compares

| Capability | **SubLoom (Local)** | Cloud Subtitle Extensions | Browser Built-in Live Caption | Whisper-Only CLI Tools |
| --- | --- | --- | --- | --- |
| **100% Local & Free (No API Keys / Limits)** | **Yes** | No (paid APIs / quotas) | Partial (often cloud-backed) | Yes |
| **Real-Time Browser Overlay + Tab Audio Capture** | **Yes** (Chrome & Edge MV3) | Partial (mostly CC-only) | Yes (OS/browser box) | No |
| **Fullscreen-Safe Top-Layer Rendering** | **Yes** (`popover="manual"`) | Often breaks in fullscreen | Limited styling | N/A |
| **Fast-Path CC + Live Draft Captions** | **Yes** (`~343 ms` CC / `~333 ms` draft) | CC only | No translation drafts | No |
| **Offline Video & `.srt`/`.vtt`/`.ass` Translation** | **Yes** (Demucs + Aligner + Glossary) | No | No | ASR only (weak translation) |
| **Bilingual `.srt` + Live Session Export** | **Yes** (1-click popup & CLI) | Rarely | No | Manual scripts |
| **GTX (Vulkan) + RTX (CUDA) Auto-Tuning** | **Yes** (4 hardware profiles + CPU fallback) | N/A | N/A | Manual CUDA setup |
| **Local Admin Web Console (`127.0.0.1:8766`)** | **Yes** (VRAM telemetry + drag-drop jobs) | Web dashboard (cloud) | No | No |

---

## Quick Start (Windows 10 / 11)

### 1. 1-Click Setup (Auto-Detects Your GPU & Downloads Models)

- **1-Click (Recommended):** Double-click **`Install.bat`** inside the repository folder, pick **Full Install** or **Live-Only Install**, and follow the GPU profile prompt.
- **PowerShell CLI (Optional):**

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

Optional flags (also accepted by `Install.bat`, e.g. `Install.bat -Profile gtx-low -LiveOnly`):
- Force a specific tier: `.\setup.ps1 -Profile gtx-low` (or `gtx-8gb`, `rtx-mid`, `rtx-high`)
- Live-only install (smaller download, skips offline 14B/large ASR models): `.\setup.ps1 -LiveOnly`
- Preview what will be downloaded without downloading anything:
  ```powershell
  Engine\venv\Scripts\python.exe -X utf8 -m Engine.downloader --profile auto --dry-run
  ```

Everything is downloaded self-contained into `Engine\bin\`, `Engine\llama\`, and `Models\`.

---

### 2. Live Browser Subtitles (Chrome / Edge)

1. Double-click **`Live-Sub.bat`** (or run `.\Live-Sub.ps1 -Port 8766`). Wait until `[live-server] Ready!` appears.
2. Open **`chrome://extensions`** (Chrome) or **`edge://extensions`** (Edge).
3. Turn on **Developer mode** → click **Load unpacked** → select the **`Extension`** folder inside this repository.
4. Open any video tab (YouTube, Bilibili, Anime/Drama sites, HTML5 players), click the **SubLoom Live** icon, pick **Source** (`Auto / JA / KO / ZH / EN`) and **Translate to** (`EN / VI / ES / FR / DE / PT / ID / TH / JA / KO / ZH`), and click **Start live subtitles on this tab**.
5. After watching (or while live), reopen the **SubLoom Live** popup, choose **Target (`.srt`)** or **Bilingual (`.srt`)**, and click **Export `.srt`** to download the recorded session transcript.

---

### 3. Local Web Console (`http://127.0.0.1:8766`)

Whenever **`Live-Sub.bat`** is running, open **[http://127.0.0.1:8766](http://127.0.0.1:8766)** in your browser for a lightweight, zero-cloud local dashboard:

- **Live GPU & VRAM Telemetry:** Real-time GPU model, active hardware profile (`GTX Vulkan` / `RTX CUDA` / `CPU`), VRAM usage bar, loaded ASR/LLM models, GPU offload layers, and uptime.
- **Active Browser Sessions:** Monitor connected extension tabs, language pairs, cue counts, and last translation latency (`ms`), plus an expandable **Quick LLM Test** box.
- **Drag-and-Drop Offline Translation:** Drop any video (`.mp4`, `.mkv`, `.mov`, `.avi`, `.wmv`, `.ts`, `.webm`) or subtitle (`.srt`, `.vtt`, `.ass`, `.ssa`) file, pick any of the 11 target languages (with optional **Fast mode**, **Bilingual `.bilingual.srt`**, or **Soft-sub `.mkv`**), watch live pipeline logs, cancel running jobs, and download finished `.srt` / `audit_report.json` outputs directly.

---

### 4. Offline Video & Subtitle Translation (Desktop & CLI)

- **Interactive file picker:** Double-click **`Translate-Sub.bat`** (supports `.mp4`, `.mkv`, `.mov`, `.avi`, `.wmv`, `.ts`, `.webm`, `.srt`, `.vtt`, `.ass`, `.ssa`).
- **Drag & drop:** Drag any video or subtitle file directly onto **`Translate-Sub.bat`**.
- **CLI examples:**

```powershell
# Translate a Japanese video to English (or any of the 11 target languages: en/vi/es/fr/de/pt/id/th/ja/ko/zh)
.\Translate-Sub.ps1 -FilePath "C:\Videos\episode01.mkv" -SourceLang ja -TargetLang en

# Translate a Korean drama to Spanish (skip Demucs vocal separation for speed)
.\Translate-Sub.ps1 -FilePath "C:\Videos\kdrama.mp4" -SourceLang ko -TargetLang es -Fast

# Translate an existing Chinese .srt/.ass/.vtt file to French
.\Translate-Sub.ps1 -FilePath "C:\Videos\movie.zh.ass" -SourceLang zh -TargetLang fr

# Translate an English lecture/video to Vietnamese or Japanese (with optional bilingual .bilingual.srt export)
.\Translate-Sub.ps1 -FilePath "C:\Videos\talk.mp4" -SourceLang en -TargetLang vi -Bilingual
.\Translate-Sub.ps1 -FilePath "C:\Videos\talk.mp4" -SourceLang en -TargetLang ja

# Override hardware profile manually
.\Translate-Sub.ps1 -FilePath "C:\Videos\clip.mp4" -Profile gtx-low -TargetLang th
```

Outputs are saved in `Output_Subtitles/<run_name>/` (`*.src.srt`, `*.<target_lang>.srt`, optional `*.<target_lang>.bilingual.srt` when `-Bilingual` / `--bilingual` is passed, and `audit_report.json`).

---

## Architecture

```mermaid
flowchart LR
    subgraph Live["Live Browser Overlay (127.0.0.1:8766)"]
        Tab["Chrome / Edge Tab Audio"] --> Worklet["AudioWorklet 16 kHz PCM"]
        CC["YouTube / HTML5 CC Track"] --> WS["WebSocket /ws/live"]
        Worklet --> WS
        WS --> VAD["Silero VAD + Draft Stabilizer"]
        VAD --> LiveASR["Live ASR (Whisper int8 / Qwen3-0.6B)"]
        LiveASR --> LiveLLM["Local llama-server (Vulkan / CUDA)"]
        WS -->|Fast-path CC| LiveLLM
        LiveLLM --> Overlay["Top-Layer Popover Overlay"]
    end

    subgraph Offline["Offline Pipeline (Process-Isolated Stages)"]
        Media["Video or .srt/.vtt/.ass"] --> Audio["FFmpeg + Demucs Vocals"]
        Audio --> OffASR["VAD + ASR + ForcedAligner"]
        OffASR --> OffLLM["Contextual Batch LLM + Auto-Glossary"]
        OffLLM --> SRT["1-to-1 Aligned .srt + audit_report.json"]
    end
```

---

## Project Structure

```text
SubLoom/
├── Engine/
│   ├── hardware.py         # GPU detection & GTX/RTX profile resolver
│   ├── config.py           # Self-contained paths, model specs, --check
│   ├── downloader.py       # Auto-downloader for ffmpeg, llama-server, HF models
│   ├── audio.py            # FFmpeg extraction, Demucs vocal isolation, MKV mux
│   ├── asr.py              # Offline ASR (faster-whisper int8 / Qwen3-ASR + Aligner)
│   ├── asr_guards.py       # Script & repetition hallucination guards
│   ├── srt_utils.py        # SRT/VTT/ASS/SSA parser & smart line wrapping
│   ├── llm.py              # Local llama-server lifecycle manager
│   ├── translate.py        # Contextual offline translator + auto-glossary + repair
│   ├── pipeline.py         # End-to-end offline orchestrator with caching & audit
│   ├── live_vad.py         # Streaming Silero VAD speech segmenter
│   ├── live_draft.py       # LocalAgreement draft caption stabilizer
│   ├── live_translator.py  # Low-latency rolling-context translator (JA/KO/ZH/EN -> 11 languages)
│   ├── offline_jobs.py     # Sequential background offline job queue & artifact downloads
│   ├── live_server.py      # Loopback FastAPI + WebSocket server & Web UI (127.0.0.1:8766)
│   └── web/                # Lightweight 100% local admin Web Console (HTML/CSS/JS)
├── Extension/              # Chrome / Edge Manifest V3 Live Overlay Extension (+ icons/)
├── docs/                   # Brand logo, live YouTube demo GIF, UI preview & 1280x640 social preview
├── .github/                # Windows CI workflow & structured Issue templates
├── tests/                  # Unit tests (pytest + Node.js Extension tests)
├── CONTRIBUTING.md         # Contributor guide & GTX/RTX safety guardrails
├── requirements.txt        # Core Python dependencies (used by setup.ps1)
├── requirements-rtx.txt    # Additional Qwen3-ASR dependencies for RTX profiles
├── Install.bat             # 1-click Windows installer wrapper for setup.ps1
├── setup.ps1               # GPU-aware installer (uv + Python 3.11 + PyTorch + models)
├── Live-Sub.ps1 / .bat     # Live server & Web Console launcher
└── Translate-Sub*.ps1/.bat # Offline pipeline launchers
```

---

## Verification & Testing

```powershell
# Run Python unit test suite
Engine\venv\Scripts\python.exe -m pytest tests/ -v

# Run Extension JS unit tests (requires Node.js)
node tests/test_worklet.mjs
node tests/test_extension_export.mjs

# Verify local environment and active hardware profile (add --live-only if installed with -LiveOnly)
Engine\venv\Scripts\python.exe -X utf8 -m Engine.config --check
```

---

## Troubleshooting

- **Port 8766 already in use:** Run `.\Live-Sub.ps1 -Port 8770` and update **Local server port** in the extension popup.
- **GTX out-of-memory during Live mode:** Switch to `-Profile gtx-low`, pass a manual layer cap (`.\Live-Sub.ps1 -GpuLayers 20`), or let `live_server.py` auto-offload partial layers to system RAM (it automatically computes `gpu_layers` from live free VRAM).
- **Audio stops playing in the tab when Live Subtitles starts:** Ensure you reloaded the unpacked `Extension/` folder; `offscreen.js` routes `sourceNode` back to `audioCtx.destination` so tab audio stays audible.

---

## Contributing

Contributions, bug reports, and GTX/RTX benchmark reports are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, hardware safety rules, and verification commands.

---

## License

MIT License — see [LICENSE](LICENSE).
