# Contributing to SubLoom

Thank you for your interest in contributing to **SubLoom**! Whether you are fixing a GPU edge case, improving translation quality across our 11 target languages, refining the Chrome/Edge MV3 extension, or polishing the local Web Console, your help is welcome.

---

## Core Design Principles

Before opening a PR, please keep SubLoom's non-negotiable guardrails in mind:

1. **Local-first by default.** Optional online translation backends require explicit user selection and consent. Keep the Web UI and Extension free of telemetry and external CDN fonts and scripts.
2. **GTX (Vulkan) & RTX (CUDA) Safety:** Never hardcode `bfloat16` or `--flash-attn` unconditionally. Always route hardware decisions through `Engine/hardware.py` (`resolve_runtime_flags()`) so Pascal (`sm_61`, GTX 10xx) and Turing (`sm_75`, GTX 16xx / RTX 20xx) GPUs never hit `NaN` or illegal-instruction crashes.
3. **Loopback-Only Security:** `Engine/live_server.py` must strictly bind to `127.0.0.1` or `localhost`, validate `Origin` headers on mutating HTTP and WebSocket endpoints, and sanitize uploaded filenames against path traversal.
4. **Lightweight Dependencies:** Avoid adding heavy runtime or frontend build dependencies when standard library, FastAPI, or vanilla ES/CSS works cleanly.
5. **100% SFW Open-Source Scope:** Keep prompts, examples, fixtures, and screenshots clean and suitable for a general public audience.

---

## Development Setup

### Option A — Lightweight Test-Only Environment (Fast, No Multi-GB Models)

For backend logic, Web UI, extension, and unit test work, you do not need to download PyTorch or multi-GB GGUF weights:

```powershell
python -m pip install pytest httpx fastapi pydantic numpy soundfile scipy
```

### Option B — Full Local GPU Setup (Live + Offline Models)

Double-click **`Install.bat`** (or run `powershell -ExecutionPolicy Bypass -File .\setup.ps1`), which creates an isolated Python 3.11 virtual environment under `Engine\venv\` and fetches matched `ffmpeg.exe`, `llama-server.exe` (Vulkan or CUDA), and ASR/LLM models for your GPU.

---

## Running Verification Checks Locally

Please run the same verification suite executed by [`.github/workflows/ci.yml`](.github/workflows/ci.yml) before opening a pull request:

```powershell
# 1. Python unit test suite
python -X utf8 -m pytest tests/ -v -p no:cacheprovider --basetemp="$env:TEMP/subloom-pytest"

# 2. Extension JS unit tests (requires Node.js 20+)
node tests/test_worklet.mjs
node tests/test_extension_export.mjs

# 3. JavaScript syntax checks (Extension + Web Console)
node --check Extension/srt_export.js
node --check Extension/background.js
node --check Extension/offscreen.js
node --check Extension/pcm-worklet.js
node --check Extension/content.js
node --check Extension/popup.js
node --check Engine/web/app.js

# 4. PowerShell script AST validation
Get-ChildItem -Path '.', 'scripts', 'tray' -Filter *.ps1 -File | ForEach-Object {
    $tokens = $null; $errs = $null
    [System.Management.Automation.Language.Parser]::ParseFile($_.FullName, [ref]$tokens, [ref]$errs) | Out-Null
    if ($errs.Count -gt 0) { throw "$($_.Name) has $($errs.Count) parse errors" }
}

# 5. Downloader dry-run (GTX & RTX plans)
python -X utf8 -m Engine.downloader --profile gtx-low --dry-run
python -X utf8 -m Engine.downloader --profile rtx-high --dry-run
```

---

## Pull Request Guidelines

- **Branch off `main`:** Use a descriptive branch name such as `fix/gtx-vram-cap` or `feat/web-ui-queue`.
- **Commit messages:** Follow Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`, `test:`).
- **Keep PRs focused:** One logical change per pull request makes review and rollback easy.
- **Include tests:** Add or update unit tests in `tests/` whenever you change `Engine/` or `Extension/` behavior.
- **Line endings:** `.gitattributes` enforces `CRLF` for `*.bat` / `*.ps1` and `LF` for source files — avoid noisy line-ending diffs.

---

## Reporting Bugs & GPU Benchmarks

- Found a bug? Run `Engine\venv\Scripts\python.exe -X utf8 -m Engine.config --check --redact` and review the output for personal details before attaching it to a [Bug Report](.github/ISSUE_TEMPLATE/bug_report.yml).
- Want to share results from your GTX or RTX card? Open a [GPU Hardware Report](.github/ISSUE_TEMPLATE/hardware_report.yml) so we can tune profiles for more cards.
- Have an idea? Open a [Feature Request](.github/ISSUE_TEMPLATE/feature_request.yml).
