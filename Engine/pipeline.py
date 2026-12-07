"""CLI orchestrator for 100% local JA/KO/ZH/EN -> 11 global languages subtitle pipeline with GPU process isolation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

from Engine.asr import ASR_BACKENDS, SOURCE_LANGS
from Engine.config import CACHE_DIR, FFMPEG, OUTPUT_DIR, configure_env, get_active_profile, resolve_llm_path
from Engine.srt_utils import format_timestamp, mux_softsub, read_srt, read_subtitle_file, write_bilingual_srt, write_srt
from Engine.translate import TARGET_LANGS, TARGET_LANG_ISO639_2, run_translate_stage, segments_from_subtitle

STAGES = ("audio", "asr", "translate", "mux")
SUBTITLE_EXTENSIONS = {".srt", ".vtt", ".ass", ".ssa"}


def _sanitize_name(name: str) -> str:
    raw = (name or "").strip()
    if not raw:
        return "run"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")
    has_non_ascii = any(ord(ch) > 127 for ch in raw)
    if not cleaned:
        return f"run_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:8]}"
    if has_non_ascii:
        suffix = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
        return f"{cleaned}_{suffix}"
    return cleaned


def _file_sig(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    st = path.stat()
    return {"path": str(path.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _hash_payload(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_pipeline(args: argparse.Namespace) -> int:
    configure_env()
    t_total = time.monotonic()

    profile = get_active_profile(args.profile)
    chosen_asr = args.asr or profile.offline_asr
    chosen_llm = args.llm or profile.offline_llm_id
    source_lang = args.source_lang or "auto"
    target_lang = args.target_lang or "en"

    input_path = args.input.resolve(strict=True)
    is_sub_input = input_path.suffix.lower() in SUBTITLE_EXTENSIONS
    if is_sub_input and args.mux:
        raise ValueError("Cannot --mux when --input is a subtitle file (no video stream).")

    default_run = _sanitize_name(input_path.stem)
    if args.start or args.duration:
        default_run += "_pilot"
    run_name = _sanitize_name(args.run or default_run)

    cache_dir = CACHE_DIR / run_name
    out_dir = OUTPUT_DIR / run_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_wav = cache_dir / "raw_44k.wav"
    raw_16k_wav = cache_dir / "raw_16k.wav"
    vocal_wav = cache_dir / "vocals_16k.wav"
    audio_meta_path = cache_dir / "audio_meta.json"
    segments_path = cache_dir / "segments.json"
    src_srt_cache = cache_dir / "src.srt"
    asr_audit_path = cache_dir / "asr_audit.json"
    asr_meta_path = cache_dir / "asr_meta.json"
    tgt_srt_cache = cache_dir / f"{target_lang}.srt"
    trans_audit_path = cache_dir / "translate_audit.json"

    timings: dict[str, float] = {}
    cache_hits: dict[str, bool] = {"audio": False, "asr": False}

    from_stage = args.from_stage
    if is_sub_input:
        from_stage = from_stage or "translate"
        if from_stage in ("audio", "asr"):
            raise ValueError("--from-stage audio/asr is invalid when --input is a subtitle file.")

    skip_to_idx = STAGES.index(from_stage) if from_stage else 0

    if is_sub_input:
        sub_cues = read_subtitle_file(input_path)
        segs = segments_from_subtitle(input_path)
        _write_json(segments_path, segs)
        write_srt(src_srt_cache, sub_cues)
        _write_json(
            asr_audit_path,
            {
                "backend": f"external_{input_path.suffix.lower().lstrip('.')}",
                "vad_chunks": len(segs),
                "kept_cues": len(segs),
                "dropped_count": 0,
            },
        )
    else:
        audio_fp = _hash_payload(
            {
                "input": _file_sig(input_path),
                "start": args.start,
                "duration": args.duration,
                "no_demucs": args.no_demucs,
            }
        )
        audio_meta = _read_json(audio_meta_path)
        can_reuse_audio = (
            (from_stage is not None and skip_to_idx > 0)
            or (
                from_stage is None
                and audio_meta is not None
                and audio_meta.get("fingerprint") == audio_fp
                and vocal_wav.is_file()
                and (args.no_demucs or raw_16k_wav.is_file())
            )
        )
        if skip_to_idx > 0 and not vocal_wav.is_file() and skip_to_idx <= STAGES.index("asr"):
            raise FileNotFoundError(f"Cannot start from '{from_stage}': missing cached {vocal_wav}")

        if can_reuse_audio:
            cache_hits["audio"] = True
            print(f"[Stage 1/audio] Reusing cached vocal WAV: {vocal_wav}")
        else:
            t0 = time.monotonic()
            cmd = [
                sys.executable, "-m", "Engine.audio",
                "--input", str(input_path),
                "--raw-wav", str(raw_wav),
                "--out-wav", str(vocal_wav),
                "--raw-16k-out", str(raw_16k_wav),
                "--meta-out", str(audio_meta_path),
            ]
            if args.start:
                cmd.extend(["--start", args.start])
            if args.duration is not None:
                cmd.extend(["--duration", str(args.duration)])
            if args.no_demucs:
                cmd.append("--no-demucs")
            print("[Stage 1/audio] Extracting audio & isolating vocals...")
            subprocess.run(cmd, check=True)
            meta = _read_json(audio_meta_path) or {}
            meta["fingerprint"] = audio_fp
            _write_json(audio_meta_path, meta)
            timings["audio_sec"] = round(time.monotonic() - t0, 2)

        use_raw_16k = (not args.no_demucs) and raw_16k_wav.is_file()
        asr_fp = _hash_payload(
            {
                "profile": profile.id,
                "asr": chosen_asr,
                "source_lang": source_lang,
                "aligner": (not args.no_align) and profile.use_aligner and chosen_asr.startswith("qwen3"),
                "vocal": _file_sig(vocal_wav),
                "raw_16k": _file_sig(raw_16k_wav) if use_raw_16k else None,
                "glossary": _file_sig(args.glossary),
            }
        )
        asr_meta = _read_json(asr_meta_path)
        can_reuse_asr = (
            (from_stage is not None and skip_to_idx > STAGES.index("asr"))
            or (
                from_stage is None
                and asr_meta is not None
                and asr_meta.get("fingerprint") == asr_fp
                and segments_path.is_file()
                and src_srt_cache.is_file()
            )
        )
        if skip_to_idx == STAGES.index("translate"):
            if not segments_path.is_file():
                raise FileNotFoundError(f"Cannot start from '{from_stage}': missing cached {segments_path}")
            if not src_srt_cache.is_file():
                raise FileNotFoundError(f"Cannot start from '{from_stage}': missing cached {src_srt_cache}")

        if can_reuse_asr:
            cache_hits["asr"] = True
            print(f"[Stage 2/asr] Reusing cached segments: {segments_path}")
        else:
            t0 = time.monotonic()
            cmd = [
                sys.executable, "-m", "Engine.asr",
                "--vocal-wav", str(vocal_wav),
                "--segments-out", str(segments_path),
                "--src-srt-out", str(src_srt_cache),
                "--audit-out", str(asr_audit_path),
                "--profile", profile.id,
                "--asr", chosen_asr,
                "--source-lang", source_lang,
            ]
            if use_raw_16k:
                cmd.extend(["--raw-16k-wav", str(raw_16k_wav)])
            if args.glossary:
                cmd.extend(["--glossary", str(args.glossary)])
            if args.no_align:
                cmd.append("--no-align")
            print(f"[Stage 2/asr] Running Silero VAD + {chosen_asr} (profile={profile.id})...")
            subprocess.run(cmd, check=True)
            _write_json(asr_meta_path, {"fingerprint": asr_fp, "asr": chosen_asr})
            timings["asr_sec"] = round(time.monotonic() - t0, 2)

    if skip_to_idx <= STAGES.index("translate"):
        t0 = time.monotonic()
        print(f"[Stage 3/translate] Translating {source_lang} -> {target_lang} using {chosen_llm} (profile={profile.id})...")
        run_translate_stage(
            segments_path,
            tgt_srt_cache,
            trans_audit_path,
            log_dir=cache_dir,
            profile_name=profile.id,
            llm_id=chosen_llm,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary_path=args.glossary,
            pronouns=args.pronouns,
            batch_size=args.batch_size,
            gpu_layers=args.gpu_layers,
            auto_glossary=not args.no_auto_glossary,
            wrap_lines=not args.no_wrap,
        )
        timings["translate_sec"] = round(time.monotonic() - t0, 2)
    else:
        if not tgt_srt_cache.is_file():
            raise FileNotFoundError(f"Cannot start from 'mux': missing cached {tgt_srt_cache}")
        if not src_srt_cache.is_file():
            raise FileNotFoundError(f"Cannot start from 'mux': missing cached {src_srt_cache}")

    stem = input_path.stem
    src_tag = "src" if source_lang == "auto" else source_lang
    out_src = out_dir / f"{stem}.{src_tag}.srt"
    out_tgt = out_dir / f"{stem}.{target_lang}.srt"
    shutil.copy2(src_srt_cache, out_src)
    shutil.copy2(tgt_srt_cache, out_tgt)

    src_cues = read_srt(out_src)
    tgt_cues = read_srt(out_tgt)
    alignment_ok = (
        len(src_cues) == len(tgt_cues)
        and all(
            (s.index, format_timestamp(s.start), format_timestamp(s.end))
            == (t.index, format_timestamp(t.start), format_timestamp(t.end))
            for s, t in zip(src_cues, tgt_cues)
        )
    )

    out_bilingual: Path | None = None
    if alignment_ok and bool(getattr(args, "bilingual", False)):
        out_bilingual = out_dir / f"{stem}.{target_lang}.bilingual.srt"
        write_bilingual_srt(out_bilingual, src_cues, tgt_cues, translated_first=True)

    out_mkv: Path | None = None
    if alignment_ok and args.mux:
        t0 = time.monotonic()
        out_mkv = out_dir / f"{stem}.{target_lang}.mkv"
        mux_softsub(FFMPEG, input_path, out_tgt, out_mkv, lang=TARGET_LANG_ISO639_2.get(target_lang, "eng"))
        timings["mux_sec"] = round(time.monotonic() - t0, 2)

    timings["total_sec"] = round(time.monotonic() - t_total, 2)
    audit_report = {
        "run": run_name,
        "hardware_profile": profile.id,
        "input": str(input_path),
        "source_lang": source_lang,
        "target_lang": target_lang,
        "demucs": False if is_sub_input else (not args.no_demucs),
        "asr_backend": f"external_{input_path.suffix.lower().lstrip('.')}" if is_sub_input else chosen_asr,
        "llm_model": resolve_llm_path(chosen_llm).name,
        "cache_hits": cache_hits,
        "timings": timings,
        "alignment_1to1": alignment_ok,
        "src_cues": len(src_cues),
        "tgt_cues": len(tgt_cues),
        "asr_audit": _read_json(asr_audit_path),
        "translate_audit": _read_json(trans_audit_path),
        "outputs": {
            "src_srt": str(out_src),
            "tgt_srt": str(out_tgt),
            "bilingual_srt": str(out_bilingual) if out_bilingual else None,
            "mkv": str(out_mkv) if out_mkv else None,
        },
    }
    report_path = out_dir / "audit_report.json"
    _write_json(report_path, audit_report)
    if not alignment_ok:
        raise RuntimeError(
            f"1-to-1 subtitle alignment mismatch between {out_src.name} ({len(src_cues)}) and {out_tgt.name} ({len(tgt_cues)})."
        )

    if len(tgt_cues) == 0:
        print(f"\n[WARN] No speech cues detected for [{run_name}] — output subtitle file is empty.")
    print(f"\nDONE [{run_name}] in {timings['total_sec']}s | cues={len(tgt_cues)} (aligned={alignment_ok})")
    bilingual_line = f"\n  BILINGUAL: {out_bilingual}" if out_bilingual else ""
    print(f"  SRC: {out_src}\n  OUT: {out_tgt}{bilingual_line}\n  Audit: {report_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SubLoom: 100% Local JA/KO/ZH/EN -> 11 Global Languages Pipeline (GTX & RTX)"
    )
    parser.add_argument("--input", required=True, type=Path, help="Video or subtitle file (.srt/.vtt/.ass/.ssa)")
    parser.add_argument("--run", default=None)
    parser.add_argument("--profile", default="auto", help="auto | gtx-low | gtx-8gb | rtx-mid | rtx-high")
    parser.add_argument("--source-lang", choices=SOURCE_LANGS, default="auto")
    parser.add_argument("--target-lang", choices=TARGET_LANGS, default="en")
    parser.add_argument("--asr", choices=ASR_BACKENDS, default=None)
    parser.add_argument("--llm", default=None, help="Override LLM id (qwen2.5-3b|qwen2.5-7b|hy-mt-7b|qwen2.5-14b)")
    parser.add_argument("--start", default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--no-demucs", action="store_true")
    parser.add_argument("--from-stage", choices=STAGES, default=None)
    parser.add_argument("--glossary", type=Path, default=None)
    parser.add_argument("--pronouns", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--no-align", action="store_true")
    parser.add_argument("--no-auto-glossary", action="store_true")
    parser.add_argument("--no-wrap", action="store_true")
    parser.add_argument("--bilingual", action="store_true", help="Also export bilingual .bilingual.srt (translated + original)")
    parser.add_argument("--mux", action="store_true")
    return parser


def main() -> int:
    return run_pipeline(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
