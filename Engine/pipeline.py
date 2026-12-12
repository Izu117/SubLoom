"""CLI orchestrator for 100% local JA/KO/ZH/EN -> 11 global languages subtitle pipeline with GPU process isolation."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Iterator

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


def _input_provenance(path: Path, kind: str) -> dict[str, Any]:
    before = _file_sig(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if _file_sig(path) != before:
        raise ValueError("Input changed while computing cache provenance. Retry with a stable input file.")
    return {
        "input_kind": kind,
        "input_path": os.path.normcase(str(path.resolve())),
        "input_fingerprint": digest,
    }


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_cache_meta(path: Path) -> dict[str, Any]:
    try:
        data = _read_json(path)
    except (ValueError, UnicodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _artifact_signatures(*paths: Path) -> dict[str, Any]:
    return {path.name: _file_sig(path) for path in paths}


def _cache_matches(meta_path: Path, fingerprint: str, *paths: Path) -> bool:
    meta = _read_cache_meta(meta_path)
    return (
        meta.get("fingerprint") == fingerprint
        and all(path.is_file() for path in paths)
        and meta.get("artifacts") == _artifact_signatures(*paths)
    )


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class PipelineLockError(RuntimeError):
    pass


@contextmanager
def _lock_run_dir(directory: Path, kind: str) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    # Keep the file in place so every process locks the same file. Closing it releases the OS lock.
    with (directory / ".pipeline.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise PipelineLockError(f"Another pipeline is using the {kind} directory: {directory}") from exc
        yield


def run_pipeline(args: argparse.Namespace) -> int:
    configure_env()
    t_total = time.monotonic()
    input_path = args.input.resolve(strict=True)
    initial_input_sig = _file_sig(input_path)
    is_sub_input = input_path.suffix.lower() in SUBTITLE_EXTENSIONS
    if is_sub_input and args.mux:
        raise ValueError("Cannot --mux when --input is a subtitle file (no video stream).")

    default_run = _sanitize_name(input_path.stem)
    if args.start or args.duration:
        default_run += "_pilot"
    run_name = _sanitize_name(args.run or default_run)
    input_kind = "subtitle" if is_sub_input else "video"
    provenance = _input_provenance(input_path, input_kind)
    cache_dir = CACHE_DIR / f"{run_name}_{input_kind}_{_hash_payload(provenance)}"
    # Explicit run names are also used by the offline job manager to locate its report.
    output_identity = _hash_payload({"input_path": provenance["input_path"], "input_kind": input_kind})
    out_dir = OUTPUT_DIR / (run_name if args.run else f"{run_name}_{input_kind}_{output_identity}")

    with _lock_run_dir(cache_dir, "cache"), _lock_run_dir(out_dir, "output run"):
        return _run_locked_pipeline(
            args, input_path, initial_input_sig, provenance, run_name, cache_dir, out_dir, t_total
        )


def _run_locked_pipeline(
    args: argparse.Namespace, input_path: Path, initial_input_sig: dict[str, Any] | None,
    provenance: dict[str, Any], run_name: str, cache_dir: Path, out_dir: Path, t_total: float,
) -> int:
    report_path = out_dir / "audit_report.json"
    previous_input = (_read_json(report_path) or {}).get("input")
    if previous_input and os.path.normcase(previous_input) != provenance["input_path"]:
        raise ValueError(f"Output run '{run_name}' belongs to a different input. Choose a different --run.")

    profile = get_active_profile(args.profile)
    chosen_asr = args.asr or profile.offline_asr
    chosen_llm = args.llm or profile.offline_llm_id
    source_lang = args.source_lang or "auto"
    target_lang = args.target_lang or "en"
    is_sub_input = provenance["input_kind"] == "subtitle"

    raw_wav = cache_dir / "raw_44k.wav"
    raw_16k_wav = cache_dir / "raw_16k.wav"
    vocal_wav = cache_dir / "vocals_16k.wav"
    audio_meta_path = cache_dir / "audio_meta.json"
    segments_path = cache_dir / "segments.json"
    src_srt_cache = cache_dir / "src.srt"
    asr_audit_path = cache_dir / "asr_audit.json"
    asr_meta_path = cache_dir / "asr_meta.json"
    tgt_srt_cache = cache_dir / f"{target_lang}.srt"
    trans_audit_path = cache_dir / f"translate_{target_lang}_audit.json"
    trans_meta_path = cache_dir / f"translate_{target_lang}_meta.json"
    provenance_path = cache_dir / "input_meta.json"

    timings: dict[str, float] = {}
    cache_hits: dict[str, bool] = {"audio": False, "asr": False}

    from_stage = args.from_stage
    if is_sub_input:
        from_stage = from_stage or "translate"
        if from_stage in ("audio", "asr"):
            raise ValueError("--from-stage audio/asr is invalid when --input is a subtitle file.")

    skip_to_idx = STAGES.index(from_stage) if from_stage else 0

    force_stage = bool(getattr(args, "force_stage", False))
    if force_stage and args.from_stage is None:
        raise ValueError("--force-stage requires --from-stage.")
    resumes_cache = args.from_stage is not None and skip_to_idx > 0
    provenance_ok = _read_cache_meta(provenance_path) == provenance
    if resumes_cache and not force_stage and not provenance_ok:
        raise ValueError(
            f"Cannot start from '{from_stage}': cache provenance is missing or mismatched for this input. "
            "Rebuild the cache or use --force-stage to resume with unverified artifacts."
        )
    if not provenance_ok and not resumes_cache:
        # Clear stage markers before publishing provenance for a rebuilt cache.
        for meta_path in (audio_meta_path, asr_meta_path, *cache_dir.glob("translate_*_meta.json")):
            meta_path.unlink(missing_ok=True)
        _write_json(provenance_path, provenance)

    def _require_cache(stage: str, valid: bool, *paths: Path) -> None:
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Cannot start from '{from_stage}': missing cached {path.name}")
        if not valid and not force_stage:
            raise ValueError(
                f"Cannot start from '{from_stage}': cached {stage} artifacts or settings do not match. "
                "Rebuild the stage or use --force-stage to resume with unverified artifacts."
            )

    def _verify_input_unchanged() -> None:
        if _file_sig(input_path) != initial_input_sig:
            provenance_path.unlink(missing_ok=True)
            raise ValueError("Input changed during processing. Retry with a stable input file.")

    if is_sub_input:
        import_fp = _hash_payload(provenance)
        if resumes_cache:
            _require_cache("subtitle import", _cache_matches(asr_meta_path, import_fp, segments_path, src_srt_cache),
                           segments_path, src_srt_cache)
        else:
            asr_meta_path.unlink(missing_ok=True)
            sub_cues = read_subtitle_file(input_path)
            segs = segments_from_subtitle(input_path)
            _verify_input_unchanged()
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
            _write_json(asr_meta_path, {
                "fingerprint": import_fp,
                "artifacts": _artifact_signatures(segments_path, src_srt_cache),
            })
    else:
        audio_fp = _hash_payload(
            {
                "input": provenance,
                "start": args.start,
                "duration": args.duration,
                "no_demucs": args.no_demucs,
            }
        )
        audio_artifacts = (vocal_wav,) if args.no_demucs else (vocal_wav, raw_16k_wav)
        can_reuse_audio = _cache_matches(audio_meta_path, audio_fp, *audio_artifacts)

        if skip_to_idx == STAGES.index("asr"):
            _require_cache("audio", can_reuse_audio, vocal_wav)
        if skip_to_idx > 0 or (from_stage is None and can_reuse_audio):
            cache_hits["audio"] = True
            if skip_to_idx <= STAGES.index("asr"):
                print(f"[Stage 1/audio] Reusing cached vocal WAV: {vocal_wav}")
        else:
            audio_meta_path.unlink(missing_ok=True)
            asr_meta_path.unlink(missing_ok=True)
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
            _verify_input_unchanged()
            meta = _read_json(audio_meta_path) or {}
            meta["fingerprint"] = audio_fp
            meta["artifacts"] = _artifact_signatures(*audio_artifacts)
            _write_json(audio_meta_path, meta)
            timings["audio_sec"] = round(time.monotonic() - t0, 2)

        use_raw_16k = (not args.no_demucs) and raw_16k_wav.is_file()
        asr_fp = _hash_payload(
            {
                "audio": audio_fp,
                "profile": profile.id,
                "asr": chosen_asr,
                "source_lang": source_lang,
                "aligner": (not args.no_align) and profile.use_aligner and chosen_asr.startswith("qwen3"),
                "glossary": _file_sig(args.glossary),
            }
        )
        can_reuse_asr = _cache_matches(asr_meta_path, asr_fp, segments_path, src_srt_cache)
        if skip_to_idx > STAGES.index("asr"):
            _require_cache("ASR", can_reuse_asr, segments_path, src_srt_cache)

        if skip_to_idx > STAGES.index("asr") or (from_stage is None and can_reuse_asr):
            cache_hits["asr"] = True
            print(f"[Stage 2/asr] Reusing cached segments: {segments_path}")
        else:
            asr_meta_path.unlink(missing_ok=True)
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
            if skip_to_idx == 0 or can_reuse_audio:
                _write_json(asr_meta_path, {
                    "fingerprint": asr_fp, "asr": chosen_asr,
                    "artifacts": _artifact_signatures(segments_path, src_srt_cache),
                })
            timings["asr_sec"] = round(time.monotonic() - t0, 2)

    llm_path = resolve_llm_path(chosen_llm)
    trans_fp = _hash_payload({
        "input": _artifact_signatures(segments_path, src_srt_cache),
        "profile": profile.id,
        "llm": chosen_llm,
        "model": _file_sig(llm_path),
        "source_lang": source_lang,
        "target_lang": target_lang,
        "glossary": _file_sig(args.glossary),
        "pronouns": args.pronouns,
        "batch_size": args.batch_size,
        "auto_glossary": not args.no_auto_glossary,
        "wrap_lines": not args.no_wrap,
    })
    if skip_to_idx <= STAGES.index("translate"):
        trans_meta_path.unlink(missing_ok=True)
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
        _write_json(trans_meta_path, {
            "fingerprint": trans_fp,
            "artifacts": _artifact_signatures(tgt_srt_cache),
        })
        timings["translate_sec"] = round(time.monotonic() - t0, 2)
    else:
        _require_cache("translation", _cache_matches(trans_meta_path, trans_fp, tgt_srt_cache),
                       src_srt_cache, tgt_srt_cache)

    _verify_input_unchanged()
    stem = input_path.stem
    out_src = out_dir / f"{stem}.src.srt"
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
        "llm_model": llm_path.name,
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
    parser.add_argument("--force-stage", action="store_true",
                        help="Resume from existing cache artifacts without provenance and stage validation.")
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
    try:
        return run_pipeline(build_parser().parse_args())
    except PipelineLockError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
