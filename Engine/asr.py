"""Stage 2: Silero VAD + Multi-language ASR (faster-whisper for GTX, Qwen3-ASR + ForcedAligner for RTX)."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import soundfile as sf

from Engine.asr_guards import (
    clean_qwen_artifacts,
    compute_qwen_token_budget,
    detect_script_language,
    is_repetitive,
    primary_language,
    script_mismatch,
)
from Engine.config import (
    ASR_MODEL_SPECS,
    configure_env,
    get_active_profile,
    has_asr_model,
    register_cuda_dlls,
)
from Engine.hardware import resolve_runtime_flags
from Engine.srt_utils import (
    Cue,
    clean_source_text,
    split_long_cue,
    split_long_cue_aligned,
    write_srt,
)

SOURCE_LANGS = ("auto", "ja", "ko", "zh", "en")
ASR_BACKENDS = ("whisper-small", "whisper-medium", "whisper-large-v3", "qwen3-0.6b", "qwen3-1.7b")
_QWEN_LANG_MAP = {"ja": "Japanese", "ko": "Korean", "zh": "Chinese", "en": "English"}


def _load_blacklist(glossary_path: Path | None) -> list[str]:
    if not glossary_path or not glossary_path.is_file():
        return []
    data = json.loads(glossary_path.read_text(encoding="utf-8-sig"))
    return [str(p) for p in data.get("asr_hallucination_blacklist", []) if p]


def detect_speech_chunks(audio_16k: np.ndarray, sample_rate: int = 16000) -> list[dict[str, float]]:
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    prev_threads = torch.get_num_threads()
    vad_model = None
    try:
        torch.set_num_threads(1)
        vad_model = load_silero_vad()
        wav_tensor = torch.from_numpy(audio_16k.astype(np.float32, copy=False))
        timestamps = get_speech_timestamps(
            wav_tensor,
            vad_model,
            sampling_rate=sample_rate,
            threshold=0.20,
            min_speech_duration_ms=150,
            min_silence_duration_ms=350,
            speech_pad_ms=200,
            max_speech_duration_s=14,
            return_seconds=True,
        )
        return [{"start": float(seg["start"]), "end": float(seg["end"])} for seg in timestamps]
    finally:
        del vad_model
        torch.set_num_threads(prev_threads)


def merge_vad_intervals(
    intervals_a: Sequence[dict[str, float]],
    intervals_b: Sequence[dict[str, float]],
    *,
    gap_merge_sec: float = 0.25,
    max_len_sec: float = 14.0,
) -> list[dict[str, float]]:
    raw: list[tuple[float, float]] = []
    for seg in (*intervals_a, *intervals_b):
        s = max(0.0, float(seg["start"]))
        e = float(seg["end"])
        if e <= s:
            continue
        while e - s > max_len_sec:
            raw.append((s, s + max_len_sec))
            s += max_len_sec
        raw.append((s, e))
    if not raw:
        return []
    raw.sort(key=lambda item: (item[0], item[1]))
    merged: list[list[float]] = [[raw[0][0], raw[0][1]]]
    for s, e in raw[1:]:
        cur = merged[-1]
        if e <= cur[1]:
            continue
        if s <= cur[1] + gap_merge_sec and (e - cur[0]) <= max_len_sec:
            cur[1] = e
        else:
            start_new = max(s, cur[1])
            if e > start_new:
                merged.append([start_new, e])
    return [{"start": round(s, 3), "end": round(e, 3)} for s, e in merged]


def _torch_dtype_from_name(torch_mod: Any, dtype_name: str) -> Any:
    if dtype_name == "bfloat16":
        return torch_mod.bfloat16
    if dtype_name == "float16":
        return torch_mod.float16
    return torch_mod.float32


def _transcribe_faster_whisper(
    model_id: str,
    audio_16k: np.ndarray,
    vad_segments: list[dict[str, float]],
    *,
    source_lang: str = "auto",
    device: str = "cuda",
    compute_type: str = "int8",
    langs_out: list[str] | None = None,
) -> list[str]:
    import torch
    from faster_whisper import WhisperModel

    model_dir = Path(ASR_MODEL_SPECS[model_id]["dir"])
    if not (model_dir / "model.bin").is_file():
        raise FileNotFoundError(f"ASR model '{model_id}' missing at {model_dir}. Run setup.ps1 first.")

    eff_device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    eff_compute = compute_type if eff_device == "cuda" else "int8"
    model = WhisperModel(
        str(model_dir),
        device=eff_device,
        compute_type=eff_compute,
        local_files_only=True,
    )

    fw_lang = None if source_lang == "auto" else source_lang
    texts: list[str] = []
    if langs_out is not None:
        langs_out[:] = [source_lang if source_lang != "auto" else ""] * len(vad_segments)
    total_segs = len(vad_segments)
    try:
        for idx, seg in enumerate(vad_segments, start=1):
            s_idx = max(0, int(round(seg["start"] * 16000)))
            e_idx = min(len(audio_16k), int(round(seg["end"] * 16000)))
            piece = audio_16k[s_idx:e_idx]
            if len(piece) < 1600:
                texts.append("")
                continue
            segments_iter, info = model.transcribe(
                piece,
                language=fw_lang,
                task="transcribe",
                beam_size=5,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
                vad_filter=False,
            )
            text = "".join(s.text for s in segments_iter).strip()
            texts.append(text)
            if langs_out is not None:
                det = primary_language(getattr(info, "language", None)) if source_lang == "auto" else source_lang
                langs_out[idx - 1] = det or detect_script_language(text) or "ja"
            if idx % 50 == 0 or idx == total_segs:
                print(f"[asr] processed {idx}/{total_segs} chunks", flush=True)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return texts


def _split_mid_low_energy(piece: np.ndarray, sample_rate: int = 16000) -> int:
    frame = max(1, int(0.1 * sample_rate))
    left = len(piece) // 3
    right = (2 * len(piece)) // 3
    window = piece[left:right]
    if len(window) <= frame:
        return len(piece) // 2
    energy = np.convolve(np.abs(window), np.ones(frame, dtype=np.float32), mode="valid")
    if len(energy) == 0:
        return len(piece) // 2
    return left + int(np.argmin(energy)) + frame // 2


def _transcribe_qwen3_asr(
    model_id: str,
    audio_16k: np.ndarray,
    vad_segments: list[dict[str, float]],
    *,
    batch_size: int = 8,
    source_lang: str = "auto",
    dtype_name: str = "bfloat16",
    langs_out: list[str] | None = None,
) -> tuple[list[str], int]:
    import torch
    from qwen_asr import Qwen3ASRModel

    model_dir = Path(ASR_MODEL_SPECS[model_id]["dir"])
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"ASR model '{model_id}' missing at {model_dir}. Run setup.ps1 first.")

    batch_size = max(1, int(batch_size))
    use_cuda = torch.cuda.is_available()
    dtype = _torch_dtype_from_name(torch, dtype_name) if use_cuda else torch.float32
    model = Qwen3ASRModel.from_pretrained(
        str(model_dir),
        dtype=dtype,
        device_map="cuda:0" if use_cuda else "cpu",
        max_inference_batch_size=batch_size,
        max_new_tokens=256,
        local_files_only=True,
    )

    chunks: list[tuple[np.ndarray, int]] = []
    valid_indices: list[int] = []
    for idx, seg in enumerate(vad_segments):
        s_idx = max(0, int(round(seg["start"] * 16000)))
        e_idx = min(len(audio_16k), int(round(seg["end"] * 16000)))
        piece = audio_16k[s_idx:e_idx]
        if len(piece) >= 1600:
            chunks.append((piece, 16000))
            valid_indices.append(idx)

    texts = [""] * len(vad_segments)
    if langs_out is not None:
        langs_out[:] = [source_lang if source_lang != "auto" else ""] * len(vad_segments)
    qwen_lang_name = _QWEN_LANG_MAP.get(source_lang)
    degenerate_retries = 0
    try:
        for offset in range(0, len(chunks), batch_size):
            batch_audio = chunks[offset : offset + batch_size]
            max_dur = max(len(clip) / 16000.0 for clip, _ in batch_audio)
            model.max_new_tokens = compute_qwen_token_budget(max_dur, min_tokens=48, max_tokens=256)
            lang_arg = [qwen_lang_name] * len(batch_audio) if qwen_lang_name else None
            results = model.transcribe(audio=batch_audio, language=lang_arg)
            for j, item in enumerate(results):
                piece = batch_audio[j][0]
                text = clean_qwen_artifacts(item.text or "")
                det_lang = (
                    source_lang
                    if source_lang != "auto"
                    else (primary_language(getattr(item, "language", None)) or detect_script_language(text) or "ja")
                )
                expected_mismatch = script_mismatch(text, det_lang) if det_lang in _QWEN_LANG_MAP else None
                if text and (is_repetitive(text) or expected_mismatch):
                    if len(piece) >= 48000:
                        degenerate_retries += 1
                        cut = _split_mid_low_energy(piece, 16000)
                        halves = [(piece[:cut], 16000), (piece[cut:], 16000)]
                        model.max_new_tokens = compute_qwen_token_budget(
                            max(len(halves[0][0]), len(halves[1][0])) / 16000.0,
                            min_tokens=32,
                            max_tokens=160,
                        )
                        try:
                            retry_arg = [qwen_lang_name, qwen_lang_name] if qwen_lang_name else None
                            retry_res = model.transcribe(audio=halves, language=retry_arg)
                            good_parts = []
                            for r in retry_res:
                                cand = clean_qwen_artifacts(r.text or "")
                                r_lang = (
                                    source_lang
                                    if source_lang != "auto"
                                    else (primary_language(getattr(r, "language", None)) or detect_script_language(cand) or det_lang)
                                )
                                if cand and not is_repetitive(cand) and not script_mismatch(cand, r_lang):
                                    good_parts.append(cand)
                            text = " ".join(good_parts)
                        except Exception:
                            text = ""
                    else:
                        text = ""
                seg_pos = valid_indices[offset + j]
                texts[seg_pos] = text
                if langs_out is not None:
                    langs_out[seg_pos] = det_lang
            done_chunks = min(len(chunks), offset + len(batch_audio))
            if done_chunks % 50 < batch_size or done_chunks == len(chunks):
                print(f"[asr] processed {done_chunks}/{len(chunks)} chunks", flush=True)
    finally:
        del model
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
    return texts, degenerate_retries


def _align_qwen3_chunks(
    audio_16k: np.ndarray,
    jobs: Sequence[tuple[int, float, float, str, str]],
    *,
    batch_size: int = 8,
    dtype_name: str = "bfloat16",
) -> dict[int, list[tuple[str, float, float]]]:
    if not jobs or not has_asr_model("qwen3-aligner"):
        return {}

    import torch
    from qwen_asr import Qwen3ForcedAligner

    batch_size = max(1, int(batch_size))
    use_cuda = torch.cuda.is_available()
    dtype = _torch_dtype_from_name(torch, dtype_name) if use_cuda else torch.float32
    aligner = Qwen3ForcedAligner.from_pretrained(
        str(ASR_MODEL_SPECS["qwen3-aligner"]["dir"]),
        dtype=dtype,
        device_map="cuda:0" if use_cuda else "cpu",
        local_files_only=True,
    )

    alignments: dict[int, list[tuple[str, float, float]]] = {}
    try:
        for offset in range(0, len(jobs), batch_size):
            batch = jobs[offset : offset + batch_size]
            audio_batch = []
            text_batch = []
            lang_batch = []
            valid_jobs: list[tuple[int, float, float, str, str]] = []
            for seg_idx, seg_s, seg_e, seg_text, seg_lang in batch:
                s_idx = max(0, int(round(seg_s * 16000)))
                e_idx = min(len(audio_16k), int(round(seg_e * 16000)))
                piece = audio_16k[s_idx:e_idx]
                if len(piece) < 1600 or not seg_text.strip():
                    continue
                q_lang = _QWEN_LANG_MAP.get(seg_lang) or _QWEN_LANG_MAP.get(detect_script_language(seg_text)) or "Japanese"
                audio_batch.append((piece, 16000))
                text_batch.append(seg_text)
                lang_batch.append(q_lang)
                valid_jobs.append((seg_idx, seg_s, seg_e, seg_text, q_lang))
            if not valid_jobs:
                continue
            try:
                batch_res = aligner.align(audio=audio_batch, text=text_batch, language=lang_batch)
                for (seg_idx, seg_s, _seg_e, _, _), res in zip(valid_jobs, batch_res):
                    alignments[seg_idx] = [
                        (item.text, seg_s + float(item.start_time), seg_s + float(item.end_time))
                        for item in res
                    ]
            except Exception:
                for (seg_idx, seg_s, _seg_e, seg_text, q_lang), aud in zip(valid_jobs, audio_batch):
                    try:
                        res = aligner.align(audio=aud, text=seg_text, language=q_lang)[0]
                        alignments[seg_idx] = [
                            (item.text, seg_s + float(item.start_time), seg_s + float(item.end_time))
                            for item in res
                        ]
                    except Exception:
                        continue
    finally:
        del aligner
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
    return alignments


def _load_mono_16k(path: Path) -> np.ndarray:
    audio_np, sr = sf.read(str(path), dtype="float32")
    if audio_np.ndim == 2:
        audio_np = audio_np.mean(axis=1, dtype=np.float32)
    if sr != 16000:
        raise ValueError(f"Expected 16000 Hz WAV, got {sr} Hz: {path}")
    return audio_np


def run_asr_stage(
    vocal_wav: Path,
    segments_out: Path,
    src_srt_out: Path,
    audit_out: Path,
    *,
    raw_16k_wav: Path | None = None,
    profile_name: str | None = None,
    backend: str | None = None,
    source_lang: str = "auto",
    glossary_path: Path | None = None,
    batch_size: int = 8,
    max_cue_chars: int = 38,
    use_aligner: bool | None = None,
) -> dict[str, Any]:
    configure_env()
    register_cuda_dlls()
    profile = get_active_profile(profile_name)
    flags = resolve_runtime_flags(profile)
    chosen_backend = backend or profile.offline_asr
    if chosen_backend not in ASR_BACKENDS:
        raise ValueError(f"Unsupported ASR backend: {chosen_backend!r}")
    batch_size = max(1, int(batch_size))
    norm_source = (source_lang or "auto").strip().lower()
    if norm_source not in SOURCE_LANGS:
        raise ValueError(f"Unsupported source_lang: {source_lang!r}")

    vocal_np = _load_mono_16k(vocal_wav)
    vocal_vad = detect_speech_chunks(vocal_np, sample_rate=16000)

    if raw_16k_wav is not None and raw_16k_wav.is_file():
        asr_audio = _load_mono_16k(raw_16k_wav)
        raw_vad = detect_speech_chunks(asr_audio, sample_rate=16000)
        vad_segments = merge_vad_intervals(vocal_vad, raw_vad)
        vad_source = "union(vocals+raw)"
    else:
        asr_audio = vocal_np
        vad_segments = vocal_vad
        vad_source = "vocals_only"

    degenerate_retries = 0
    detected_langs: list[str] = [norm_source if norm_source != "auto" else "ja"] * len(vad_segments)
    if chosen_backend.startswith("qwen3"):
        raw_texts, degenerate_retries = _transcribe_qwen3_asr(
            chosen_backend,
            asr_audio,
            vad_segments,
            batch_size=batch_size,
            source_lang=norm_source,
            dtype_name=str(flags["torch_dtype"]),
            langs_out=detected_langs,
        )
    else:
        raw_texts = _transcribe_faster_whisper(
            chosen_backend,
            asr_audio,
            vad_segments,
            source_lang=norm_source,
            device=str(flags["device"]),
            compute_type=str(flags["whisper_compute_type"]),
            langs_out=detected_langs,
        )

    blacklist = _load_blacklist(glossary_path)
    segments: list[dict[str, Any]] = []
    cues: list[Cue] = []
    dropped: list[dict[str, Any]] = []
    flagged: list[dict[str, Any]] = []
    kept_candidates: list[tuple[dict[str, float], str, str, list[str], str]] = []

    for vad_seg, raw_text, seg_lang in zip(vad_segments, raw_texts, detected_langs):
        eff_lang = seg_lang if seg_lang in _QWEN_LANG_MAP else (detect_script_language(raw_text) or "ja")
        cleaned, c_flags = clean_source_text(raw_text, lang=eff_lang, blacklist=blacklist)
        if not cleaned:
            dropped.append(
                {
                    "start": round(vad_seg["start"], 3),
                    "end": round(vad_seg["end"], 3),
                    "raw_src": raw_text,
                    "lang": eff_lang,
                    "reasons": c_flags,
                }
            )
            continue
        kept_candidates.append((vad_seg, raw_text, cleaned, c_flags, eff_lang))

    want_align = profile.use_aligner if use_aligner is None else bool(use_aligner)
    alignments: dict[int, list[tuple[str, float, float]]] = {}
    aligner_used = bool(
        chosen_backend.startswith("qwen3") and want_align and kept_candidates and has_asr_model("qwen3-aligner")
    )
    if aligner_used:
        align_jobs = [
            (idx, vad_seg["start"], vad_seg["end"], cleaned, eff_lang)
            for idx, (vad_seg, _raw_text, cleaned, _flags, eff_lang) in enumerate(kept_candidates)
        ]
        alignments = _align_qwen3_chunks(
            asr_audio, align_jobs, batch_size=batch_size, dtype_name=str(flags["torch_dtype"])
        )

    aligned_cues = 0
    for idx, (vad_seg, raw_text, cleaned, c_flags, eff_lang) in enumerate(kept_candidates):
        seg_start = vad_seg["start"]
        seg_end = vad_seg["end"]
        seg_align = alignments.get(idx, [])
        if seg_align:
            aligned_cues += 1
            raw_s = min(item[1] for item in seg_align)
            raw_e = max(item[2] for item in seg_align)
            tight_s = max(seg_start, min(seg_end - 0.15, raw_s - 0.08))
            tight_e = min(seg_end, max(tight_s + 0.15, raw_e + 0.16))
            if eff_lang in ("ja", "zh"):
                parts = split_long_cue_aligned(tight_s, tight_e, cleaned, seg_align, max_chars=max_cue_chars)
            else:
                parts = split_long_cue(tight_s, tight_e, cleaned, max_chars=max_cue_chars, lang=eff_lang)
        else:
            parts = split_long_cue(seg_start, seg_end, cleaned, max_chars=max_cue_chars, lang=eff_lang)

        for p_start, p_end, p_text in parts:
            cue_id = len(cues) + 1
            s_r = round(p_start, 3)
            e_r = round(p_end, 3)
            segments.append(
                {"id": cue_id, "start": s_r, "end": e_r, "src": p_text, "lang": eff_lang, "raw_src": raw_text, "flags": c_flags}
            )
            if c_flags:
                flagged.append({"id": cue_id, "flags": c_flags, "src": p_text, "lang": eff_lang})
            cues.append(Cue(index=cue_id, start=s_r, end=e_r, text=p_text))

    segments_out.parent.mkdir(parents=True, exist_ok=True)
    segments_out.write_text(json.dumps(segments, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_srt(src_srt_out, cues)

    audit = {
        "hardware_profile": profile.id,
        "backend": chosen_backend,
        "source_lang": norm_source,
        "vad_source": vad_source,
        "vad_chunks": len(vad_segments),
        "kept_cues": len(cues),
        "dropped_count": len(dropped),
        "dropped": dropped,
        "flagged_count": len(flagged),
        "flagged": flagged,
        "aligner_used": aligner_used,
        "aligned_cues": aligned_cues,
        "degenerate_retries": degenerate_retries,
    }
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    audit_out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2: Silero VAD + Multi-language ASR.")
    parser.add_argument("--vocal-wav", required=True, type=Path)
    parser.add_argument("--raw-16k-wav", type=Path, default=None)
    parser.add_argument("--segments-out", required=True, type=Path)
    parser.add_argument("--src-srt-out", required=True, type=Path)
    parser.add_argument("--audit-out", required=True, type=Path)
    parser.add_argument("--profile", default="auto")
    parser.add_argument("--asr", choices=ASR_BACKENDS, default=None)
    parser.add_argument("--source-lang", choices=SOURCE_LANGS, default="auto")
    parser.add_argument("--glossary", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--no-align", action="store_true")
    args = parser.parse_args()

    audit = run_asr_stage(
        args.vocal_wav,
        args.segments_out,
        args.src_srt_out,
        args.audit_out,
        raw_16k_wav=args.raw_16k_wav,
        profile_name=args.profile,
        backend=args.asr,
        source_lang=args.source_lang,
        glossary_path=args.glossary,
        batch_size=args.batch_size,
        use_aligner=False if args.no_align else None,
    )
    print(f"ASR ({audit['backend']}) complete: {audit['vad_chunks']} VAD chunks -> {audit['kept_cues']} cues")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
