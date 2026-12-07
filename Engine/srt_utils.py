"""SRT parsing/writing, Japanese text cleanup, sentence-boundary splitting, and MKV muxing."""

from __future__ import annotations

from dataclasses import dataclass, field
import html
from pathlib import Path
import re
import subprocess
from typing import Any, Sequence

from Engine.asr_guards import clean_qwen_artifacts, is_repetitive, strip_invisible_unicode

DEFAULT_BLACKLIST = (
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "ご視聴いただきありがとうございました",
    "チャンネル登録",
    "高評価お願い",
    "字幕作成",
    "MBCニュース",
    "お疲れ様でした",
    "おやすみなさい",
)

DEFAULT_KO_BLACKLIST = (
    "시청해 주셔서 감사합니다",
    "시청해주셔서 감사합니다",
    "구독과 좋아요",
    "좋아요와 구독",
    "자막 제공",
    "자막 제작",
    "MBC 뉴스",
    "다음 영상에서 만나요",
)

DEFAULT_ZH_BLACKLIST = (
    "感谢观看",
    "感謝觀看",
    "谢谢观看",
    "謝謝觀看",
    "请订阅",
    "請訂閱",
    "点赞订阅",
    "點讚訂閱",
    "字幕由",
    "中文字幕",
)

DEFAULT_EN_BLACKLIST = (
    "thank you for watching",
    "thanks for watching",
    "subscribe",
    "like and subscribe",
    "see you next time",
    "subtitles by",
    "captions by",
)

_JP_PUNCT_STRIP = "。、！？…♪～!?.「」『』()（）・ \t\r\n"
_JP_SENTENCE_SPLIT_RE = re.compile(r"[^。！？…]+[。！？…]*")
_SPACED_SENTENCE_SPLIT_RE = re.compile(r"[^.!?。！？…]+[.!?。！？…]*")
_HAS_SPEECH_CHAR_RE = re.compile(
    r"[\u3041-\u3062\u3064-\u3096\u30A1-\u30C2\u30C4-\u30FA\u4E00-\u9FFF\uAC00-\uD7AF0-9A-Za-z]"
)
_SINGLE_CHAR_RUN_RE = re.compile(r"([\u3041-\u3096\u30A1-\u30FAー])\1{4,}")
_TWO_CHAR_RUN_RE = re.compile(r"([\u3041-\u3096\u30A1-\u30FA]{2})\1{4,}")
_SRT_TIME_RE = re.compile(
    r"^\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})"
)


@dataclass
class Cue:
    """One timed subtitle line."""

    index: int
    start: float
    end: float
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


def format_timestamp(seconds: float) -> str:
    """Format seconds as SRT timestamp HH:MM:SS,mmm."""
    total_ms = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def parse_timestamp(ts: str) -> float:
    """Parse HH:MM:SS,mmm (or .mmm) into seconds."""
    match = re.match(r"^\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})\s*$", ts)
    if not match:
        raise ValueError(f"Invalid SRT timestamp: {ts!r}")
    h, m, s, ms = (int(part) for part in match.groups())
    return h * 3600.0 + m * 60.0 + s + ms / 1000.0


def read_srt(path: Path) -> list[Cue]:
    """Read UTF-8 (with or without BOM) SRT file into Cue list."""
    raw = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n[ \t]*\n+", raw.strip()) if raw.strip() else []
    cues: list[Cue] = []
    for block in blocks:
        lines = [line.rstrip() for line in block.split("\n") if line.strip() != ""]
        if not lines:
            continue
        time_line_idx = 1 if len(lines) >= 2 and _SRT_TIME_RE.match(lines[1]) else 0
        match = _SRT_TIME_RE.match(lines[time_line_idx])
        if not match:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = (int(g) for g in match.groups())
        start = h1 * 3600.0 + m1 * 60.0 + s1 + ms1 / 1000.0
        end = h2 * 3600.0 + m2 * 60.0 + s2 + ms2 / 1000.0
        text = strip_invisible_unicode("\n".join(lines[time_line_idx + 1 :])).strip()
        if not text:
            continue
        cues.append(Cue(index=len(cues) + 1, start=start, end=max(end, start + 0.05), text=text))
    return cues


_VTT_TIME_RE = re.compile(
    r"^\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})\.(\d{3})(?:\s.*)?$"
)
_VTT_TAG_RE = re.compile(r"<[^>]+>")
_ASS_TIME_RE = re.compile(r"^\s*(\d+):(\d{1,2}):(\d{1,2})[.,](\d{1,2})\s*$")
_ASS_DRAWING_RE = re.compile(
    r"\{[^}]*\\p[1-9]\d*(?=[\\}])[^}]*\}.*?(?:\{[^}]*\\p0(?=[\\}])[^}]*\}|$)",
    re.DOTALL,
)
_ASS_OVERRIDE_RE = re.compile(r"\{[^}]*\}")
_ASS_BREAK_RE = re.compile(r"\\[Nn]")


def _parse_ass_timestamp(ts: str) -> float | None:
    m = _ASS_TIME_RE.match(ts or "")
    if not m:
        return None
    h, m_, s, cs = (int(g) for g in m.groups())
    centis = cs * 10 if len(ts.strip().split(".")[-1].split(",")[-1]) == 1 else cs
    return h * 3600.0 + m_ * 60.0 + s + centis / 100.0


def read_vtt(path: Path) -> list[Cue]:
    """Read WebVTT subtitle file into normalized Cue list."""
    raw = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n[ \t]*\n+", raw.strip()) if raw.strip() else []
    cues: list[Cue] = []
    for block in blocks:
        lines = [line.rstrip() for line in block.split("\n") if line.strip() != ""]
        if not lines:
            continue
        head = lines[0].strip().upper()
        if head.startswith("WEBVTT") or head.startswith("NOTE") or head.startswith("STYLE") or head.startswith("REGION"):
            continue
        time_line_idx = 1 if len(lines) >= 2 and _VTT_TIME_RE.match(lines[1]) else 0
        m = _VTT_TIME_RE.match(lines[time_line_idx])
        if not m:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = m.groups()
        start = int(h1 or 0) * 3600.0 + int(m1) * 60.0 + int(s1) + int(ms1) / 1000.0
        end = int(h2 or 0) * 3600.0 + int(m2) * 60.0 + int(s2) + int(ms2) / 1000.0
        body = "\n".join(lines[time_line_idx + 1 :])
        body = _VTT_TAG_RE.sub("", body)
        body = strip_invisible_unicode(html.unescape(body)).strip()
        if not body:
            continue
        cues.append(Cue(index=len(cues) + 1, start=start, end=max(end, start + 0.05), text=body))
    return cues


def read_ass(path: Path) -> list[Cue]:
    """Read ASS/SSA subtitle file into normalized Cue list."""
    raw = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    in_events = False
    format_cols: list[str] = ["layer", "start", "end", "style", "name", "marginl", "marginr", "marginv", "effect", "text"]
    cues: list[Cue] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(";"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            in_events = stripped.lower() == "[events]"
            continue
        if not in_events:
            continue
        if stripped.lower().startswith("format:"):
            cols = [c.strip().lower() for c in stripped.split(":", 1)[1].split(",")]
            if "text" in cols and "start" in cols and "end" in cols:
                format_cols = cols
            continue
        if not stripped.lower().startswith("dialogue:"):
            continue
        payload = stripped.split(":", 1)[1]
        parts = [p.strip() for p in payload.split(",", len(format_cols) - 1)]
        if len(parts) < len(format_cols):
            continue
        row = dict(zip(format_cols, parts))
        start = _parse_ass_timestamp(row.get("start", ""))
        end = _parse_ass_timestamp(row.get("end", ""))
        if start is None or end is None:
            continue
        body = _ASS_DRAWING_RE.sub("", row.get("text", ""))
        body = _ASS_OVERRIDE_RE.sub("", body)
        body = _ASS_BREAK_RE.sub("\n", body).replace("\\h", " ")
        body = strip_invisible_unicode(body).strip()
        if not body:
            continue
        cues.append(Cue(index=len(cues) + 1, start=start, end=max(end, start + 0.05), text=body))
    return cues


def read_subtitle_file(path: Path) -> list[Cue]:
    """Read .srt, .vtt, .ass, or .ssa subtitle file into sequential Cue list."""
    suffix = path.suffix.lower()
    if suffix == ".srt":
        return read_srt(path)
    if suffix == ".vtt":
        return read_vtt(path)
    if suffix in (".ass", ".ssa"):
        return read_ass(path)
    raise ValueError(f"Unsupported subtitle format: {path.suffix!r} ({path})")


def write_srt(path: Path, cues: Sequence[Cue]) -> None:
    """Write cues to UTF-8 SRT file with sequential 1-based numbering."""
    path.parent.mkdir(parents=True, exist_ok=True)
    parts: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        start_ts = format_timestamp(cue.start)
        end_ts = format_timestamp(max(cue.end, cue.start + 0.05))
        body = cue.text.strip()
        parts.append(f"{idx}\n{start_ts} --> {end_ts}\n{body}")
    payload = "\n\n".join(parts) + ("\n" if parts else "")
    path.write_text(payload, encoding="utf-8")


def build_bilingual_cues(
    src_cues: Sequence[Cue],
    tgt_cues: Sequence[Cue],
    *,
    translated_first: bool = True,
) -> list[Cue]:
    """Combine 1-to-1 aligned source and translated cues into bilingual cues."""
    if len(src_cues) != len(tgt_cues):
        raise ValueError(
            f"Cannot build bilingual cues: cue count mismatch ({len(src_cues)} source vs {len(tgt_cues)} target)."
        )
    merged: list[Cue] = []
    for idx, (src_cue, tgt_cue) in enumerate(zip(src_cues, tgt_cues), start=1):
        src_span = (format_timestamp(src_cue.start), format_timestamp(src_cue.end))
        tgt_span = (format_timestamp(tgt_cue.start), format_timestamp(tgt_cue.end))
        if src_span != tgt_span:
            raise ValueError(
                f"Cannot build bilingual cues: timestamp mismatch at cue {idx} ({src_span} vs {tgt_span})."
            )
        src_text = src_cue.text.strip()
        tgt_text = tgt_cue.text.strip()
        if src_text and tgt_text and src_text != tgt_text:
            body = f"{tgt_text}\n{src_text}" if translated_first else f"{src_text}\n{tgt_text}"
        else:
            body = tgt_text or src_text
        merged.append(
            Cue(
                index=idx,
                start=tgt_cue.start,
                end=max(tgt_cue.end, tgt_cue.start + 0.05),
                text=body,
            )
        )
    return merged


def write_bilingual_srt(
    path: Path,
    src_cues: Sequence[Cue],
    tgt_cues: Sequence[Cue],
    *,
    translated_first: bool = True,
) -> list[Cue]:
    """Write a 1-to-1 aligned bilingual UTF-8 SRT file and return the written cues."""
    cues = build_bilingual_cues(src_cues, tgt_cues, translated_first=translated_first)
    write_srt(path, cues)
    return cues


def clean_japanese_text(text: str, blacklist: Sequence[str] = ()) -> tuple[str, list[str]]:
    """Remove Whisper/Qwen hallucinations and runaway character loops without altering real words."""
    flags: list[str] = []
    cleaned = clean_qwen_artifacts(re.sub(r"\s+", " ", text).strip())
    if not cleaned:
        return "", ["empty"]

    combined_blacklist = list(DEFAULT_BLACKLIST)
    for item in blacklist:
        if item and item not in combined_blacklist:
            combined_blacklist.append(item)

    core = cleaned.strip(_JP_PUNCT_STRIP)
    for phrase in combined_blacklist:
        phrase_core = phrase.strip(_JP_PUNCT_STRIP)
        if not phrase_core:
            continue
        if core == phrase_core or (len(phrase_core) >= 6 and phrase_core in core and len(core) <= len(phrase_core) + 6):
            return "", ["hallucination_blacklist"]

    collapsed = _SINGLE_CHAR_RUN_RE.sub(lambda m: f"{m.group(1) * 2}っ…", cleaned)
    collapsed = _TWO_CHAR_RUN_RE.sub(lambda m: f"{m.group(1) * 2}…", collapsed)
    if collapsed != cleaned:
        flags.append("collapsed_repetition")
        cleaned = collapsed

    if is_repetitive(cleaned):
        return "", ["degenerate_repetition"]

    if not _HAS_SPEECH_CHAR_RE.search(cleaned):
        return "", ["non_speech"]

    return cleaned, flags


def clean_source_text(
    text: str,
    lang: str = "ja",
    blacklist: Sequence[str] = (),
) -> tuple[str, list[str]]:
    """Clean ASR output for JA/KO/ZH/EN by removing artifacts, hallucinations, and runaway loops."""
    norm_lang = (lang or "ja").strip().lower()
    if norm_lang == "ja":
        return clean_japanese_text(text, blacklist=blacklist)

    cleaned = clean_qwen_artifacts(re.sub(r"\s+", " ", text or "").strip())
    if not cleaned:
        return "", ["empty"]

    if norm_lang == "ko":
        lang_bl = list(DEFAULT_KO_BLACKLIST)
    elif norm_lang == "zh":
        lang_bl = list(DEFAULT_ZH_BLACKLIST)
    else:
        lang_bl = list(DEFAULT_EN_BLACKLIST)
    for item in blacklist:
        if item and item not in lang_bl:
            lang_bl.append(item)

    core = cleaned.strip(_JP_PUNCT_STRIP + ",;:\"'[]")
    core_low = core.lower()
    for phrase in lang_bl:
        p_core = phrase.strip(_JP_PUNCT_STRIP + ",;:\"'[]").lower()
        if not p_core:
            continue
        if core_low == p_core or (len(p_core) >= 6 and p_core in core_low and len(core_low) <= len(p_core) + 8):
            return "", ["hallucination_blacklist"]

    if is_repetitive(cleaned):
        return "", ["degenerate_repetition"]

    if not _HAS_SPEECH_CHAR_RE.search(cleaned):
        return "", ["non_speech"]

    return cleaned, []


def split_long_cue(
    start: float,
    end: float,
    text: str,
    max_chars: int = 38,
    *,
    lang: str = "ja",
) -> list[tuple[float, float, str]]:
    """Split long cues ONLY at sentence punctuation without chopping mid-word."""
    cleaned = text.strip()
    if not cleaned:
        return []
    norm_lang = (lang or "ja").strip().lower()
    eff_max = max_chars if norm_lang in ("ja", "zh") else max(max_chars, 68)
    if len(cleaned) <= eff_max:
        return [(start, end, cleaned)]

    split_re = _JP_SENTENCE_SPLIT_RE if norm_lang in ("ja", "zh") else _SPACED_SENTENCE_SPLIT_RE
    clauses = [m.group(0).strip() for m in split_re.finditer(cleaned) if m.group(0).strip()]
    if len(clauses) <= 1:
        # No internal sentence delimiter: preserve intact rather than chopping mid-word.
        return [(start, end, cleaned)]

    joiner = "" if norm_lang in ("ja", "zh") else " "
    grouped: list[str] = []
    buf = ""
    for clause in clauses:
        if buf and len(buf) + len(joiner) + len(clause) > eff_max:
            grouped.append(buf)
            buf = clause
        else:
            buf = f"{buf}{joiner}{clause}" if buf else clause
    if buf:
        grouped.append(buf)

    if len(grouped) <= 1:
        return [(start, end, cleaned)]

    total_chars = sum(len(part) for part in grouped)
    total_dur = max(0.1 * len(grouped), end - start)
    cursor = start
    result: list[tuple[float, float, str]] = []
    for idx, part in enumerate(grouped):
        if idx == len(grouped) - 1:
            part_end = max(cursor + 0.05, end)
        else:
            share = total_dur * (len(part) / total_chars)
            part_end = cursor + max(0.1, share)
        result.append((cursor, part_end, part))
        cursor = part_end
    return result


def wrap_vietnamese_cue(text: str, max_line_chars: int = 42, max_lines: int = 2) -> str:
    """Wrap a single subtitle cue cleanly across balanced lines without splitting words or dropping text."""
    single = re.sub(r"\s+", " ", strip_invisible_unicode(text)).strip()
    if not single or len(single) <= max_line_chars or max_lines <= 1:
        return single

    words = single.split(" ")
    if len(words) <= 1:
        return single

    if max_lines == 2:
        best_split = -1
        best_score = float("inf")
        mid = len(single) / 2.0
        for idx in range(1, len(words)):
            left = " ".join(words[:idx])
            right = " ".join(words[idx:])
            max_side = max(len(left), len(right))
            over = max(0, len(left) - max_line_chars) + max(0, len(right) - max_line_chars)
            score = over * 1000.0 + abs(len(left) - mid) + max_side * 0.1
            if score < best_score:
                best_score = score
                best_split = idx
        if best_split > 0:
            return f"{' '.join(words[:best_split])}\n{' '.join(words[best_split:])}"

    lines: list[str] = []
    cur = ""
    for word in words:
        if not cur:
            cur = word
        elif len(cur) + 1 + len(word) <= max_line_chars or len(lines) >= max_lines - 1:
            cur = f"{cur} {word}"
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def _norm_align_chars(text: str) -> str:
    return "".join(ch for ch in (text or "").lower() if ch.isalnum())


def split_long_cue_aligned(
    seg_start: float,
    seg_end: float,
    text: str,
    aligned_items: Sequence[tuple[str, float, float]],
    max_chars: int = 38,
) -> list[tuple[float, float, str]]:
    """Split long Japanese cue at punctuation using word-level aligner spans, falling back safely."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars or not aligned_items:
        return split_long_cue(seg_start, seg_end, cleaned, max_chars=max_chars)

    clauses = [m.group(0).strip() for m in _JP_SENTENCE_SPLIT_RE.finditer(cleaned) if m.group(0).strip()]
    if len(clauses) <= 1 and "、" in cleaned:
        clauses = [m.group(0).strip() for m in re.finditer(r"[^、]+[、]*", cleaned) if m.group(0).strip()]
    if len(clauses) <= 1:
        return [(seg_start, seg_end, cleaned)]

    grouped: list[str] = []
    buf = ""
    for clause in clauses:
        if buf and len(buf) + len(clause) > max_chars:
            grouped.append(buf)
            buf = clause
        else:
            buf += clause
    if buf:
        grouped.append(buf)

    if len(grouped) <= 1:
        return [(seg_start, seg_end, cleaned)]

    # Flatten aligned items into sequential (char, start_t, end_t) stream
    stream: list[tuple[str, float, float]] = []
    for tok_text, tok_s, tok_e in aligned_items:
        norm_tok = _norm_align_chars(tok_text)
        for ch in norm_tok:
            stream.append((ch, float(tok_s), float(tok_e)))

    if not stream:
        return split_long_cue(seg_start, seg_end, cleaned, max_chars=max_chars)

    spans: list[tuple[float, float, str]] = []
    stream_pos = 0
    for part in grouped:
        norm_part = _norm_align_chars(part)
        if not norm_part:
            return split_long_cue(seg_start, seg_end, cleaned, max_chars=max_chars)
        first_s: float | None = None
        last_e: float | None = None
        for ch in norm_part:
            found_idx = -1
            limit = min(len(stream), stream_pos + 12)
            for idx in range(stream_pos, limit):
                if stream[idx][0] == ch:
                    found_idx = idx
                    break
            if found_idx == -1:
                return split_long_cue(seg_start, seg_end, cleaned, max_chars=max_chars)
            if first_s is None:
                first_s = stream[found_idx][1]
            last_e = stream[found_idx][2]
            stream_pos = found_idx + 1
        if first_s is None or last_e is None:
            return split_long_cue(seg_start, seg_end, cleaned, max_chars=max_chars)
        spans.append((first_s, last_e, part))

    # Clamp within [seg_start, seg_end] and guarantee monotonic non-overlapping cues >= 0.1s
    total_dur = max(0.1 * len(spans), seg_end - seg_start)
    clamped_end = seg_start + total_dur
    result: list[tuple[float, float, str]] = []
    cursor = seg_start
    for idx, (raw_s, raw_e, part) in enumerate(spans):
        s = cursor if idx > 0 else max(seg_start, min(raw_s, clamped_end - 0.1 * (len(spans) - idx)))
        s = max(cursor, s)
        if idx == len(spans) - 1:
            e = max(s + 0.1, clamped_end)
        else:
            next_raw_s = spans[idx + 1][0]
            mid_e = (raw_e + next_raw_s) / 2.0 if next_raw_s >= raw_e else raw_e
            max_allowed_e = clamped_end - 0.1 * (len(spans) - idx - 1)
            e = max(s + 0.1, min(mid_e, max_allowed_e))
        result.append((s, e, part))
        cursor = e
    return result


def mux_softsub(
    ffmpeg_path: Path,
    video_path: Path,
    srt_path: Path,
    out_path: Path,
    lang: str = "vie",
) -> None:
    """Losslessly mux UTF-8 SRT subtitle into MKV container without video re-encoding."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ffmpeg_path),
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(srt_path),
        "-map",
        "0:v",
        "-map",
        "0:a?",
        "-map",
        "1:0",
        "-c",
        "copy",
        "-c:s",
        "srt",
        "-metadata:s:s:0",
        f"language={lang}",
        "-disposition:s:0",
        "default",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg mux failed (exit {proc.returncode}):\n{proc.stderr[-1500:]}")
