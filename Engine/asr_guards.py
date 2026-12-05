"""Shared Qwen3-ASR token budgeting, artifact cleanup, and degeneracy guards."""

from __future__ import annotations

import math
import re

TOKENS_PER_SECOND = 13
TOKEN_MARGIN = 32

_INVISIBLE_UNICODE_RE = re.compile(r"[\u200B\u200C\u200D\u2060\uFEFF]")
_ZERO_ARTIFACT_RE = re.compile(r"(^|\s)0{3,}(?=\s|$)")
_DOTS_RUN_RE = re.compile(r"\.{4,}")
_JP_PERIOD_RUN_RE = re.compile(r"。{3,}")
_ELLIPSIS_RUN_RE = re.compile(r"…{3,}")
_MIXED_BANG_RE = re.compile(r"[!?！？]{5,}")
_REPEAT_BANG_RE = re.compile(r"([!?！？])\1{2,}")
_REPEAT_COMMA_RE = re.compile(r"([,，;；:：、])\1+")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_REPEATED_UNIT_RE = re.compile(r"(.{1,40}?)\1{3,}", re.S)


def compute_qwen_token_budget(
    duration_sec: float,
    *,
    min_tokens: int = 32,
    max_tokens: int = 256,
) -> int:
    """Scale Qwen3-ASR max_new_tokens with clip duration to abort runaway loops early."""
    dur = max(0.0, float(duration_sec))
    budget = int(math.ceil(dur * TOKENS_PER_SECOND)) + TOKEN_MARGIN
    return max(min_tokens, min(max_tokens, budget))


def primary_language(raw_lang: str | None) -> str:
    """Resolve Qwen3-ASR single or code-switched tags ('Japanese,English') to 'ja'|'ko'|'zh'|'en'|''."""
    if not raw_lang:
        return ""
    for part in str(raw_lang).split(","):
        val = part.strip().lower()
        if not val:
            continue
        if val in ("ja", "jp", "japanese") or val.startswith("ja") or val.startswith("japanese"):
            return "ja"
        if val in ("ko", "kr", "korean") or val.startswith("ko") or val.startswith("korean"):
            return "ko"
        if (
            val in ("zh", "cn", "zh-cn", "zh-tw", "chinese", "mandarin", "cantonese", "yue")
            or val.startswith("zh")
            or val.startswith("chinese")
        ):
            return "zh"
        if val in ("en", "english") or val.startswith("en") or val.startswith("english"):
            return "en"
        return ""
    return ""


def _count_scripts(text: str) -> tuple[int, int, int, int]:
    """Return (han, kana, hangul, latin) character counts."""
    han = 0
    kana = 0
    hangul = 0
    latin = 0
    for ch in text or "":
        code = ord(ch)
        if 0x4E00 <= code <= 0x9FFF:
            han += 1
        elif (0x3040 <= code <= 0x309F) or (0x30A0 <= code <= 0x30FF):
            kana += 1
        elif (0xAC00 <= code <= 0xD7AF) or (0x1100 <= code <= 0x11FF) or (0x3130 <= code <= 0x318F):
            hangul += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            latin += 1
    return han, kana, hangul, latin


def detect_script_language(text: str) -> str:
    """Infer 'ko' | 'ja' | 'zh' | 'en' | '' from dominant Unicode script."""
    han, kana, hangul, latin = _count_scripts(text)
    if hangul > 0 and hangul >= kana:
        return "ko"
    if kana > 0:
        return "ja"
    if han > 0:
        return "zh"
    if latin > 0:
        return "en"
    return ""


def has_cjk_or_hangul(text: str) -> bool:
    """Return True if text contains any Japanese Kana, CJK Han, or Korean Hangul characters."""
    han, kana, hangul, _ = _count_scripts(text)
    return (han + kana + hangul) > 0


def strip_invisible_unicode(text: str) -> str:
    """Remove zero-width/BOM format chars (ZWSP/ZWNJ/ZWJ/WJ/FEFF) invisible to .strip()."""
    return _INVISIBLE_UNICODE_RE.sub("", text or "")


def _trim_mixed_bang(match: re.Match[str]) -> str:
    chars = list(match.group(0))
    first = chars[0]
    second = next((ch for ch in chars if ch != first), first)
    return f"{first}{second}"


def clean_qwen_artifacts(text: str) -> str:
    """Normalize Qwen ASR zero-artifacts, invisible unicode, and runaway punctuation without touching kana."""
    cleaned = strip_invisible_unicode(text)
    cleaned = _ZERO_ARTIFACT_RE.sub(r"\1", cleaned)
    cleaned = _DOTS_RUN_RE.sub("...", cleaned)
    cleaned = _JP_PERIOD_RUN_RE.sub("……", cleaned)
    cleaned = _ELLIPSIS_RUN_RE.sub("……", cleaned)
    cleaned = _MIXED_BANG_RE.sub(_trim_mixed_bang, cleaned)
    cleaned = _REPEAT_BANG_RE.sub(r"\1\1", cleaned)
    cleaned = _REPEAT_COMMA_RE.sub(r"\1", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def is_repetitive(text: str, *, min_chars: int = 36, coverage: float = 0.5) -> bool:
    """Detect degenerate phrase/token loops covering >= coverage of normalized alnum/CJK chars."""
    norm = "".join(ch for ch in (text or "").lower() if ch.isalnum())
    if len(norm) < min_chars:
        return False
    longest = max((m.end() - m.start() for m in _REPEATED_UNIT_RE.finditer(norm)), default=0)
    return longest >= coverage * len(norm)


def script_mismatch(text: str, expected_iso: str) -> str | None:
    """Catch severe script mismatches (e.g. Qwen3-ASR emitting Chinese for Japanese/Korean audio)."""
    han, kana, hangul, latin = _count_scripts(text)
    cjk = han + kana
    if expected_iso == "ja":
        if cjk >= 8 and (kana / cjk) < 0.08:
            return "chinese_script_mismatch"
        if hangul >= 4 and kana == 0:
            return "hangul_script_mismatch"
        if latin >= 12 and cjk == 0:
            return "latin_script_mismatch"
    elif expected_iso == "ko":
        if kana >= 4 and hangul == 0:
            return "kana_script_mismatch"
        if han >= 8 and hangul < 2:
            return "chinese_script_mismatch"
        if latin >= 12 and hangul == 0:
            return "latin_script_mismatch"
    elif expected_iso == "zh":
        if kana >= 4:
            return "kana_script_mismatch"
        if hangul >= 4:
            return "hangul_script_mismatch"
        if latin >= 12 and han == 0:
            return "latin_script_mismatch"
    elif expected_iso == "en":
        if (han + kana + hangul) >= 8 and latin < 4:
            return "cjk_script_mismatch"
    return None
