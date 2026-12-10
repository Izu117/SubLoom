"""Stage 3: Context-aware JA/KO/ZH/EN -> 11 global languages subtitle translation via local llama-server."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any, Protocol, Sequence

from Engine.asr_guards import detect_script_language, script_mismatch, strip_invisible_unicode
from Engine.config import get_active_profile, resolve_llm_path
from Engine.hardware import resolve_runtime_flags
from Engine.llm import IncompleteResponse, llama_server
from Engine.srt_utils import Cue, read_subtitle_file, wrap_vietnamese_cue, write_srt

SOURCE_LANGS = ("auto", "ja", "ko", "zh", "en")
TARGET_LANGS = ("en", "vi", "es", "fr", "de", "pt", "id", "th", "ja", "ko", "zh")

TARGET_LANG_NAMES: dict[str, str] = {
    "en": "English",
    "vi": "Vietnamese",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "id": "Indonesian",
    "th": "Thai",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Simplified Chinese",
}

TARGET_LANG_ISO639_2: dict[str, str] = {
    "en": "eng",
    "vi": "vie",
    "es": "spa",
    "fr": "fre",
    "de": "ger",
    "pt": "por",
    "id": "ind",
    "th": "tha",
    "ja": "jpn",
    "ko": "kor",
    "zh": "chi",
}

_HAS_KANA_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]")
_HAS_HAN_RE = re.compile(r"[\u4E00-\u9FFF]")
_HAS_JP_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")
_HAS_KO_RE = re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]")
_HAS_TH_RE = re.compile(r"[\u0E00-\u0E7F]")
_VI_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđĐ]"
)
_VI_EXCLUSIVE_RE = re.compile(
    r"[ăằắẳẵặấầẩẫậđĐẻẽẹềếểễệỉĩịỏõọồốổỗộơờớởỡợủũụưừứửữựỳỷỹỵ]"
)
_EN_STOPWORDS_RE = re.compile(
    r"\b(?:the|to|me|my|you|your|is|are|was|were|be|been|have|has|do|does|did|will|would|can|could|not|this|that|it|in|on|at|for|with|from|of|and|or|but|please)\b",
    re.IGNORECASE,
)

TRANSLATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "text": {"type": "string"},
                },
                "required": ["id", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["translations"],
    "additionalProperties": False,
}

REPAIR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "id": {"type": "integer"},
        "text": {"type": "string"},
    },
    "required": ["id", "text"],
    "additionalProperties": False,
}

AUTO_GLOSSARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "theme": {"type": "string"},
        "terms": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "src": {"type": "string"},
                    "tgt": {"type": "string"},
                },
                "required": ["src", "tgt"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["theme", "terms"],
    "additionalProperties": False,
}


class JsonChatClient(Protocol):
    def ask_json(
        self,
        system_prompt: str,
        user_payload: Any,
        schema: dict[str, Any],
        *,
        tokens: int = 2048,
        temperature: float = 0.15,
    ) -> dict[str, Any]: ...


def target_no_residue_rule(target_lang: str) -> str:
    """Return a target-specific script cleanliness rule for translation prompts."""
    norm_tgt = (target_lang or "en").strip().lower()
    if norm_tgt == "ja":
        return (
            "Output 100% natural Japanese (Kanji/Hiragana/Katakana) with ZERO leftover "
            "Korean Hangul or untranslated source text."
        )
    if norm_tgt == "ko":
        return (
            "Output 100% natural Korean (Hangul) with ZERO leftover Japanese Kana, "
            "Chinese characters, or untranslated source text."
        )
    if norm_tgt == "zh":
        return (
            "Output 100% natural Simplified Chinese with ZERO leftover Japanese Kana, "
            "Korean Hangul, or untranslated source text."
        )
    if norm_tgt == "th":
        return (
            "Output 100% natural Thai script with ZERO leftover Japanese, Korean, "
            "Chinese, or untranslated source text."
        )
    if norm_tgt == "en":
        return "Output 100% English with ZERO leftover Japanese, Korean, or Chinese characters."
    tgt_name = TARGET_LANG_NAMES.get(norm_tgt, "English")
    return (
        f"Output 100% natural {tgt_name} with ZERO leftover Japanese, Korean, "
        "Chinese, or untranslated source text."
    )


def check_target_script_residue(
    text: str,
    target_lang: str,
    *,
    source_lang: str = "auto",
) -> str | None:
    """Detect forbidden source-script residue or English leakage for a given target language."""
    tgt = (target_lang or "en").strip().lower()
    src = (source_lang or "auto").strip().lower()
    if not text:
        return None

    if tgt == "ja":
        if _HAS_KO_RE.search(text):
            return "korean_residue"
        if src in ("zh", "auto") and script_mismatch(text, "ja") == "chinese_script_mismatch":
            return "chinese_residue"
        if (
            not _HAS_JP_RE.search(text)
            and len(re.findall(r"[A-Za-z]{2,}", text)) >= 3
            and _EN_STOPWORDS_RE.search(text)
        ):
            return "english_leak"
        return None

    if tgt == "ko":
        if _HAS_JP_RE.search(text):
            return "cjk_residue"
        if (
            not _HAS_KO_RE.search(text)
            and len(re.findall(r"[A-Za-z]{2,}", text)) >= 3
            and _EN_STOPWORDS_RE.search(text)
        ):
            return "english_leak"
        return None

    if tgt == "zh":
        if _HAS_KANA_RE.search(text):
            return "japanese_residue"
        if _HAS_KO_RE.search(text):
            return "korean_residue"
        if (
            not _HAS_HAN_RE.search(text)
            and len(re.findall(r"[A-Za-z]{2,}", text)) >= 3
            and _EN_STOPWORDS_RE.search(text)
        ):
            return "english_leak"
        return None

    if _HAS_JP_RE.search(text):
        return "cjk_residue"
    if _HAS_KO_RE.search(text):
        return "korean_residue"
    if tgt == "en" and _VI_EXCLUSIVE_RE.search(text):
        return "vietnamese_leak"
    if (
        tgt == "vi"
        and not _VI_DIACRITIC_RE.search(text)
        and len(re.findall(r"[A-Za-z]{2,}", text)) >= 2
        and _EN_STOPWORDS_RE.search(text)
    ):
        return "english_leak"
    if (
        tgt == "th"
        and not _HAS_TH_RE.search(text)
        and len(re.findall(r"[A-Za-z]{2,}", text)) >= 3
        and _EN_STOPWORDS_RE.search(text)
    ):
        return "english_leak"
    return None


def build_system_prompt(source_lang: str, target_lang: str) -> str:
    src_en = {
        "auto": "Japanese, Korean, Chinese, or English",
        "ja": "Japanese",
        "ko": "Korean",
        "zh": "Chinese",
        "en": "English",
    }.get(source_lang, "Japanese, Korean, Chinese, or English")
    src_vi = {
        "auto": "tiếng Nhật, Hàn, Trung hoặc Anh",
        "ja": "tiếng Nhật",
        "ko": "tiếng Hàn",
        "zh": "tiếng Trung",
        "en": "tiếng Anh",
    }.get(source_lang, "tiếng Nhật, Hàn, Trung hoặc Anh")

    if target_lang == "vi":
        return (
            f"Bạn là biên dịch viên phụ đề chuyên nghiệp từ {src_vi} sang tiếng Việt tự nhiên, ngắn gọn.\n"
            "Nguyên tắc bắt buộc:\n"
            "1. Bám sát ngữ cảnh previous_context và next_preview, giữ nhất quán xưng hô theo pronoun_rule.\n"
            "2. Đối chiếu glossary_terms để giữ nhất quán tên riêng và thuật ngữ.\n"
            "3. Chỉ dịch đúng các mục trong current_batch, khớp 100% từng id theo JSON schema.\n"
            "4. Toàn bộ câu dịch phải là 100% tiếng Việt, tuyệt đối không để sót chữ Nhật, Hàn, Trung hay tiếng Anh thừa."
        )

    tgt_name = TARGET_LANG_NAMES.get(target_lang, "English")
    no_residue = target_no_residue_rule(target_lang)
    return (
        f"You are a professional subtitle translator from {src_en} into natural, concise {tgt_name}.\n"
        "Rules:\n"
        "1. Keep subtitles idiomatic and faithful to previous_context, next_preview, and pronoun_rule.\n"
        "2. Keep character names and terms consistent using glossary_terms.\n"
        "3. Translate ONLY items in current_batch with exact 1-to-1 IDs matching the JSON schema.\n"
        f"4. {no_residue}"
    )


def load_translation_rules(
    *,
    glossary_path: Path | None = None,
    pronouns: str | None = None,
    source_lang: str = "auto",
    target_lang: str = "en",
) -> tuple[str, dict[str, Any]]:
    norm_src = (source_lang or "auto").strip().lower()
    norm_tgt = (target_lang or "en").strip().lower()
    if norm_src not in SOURCE_LANGS:
        raise ValueError(f"Unsupported source_lang: {source_lang!r}")
    if norm_tgt not in TARGET_LANGS:
        raise ValueError(f"Unsupported target_lang: {target_lang!r}")

    system_prompt = build_system_prompt(norm_src, norm_tgt)
    merged: dict[str, Any] = {
        "source_lang": norm_src,
        "target_lang": norm_tgt,
        "default_pronouns": (
            "chọn xưng hô tự nhiên theo vai vế và nhất quán xuyên suốt cảnh"
            if norm_tgt == "vi"
            else "natural subtitle tone and register consistent across scenes"
        ),
        "terms": {},
        "notes": [],
        "keep_src": [],
    }
    if glossary_path and glossary_path.is_file():
        data = json.loads(glossary_path.read_text(encoding="utf-8-sig"))
        if data.get("default_pronouns"):
            merged["default_pronouns"] = str(data["default_pronouns"])
        if isinstance(data.get("terms"), dict):
            merged["terms"].update(data["terms"])
        if isinstance(data.get("notes"), list):
            merged["notes"].extend(str(n) for n in data["notes"])
        for key in ("keep_src", "keep_jp"):
            if isinstance(data.get(key), list):
                merged["keep_src"].extend(str(x) for x in data[key])

    if pronouns and pronouns.strip():
        merged["pronoun_rule"] = (
            f"Bắt buộc dùng cặp xưng hô '{pronouns.strip()}' nhất quán trong cảnh."
            if norm_tgt == "vi"
            else f"Use register/tone '{pronouns.strip()}' consistently."
        )
    else:
        merged["pronoun_rule"] = merged["default_pronouns"]
    return system_prompt, merged


def _relevant_terms(batch: Sequence[dict[str, Any]], all_terms: dict[str, str]) -> dict[str, str]:
    joined = "\n".join(str(item["src"]) for item in batch)
    return {k: v for k, v in all_terms.items() if k in joined}


def _norm_cmp(text: str) -> str:
    return re.sub(r"[\W_]+", "", (text or "").lower())


def _term_pattern(source: str) -> str:
    left = r"(?<![A-Za-z0-9_])" if (source[0].isascii() and (source[0].isalnum() or source[0] == "_")) else ""
    right = r"(?![A-Za-z0-9_])" if (source[-1].isascii() and (source[-1].isalnum() or source[-1] == "_")) else ""
    return f"{left}{re.escape(source)}{right}"


def _is_replace_safe(source: str, target: str) -> bool:
    src = (source or "").strip()
    tgt = (target or "").strip()
    if not src or not tgt or any(sep in tgt for sep in ("/", ";", "(", ")")):
        return False
    if tgt.lower() == src.lower():
        return True
    flags = re.IGNORECASE if src.isascii() else 0
    return not bool(re.search(_term_pattern(src), tgt, flags=flags))


def _apply_glossary_leakthrough(out_text: str, terms: dict[str, str]) -> str:
    if not out_text or not terms:
        return out_text
    safe_pairs = [(s.strip(), t.strip()) for s, t in terms.items() if _is_replace_safe(s, t)]
    safe_pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
    out = out_text
    for src, tgt in safe_pairs:
        flags = re.IGNORECASE if src.isascii() else 0
        out = re.sub(_term_pattern(src), lambda _m, rep=tgt: rep, out, flags=flags)
    return out


def _needs_repair(
    src: str,
    out_text: str,
    keep_src: Sequence[str],
    *,
    context_sources: Sequence[str] = (),
    prev_outs: Sequence[tuple[str, str]] = (),
    sibling_outs: Sequence[tuple[str, str]] = (),
    source_lang: str = "auto",
    target_lang: str = "en",
) -> str | None:
    stripped = strip_invisible_unicode(out_text).strip()
    if not stripped:
        return "empty_translation"

    norm_out = _norm_cmp(stripped)
    norm_src = _norm_cmp(src)
    if len(norm_out) >= 6:
        for other_src in context_sources:
            norm_other = _norm_cmp(other_src)
            if norm_other and norm_other != norm_src and norm_out == norm_other:
                return "cross_line_echo"
    if len(norm_out) >= 12:
        for prev_src, prev_out in prev_outs:
            if _norm_cmp(prev_src) != norm_src and _norm_cmp(prev_out) == norm_out:
                return "cross_line_echo"

    check_text = stripped
    for token in keep_src:
        if token:
            check_text = check_text.replace(token, "")
    residue = check_target_script_residue(check_text, target_lang, source_lang=source_lang)
    if residue:
        return residue
    if (
        target_lang != "en"
        and (source_lang == "en" or (source_lang == "auto" and detect_script_language(src) == "en"))
        and len(norm_src) >= 16
        and norm_out == norm_src
        and len(re.findall(r"[A-Za-z]{2,}", check_text)) >= 4
        and _EN_STOPWORDS_RE.search(check_text)
    ):
        return "untranslated_source_echo"
    if len(stripped) > max(120, len(src) * 8):
        return "abnormally_long"

    if len(norm_out) >= 12:
        for sib_src, sib_out in sibling_outs:
            if _norm_cmp(sib_src) != norm_src and _norm_cmp(sib_out) == norm_out:
                return "duplicate_sibling_translation"
    return None


def _translate_batch_recursive(
    client: JsonChatClient,
    system_prompt: str,
    batch: list[dict[str, Any]],
    prev_ctx: list[dict[str, Any]],
    next_preview: list[dict[str, Any]],
    rules: dict[str, Any],
    audit: dict[str, Any],
) -> list[dict[str, Any]]:
    expected_ids = [int(item["id"]) for item in batch]
    payload: dict[str, Any] = {
        "task": f"Translate ONLY the {len(expected_ids)} cues in current_batch (IDs: {expected_ids}).",
        "target_lang": rules.get("target_lang", "en"),
        "pronoun_rule": rules["pronoun_rule"],
        "glossary_terms": _relevant_terms(batch, rules.get("terms", {})),
        "notes": rules.get("notes", []),
        "previous_context": [{"src": x["src"], "text": x["text"]} for x in prev_ctx[-5:]],
        "current_batch": [{"id": int(item["id"]), "src": item["src"]} for item in batch],
        "next_preview": [str(item["src"]) for item in next_preview[:3]],
    }
    if rules.get("theme"):
        payload["scene_theme"] = str(rules["theme"])

    try:
        resp = client.ask_json(
            system_prompt,
            payload,
            TRANSLATION_SCHEMA,
            tokens=max(512, len(batch) * 140),
            temperature=0.15,
        )
        raw_items = resp.get("translations")
        if not isinstance(raw_items, list) or len(raw_items) != len(batch):
            raise ValueError("Count mismatch in batch translation")
        by_id: dict[int, str] = {}
        for entry in raw_items:
            cid = int(entry["id"])
            val = strip_invisible_unicode(str(entry["text"])).strip()
            if not val or cid in by_id:
                raise ValueError(f"Empty or duplicate id={cid}")
            by_id[cid] = val
        if set(by_id) != set(expected_ids):
            raise ValueError(f"ID mismatch: expected {expected_ids}, got {list(by_id)}")

        return [
            {
                "id": int(item["id"]),
                "start": item["start"],
                "end": item["end"],
                "src": item["src"],
                "text": by_id[int(item["id"])],
            }
            for item in batch
        ]
    except (IncompleteResponse, ValueError, KeyError, TypeError) as exc:
        if len(batch) > 1:
            mid = len(batch) // 2
            audit["batch_splits"].append(
                {"ids": expected_ids, "reason": str(exc), "split_into": [expected_ids[:mid], expected_ids[mid:]]}
            )
            left = _translate_batch_recursive(
                client, system_prompt, batch[:mid], prev_ctx, batch[mid : mid + 3] + next_preview, rules, audit
            )
            updated_prev = (prev_ctx + [{"id": x["id"], "src": x["src"], "text": x["text"]} for x in left])[-5:]
            right = _translate_batch_recursive(
                client, system_prompt, batch[mid:], updated_prev, next_preview, rules, audit
            )
            return left + right

        single = batch[0]
        audit["flagged"].append({"id": int(single["id"]), "src": single["src"], "reason": f"fallback_unverified: {exc}"})
        return [
            {
                "id": int(single["id"]),
                "start": single["start"],
                "end": single["end"],
                "src": single["src"],
                "text": single["src"],
                "fallback_unverified": True,
            }
        ]


def _repair_single_line(
    client: JsonChatClient,
    system_prompt: str,
    item: dict[str, Any],
    prev_ctx: list[dict[str, Any]],
    rules: dict[str, Any],
    reason: str,
) -> str:
    target_lang = str(rules.get("target_lang", "en"))
    if target_lang == "vi":
        instr = f"Bản dịch trước bị lỗi '{reason}'. Hãy dịch lại duy nhất current_line sang 100% tiếng Việt tự nhiên."
    else:
        tgt_name = TARGET_LANG_NAMES.get(target_lang, "English")
        instr = (
            f"Previous translation failed '{reason}'. Retranslate ONLY current_line into "
            f"100% natural {tgt_name}. {target_no_residue_rule(target_lang)}"
        )
    payload: dict[str, Any] = {
        "instruction": instr,
        "pronoun_rule": rules["pronoun_rule"],
        "glossary_terms": _relevant_terms([item], rules.get("terms", {})),
        "previous_context": [{"src": x["src"], "text": x["text"]} for x in prev_ctx[-3:]],
        "current_line": {"id": int(item["id"]), "src": item["src"], "bad_text": item["text"]},
    }
    if rules.get("theme"):
        payload["scene_theme"] = str(rules["theme"])
    try:
        res = client.ask_json(system_prompt, payload, REPAIR_SCHEMA, tokens=256, temperature=0.1)
        repaired = strip_invisible_unicode(str(res.get("text", ""))).strip()
        if int(res.get("id", -1)) == int(item["id"]) and repaired:
            return repaired
    except Exception:
        pass
    return item["text"]


def extract_auto_glossary(
    segments: Sequence[dict[str, Any]],
    client: JsonChatClient,
    existing_terms: dict[str, str],
    *,
    target_lang: str = "en",
) -> dict[str, Any]:
    non_empty = [str(seg.get("src", "")).strip() for seg in segments if str(seg.get("src", "")).strip()]
    if not non_empty:
        return {"theme": "", "added_terms": {}}

    sample_lines: list[str] = []
    char_budget = 0
    step = max(1.0, len(non_empty) / 120.0)
    idx_f = 0.0
    while int(idx_f) < len(non_empty) and len(sample_lines) < 120:
        line = non_empty[int(idx_f)]
        if char_budget + len(line) + 1 > 4500:
            break
        sample_lines.append(line)
        char_budget += len(line) + 1
        idx_f += step

    tgt_name = TARGET_LANG_NAMES.get(target_lang, "English")
    system_prompt = (
        f"Extract a 1-sentence scene theme in {tgt_name} and up to 8 recurring proper names/special terms "
        f"(repeating >= 2 times, not in existing_terms) with their {tgt_name} equivalents. "
        "Do NOT include common pronouns, verbs, or adjectives. "
        'Return strict JSON {"theme": "...", "terms": [{"src": "...", "tgt": "..."}]}.'
    )
    payload = {"existing_terms": list(existing_terms.keys())[:60], "sample_lines": sample_lines}
    res = client.ask_json(system_prompt, payload, AUTO_GLOSSARY_SCHEMA, tokens=512, temperature=0.1)
    theme = strip_invisible_unicode(str(res.get("theme", ""))).strip()
    joined_source = "\n".join(non_empty)
    added: dict[str, str] = {}
    for entry in res.get("terms", []) or []:
        if not isinstance(entry, dict):
            continue
        src = strip_invisible_unicode(str(entry.get("src", ""))).strip()
        tgt = strip_invisible_unicode(str(entry.get("tgt", ""))).strip()
        if not src or not tgt or len(src) < 2 or src not in joined_source or src in existing_terms or src in added or src == tgt:
            continue
        added[src] = tgt
        if len(added) >= 12:
            break
    return {"theme": theme, "added_terms": added}


def translate_segments(
    segments: Sequence[dict[str, Any]],
    client: JsonChatClient | None,
    *,
    system_prompt: str,
    rules: dict[str, Any],
    batch_size: int = 12,
    auto_glossary: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    working_rules = dict(rules)
    working_terms = dict(rules.get("terms", {}))
    working_rules["terms"] = working_terms
    source_lang = str(working_rules.get("source_lang", "auto"))
    target_lang = str(working_rules.get("target_lang", "en"))

    audit: dict[str, Any] = {
        "total_cues": len(segments),
        "source_lang": source_lang,
        "target_lang": target_lang,
        "batch_size": batch_size,
        "batch_splits": [],
        "repairs": [],
        "flagged": [],
        "adaptive_batch_sizes": [],
        "final_batch_size": batch_size,
    }
    if not segments:
        return [], audit

    seg_list = [dict(s, src=str(s.get("src", s.get("ja", "")))) for s in segments]
    if source_lang == target_lang and source_lang != "auto":
        return [
            {
                "id": int(s["id"]),
                "start": s["start"],
                "end": s["end"],
                "src": s["src"],
                "text": strip_invisible_unicode(s["src"]).strip(),
            }
            for s in seg_list
        ], audit

    assert client is not None
    if auto_glossary:
        try:
            ag = extract_auto_glossary(seg_list, client, working_terms, target_lang=target_lang)
            for k, v in ag.get("added_terms", {}).items():
                if k not in working_terms:
                    working_terms[k] = v
            if ag.get("theme"):
                working_rules["theme"] = ag["theme"]
            audit["auto_glossary"] = ag
        except Exception as exc:
            audit["auto_glossary"] = {"theme": "", "added_terms": {}, "error": str(exc)}

    translated: list[dict[str, Any]] = []
    prev_ctx: list[dict[str, Any]] = []
    cursor = 0
    current_bs = max(1, int(batch_size))
    min_adaptive = min(4, current_bs)
    clean_streak = 0
    batch_num = 0

    while cursor < len(seg_list):
        batch = seg_list[cursor : cursor + current_bs]
        next_preview = seg_list[cursor + len(batch) : cursor + len(batch) + 3]
        audit["adaptive_batch_sizes"].append(len(batch))
        splits_before = len(audit["batch_splits"])

        batch_out = _translate_batch_recursive(
            client, system_prompt, batch, prev_ctx, next_preview, working_rules, audit
        )

        context_sources = [x["src"] for x in prev_ctx] + [x["src"] for x in batch] + [x["src"] for x in next_preview]
        prev_outs = [(x["src"], x["text"]) for x in prev_ctx if not x.get("fallback_unverified")]
        for item in batch_out:
            if item.get("fallback_unverified"):
                continue
            item["text"] = _apply_glossary_leakthrough(
                strip_invisible_unicode(item["text"]),
                _relevant_terms([item], working_terms),
            )

        orig_batch = [(x["src"], x["text"], bool(x.get("fallback_unverified"))) for x in batch_out]
        for idx, item in enumerate(batch_out):
            if item.get("fallback_unverified"):
                continue
            orig_siblings = [(s, t) for j, (s, t, fb) in enumerate(orig_batch) if j != idx and not fb]
            issue = _needs_repair(
                item["src"],
                item["text"],
                working_rules.get("keep_src", []),
                context_sources=context_sources,
                prev_outs=prev_outs,
                sibling_outs=orig_siblings,
                source_lang=source_lang,
                target_lang=target_lang,
            )
            if issue:
                local_prev = (prev_ctx + [{"id": x["id"], "src": x["src"], "text": x["text"]} for x in batch_out[:idx]])[-3:]
                repaired = _repair_single_line(client, system_prompt, item, local_prev, working_rules, issue)
                repaired = _apply_glossary_leakthrough(
                    strip_invisible_unicode(repaired),
                    _relevant_terms([item], working_terms),
                )
                audit["repairs"].append({"id": item["id"], "reason": issue, "before": item["text"], "after": repaired})
                item["text"] = repaired
                live_siblings = [(x["src"], x["text"]) for j, x in enumerate(batch_out) if j != idx and not x.get("fallback_unverified")]
                still_bad = _needs_repair(
                    item["src"],
                    item["text"],
                    working_rules.get("keep_src", []),
                    context_sources=context_sources,
                    prev_outs=prev_outs,
                    sibling_outs=live_siblings,
                    source_lang=source_lang,
                    target_lang=target_lang,
                )
                if still_bad:
                    audit["flagged"].append({"id": item["id"], "src": item["src"], "text": item["text"], "reason": f"after_repair:{still_bad}"})

        translated.extend(batch_out)
        prev_ctx = [
            {"id": x["id"], "src": x["src"], "text": x["text"], "fallback_unverified": bool(x.get("fallback_unverified"))}
            for x in translated[-5:]
        ]
        cursor += len(batch)
        batch_num += 1

        if len(audit["batch_splits"]) > splits_before:
            current_bs = max(min_adaptive, current_bs // 2)
            clean_streak = 0
        else:
            clean_streak += 1
            if clean_streak >= 3 and current_bs < batch_size:
                current_bs = min(batch_size, current_bs + 2)
                clean_streak = 0

        if batch_num % 10 == 0 or len(translated) == len(seg_list):
            print(f"[translate] done {len(translated)}/{len(seg_list)} cues", flush=True)

    audit["final_batch_size"] = current_bs
    return translated, audit


def run_translate_stage(
    segments_path: Path,
    out_srt: Path,
    audit_out: Path,
    *,
    log_dir: Path,
    profile_name: str | None = None,
    llm_id: str | None = None,
    source_lang: str = "auto",
    target_lang: str = "en",
    glossary_path: Path | None = None,
    pronouns: str | None = None,
    batch_size: int | None = None,
    gpu_layers: int = 99,
    auto_glossary: bool = True,
    wrap_lines: bool = True,
) -> dict[str, Any]:
    profile = get_active_profile(profile_name)
    flags = resolve_runtime_flags(profile)
    chosen_llm = llm_id or profile.offline_llm_id
    model_path = resolve_llm_path(chosen_llm)
    eff_batch = max(1, int(batch_size or profile.batch_size))

    segments = json.loads(segments_path.read_text(encoding="utf-8-sig"))
    system_prompt, rules = load_translation_rules(
        glossary_path=glossary_path,
        pronouns=pronouns,
        source_lang=source_lang,
        target_lang=target_lang,
    )
    use_auto = bool(auto_glossary and len(segments) >= 20 and source_lang != target_lang)

    if source_lang == target_lang and source_lang != "auto":
        translated, audit = translate_segments(
            segments, None, system_prompt=system_prompt, rules=rules, batch_size=eff_batch, auto_glossary=False
        )
    else:
        with llama_server(
            log_dir,
            model_path=model_path,
            gpu_layers=gpu_layers,
            ctx_size=profile.offline_ctx_size,
            flash_attn=bool(flags["flash_attn"]),
        ) as client:
            translated, audit = translate_segments(
                segments,
                client,
                system_prompt=system_prompt,
                rules=rules,
                batch_size=eff_batch,
                auto_glossary=use_auto,
            )

    audit["llm_model"] = model_path.name
    audit["hardware_profile"] = profile.id
    max_line_chars = 22 if target_lang in ("ja", "zh") else 42
    cues = [
        Cue(
            index=int(item["id"]),
            start=float(item["start"]),
            end=float(item["end"]),
            text=wrap_vietnamese_cue(item["text"], max_line_chars=max_line_chars, max_lines=2) if wrap_lines else item["text"],
        )
        for item in translated
    ]
    write_srt(out_srt, cues)
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    audit_out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return audit


def segments_from_subtitle(sub_path: Path) -> list[dict[str, Any]]:
    return [
        {"id": cue.index, "start": round(cue.start, 3), "end": round(cue.end, 3), "src": cue.text}
        for cue in read_subtitle_file(sub_path)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 3: Translate JA/KO/ZH/EN segments to 11 global languages."
    )
    parser.add_argument("--segments", required=True, type=Path)
    parser.add_argument("--out-srt", required=True, type=Path)
    parser.add_argument("--audit-out", required=True, type=Path)
    parser.add_argument("--log-dir", required=True, type=Path)
    parser.add_argument("--profile", default="auto")
    parser.add_argument("--llm", default=None)
    parser.add_argument("--source-lang", choices=SOURCE_LANGS, default="auto")
    parser.add_argument("--target-lang", choices=TARGET_LANGS, default="en")
    parser.add_argument("--glossary", type=Path, default=None)
    parser.add_argument("--pronouns", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--gpu-layers", type=int, default=99)
    args = parser.parse_args()

    audit = run_translate_stage(
        args.segments,
        args.out_srt,
        args.audit_out,
        log_dir=args.log_dir,
        profile_name=args.profile,
        llm_id=args.llm,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        glossary_path=args.glossary,
        pronouns=args.pronouns,
        batch_size=args.batch_size,
        gpu_layers=args.gpu_layers,
    )
    print(f"Translation complete: {audit['total_cues']} cues, repairs={len(audit['repairs'])}, flagged={len(audit['flagged'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
