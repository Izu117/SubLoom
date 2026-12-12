"""Single-line live translator for JA / KO / ZH / EN -> 11 global languages."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import re
import threading
import time
from typing import Any

from Engine.asr_guards import (
    clean_qwen_artifacts,
    detect_script_language,
    primary_language,
    strip_invisible_unicode,
)
from Engine.llm import GoogleFreeTranslator, IncompleteResponse
from Engine.srt_utils import clean_source_text
from Engine.translate import (
    JsonChatClient,
    SOURCE_LANGS,
    TARGET_LANGS,
    TARGET_LANG_NAMES,
    check_target_script_residue,
    load_translation_rules,
    target_no_residue_rule,
)

VALID_SOURCE_LANGS = SOURCE_LANGS
VALID_TARGET_LANGS = TARGET_LANGS
VALID_TRANSLATOR_BACKENDS = ("local", "google", "openai")

LIVE_TRANSLATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
    },
    "required": ["text"],
    "additionalProperties": False,
}

_SRC_NAME_EN = {"ja": "Japanese", "ko": "Korean", "zh": "Chinese", "en": "English"}
_SRC_NAME_VI = {"ja": "tiếng Nhật", "ko": "tiếng Hàn", "zh": "tiếng Trung", "en": "tiếng Anh"}


def _build_live_prompt(src_lang: str, tgt_lang: str) -> str:
    if tgt_lang == "vi":
        src_name = _SRC_NAME_VI.get(src_lang, "tiếng Nhật/Hàn/Trung/Anh")
        return (
            f"Bạn là biên dịch viên phụ đề trực tiếp từ {src_name} sang tiếng Việt tự nhiên, ngắn gọn.\n"
            "Nguyên tắc:\n"
            "1. Dịch đúng ngữ cảnh previous_context, tuân thủ pronoun_rule và glossary_terms nếu có.\n"
            "2. Tuyệt đối không để sót chữ Nhật, Hàn hay Trung.\n"
            '3. Chỉ trả về JSON hợp lệ {"text": "..."}, không thêm giải thích.'
        )

    src_name = _SRC_NAME_EN.get(src_lang, "Japanese/Korean/Chinese/English")
    tgt_name = TARGET_LANG_NAMES.get(tgt_lang, "English")
    no_residue = target_no_residue_rule(tgt_lang)
    return (
        f"You are a fast, accurate live subtitle translator from {src_name} into natural, concise {tgt_name}.\n"
        "Rules:\n"
        "1. Keep subtitles short and idiomatic, maintaining continuity with previous_context.\n"
        "2. Follow style_note and glossary_terms whenever provided.\n"
        f"3. {no_residue}\n"
        '4. Return ONLY valid JSON {"text": "..."} with no commentary.'
    )


def normalize_routing(
    *,
    source_lang: str | None = None,
    target_lang: str | None = None,
    mode: str | None = None,
) -> tuple[str, str]:
    """Normalize source/target language selection (accepts structured fields or 'ja-en' shorthand)."""
    if source_lang is not None or target_lang is not None:
        src = (source_lang or "auto").strip().lower()
        tgt = (target_lang or "en").strip().lower()
    elif mode and "-" in mode:
        s, t = mode.strip().lower().split("-", 1)
        src, tgt = s, t
    else:
        src, tgt = "auto", "en"

    if src not in VALID_SOURCE_LANGS:
        src = "auto"
    if tgt not in VALID_TARGET_LANGS:
        tgt = "en"
    return src, tgt


class LiveTranslator:
    """Maintains a sliding 5-line context window and translates single live cues to 11 global languages."""

    def __init__(
        self,
        client: JsonChatClient | None = None,
        *,
        google_client: GoogleFreeTranslator | None = None,
        translator_backend: str = "local",
        source_lang: str = "auto",
        target_lang: str = "en",
        pronouns: str = "",
        glossary_path: Path | None = None,
        history_size: int = 5,
    ) -> None:
        if translator_backend == "external":
            translator_backend = "openai"
        if translator_backend not in VALID_TRANSLATOR_BACKENDS:
            raise ValueError(f"Unsupported translator backend: {translator_backend}")
        self.client = client
        self.google_client = google_client
        self.translator_backend = translator_backend
        self.source_lang, self.target_lang = normalize_routing(
            source_lang=source_lang, target_lang=target_lang
        )
        self.pronouns = pronouns.strip()
        self.glossary_path = glossary_path
        self.history: deque[dict[str, str]] = deque(maxlen=history_size)
        self._lock = threading.Lock()
        self._gen = 0
        _, self._rules = load_translation_rules(
            glossary_path=glossary_path,
            pronouns=self.pronouns or None,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
        )

    def configure(
        self,
        *,
        source_lang: str | None = None,
        target_lang: str | None = None,
        mode: str | None = None,
        pronouns: str | None = None,
        translator_backend: str | None = None,
    ) -> None:
        with self._lock:
            if translator_backend == "external":
                translator_backend = "openai"
            if translator_backend is not None and translator_backend not in VALID_TRANSLATOR_BACKENDS:
                raise ValueError(f"Unsupported translator backend: {translator_backend}")
            previous_route = (self.source_lang, self.target_lang, self.translator_backend)
            if translator_backend is not None:
                self.translator_backend = translator_backend
            if source_lang is not None or target_lang is not None or mode is not None:
                eff_src = source_lang if source_lang is not None else (None if mode else self.source_lang)
                eff_tgt = target_lang if target_lang is not None else (None if mode else self.target_lang)
                self.source_lang, self.target_lang = normalize_routing(
                    source_lang=eff_src, target_lang=eff_tgt, mode=mode
                )
            if (self.source_lang, self.target_lang, self.translator_backend) != previous_route:
                self._gen += 1
                self.history.clear()
            if pronouns is not None:
                self.pronouns = pronouns.strip()
            _, self._rules = load_translation_rules(
                glossary_path=self.glossary_path,
                pronouns=self.pronouns or None,
                source_lang=self.source_lang,
                target_lang=self.target_lang,
            )

    def reset_context(self) -> None:
        with self._lock:
            self._gen += 1
            self.history.clear()

    @property
    def generation(self) -> int:
        with self._lock:
            return self._gen

    def clean_source(self, text: str, lang: str | None = None) -> str:
        raw = clean_qwen_artifacts(re.sub(r"\s+", " ", text or "").strip())
        if not raw:
            return ""
        resolved = primary_language(lang) or detect_script_language(raw) or "ja"
        cleaned, _ = clean_source_text(raw, lang=resolved)
        return cleaned

    def translate(
        self,
        text: str,
        *,
        lang: str | None = None,
        speaker: str | None = None,
        source_lang_override: str | None = None,
        target_lang_override: str | None = None,
        pronouns_override: str | None = None,
        expected_backend: str | None = None,
        expected_generation: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            backend = self.translator_backend
            if expected_backend == "external":
                expected_backend = "openai"
            if expected_generation is not None and self._gen != expected_generation:
                return {"src": "", "text": "", "lang": self.source_lang,
                        "target_lang": self.target_lang, "llm_ms": 0}
            if backend == "google" and self.google_client is None:
                self.google_client = GoogleFreeTranslator()
            google_client = self.google_client
            client = self.client
            call_gen = self._gen
            src_pref, tgt_lang = normalize_routing(
                source_lang=source_lang_override if source_lang_override is not None else self.source_lang,
                target_lang=target_lang_override if target_lang_override is not None else self.target_lang,
            )
            history_snap = list(self.history)
            active_pronouns = pronouns_override.strip() if pronouns_override is not None else self.pronouns
            rules = self._rules

        if src_pref == "auto":
            hint_lang = primary_language(lang)
            script_lang = detect_script_language(text)
            if script_lang in ("ko", "ja"):
                resolved_lang = script_lang
            elif script_lang == "en":
                resolved_lang = "en"
            elif script_lang == "zh":
                resolved_lang = hint_lang if hint_lang in ("ja", "zh") else "zh"
            else:
                resolved_lang = hint_lang or "ja"
        else:
            resolved_lang = src_pref

        cleaned = self.clean_source(text, resolved_lang)

        def result(out_text: str, llm_ms: int = 0) -> dict[str, Any]:
            if out_text:
                with self._lock:
                    if call_gen == self._gen:
                        entry = {"src": cleaned, "out": out_text}
                        if speaker:
                            entry["speaker"] = speaker
                        self.history.append(entry)
            return {
                "src": cleaned,
                "text": out_text,
                "lang": resolved_lang,
                "target_lang": tgt_lang,
                "llm_ms": llm_ms,
            }

        if expected_backend is not None and backend != expected_backend:
            return result("")
        if not cleaned or resolved_lang == tgt_lang:
            return result(cleaned)

        if backend == "google" and google_client is not None:
            t0 = time.perf_counter()
            translated = google_client.translate(cleaned, src_lang=resolved_lang, tgt_lang=tgt_lang)
            return result(strip_invisible_unicode(translated).strip(), round((time.perf_counter() - t0) * 1000))
        if client is None:
            raise RuntimeError(
                "Local/OpenAI LLM client is not loaded; switch to Google Translate (No-GPU) mode or start with a local model."
            )

        system_prompt = _build_live_prompt(resolved_lang, tgt_lang)
        payload: dict[str, Any] = {
            "source_lang": resolved_lang,
            "target_lang": tgt_lang,
            "previous_context": history_snap,
            "current": cleaned,
        }
        if speaker:
            payload["speaker"] = speaker
        if active_pronouns:
            payload["pronoun_rule" if tgt_lang == "vi" else "style_note"] = active_pronouns
        terms = {k: v for k, v in rules.get("terms", {}).items() if k in cleaned}
        if terms:
            payload["glossary_terms"] = terms

        t0 = time.perf_counter()
        out_text = ""
        for attempt in range(2):
            try:
                res = client.ask_json(
                    system_prompt,
                    payload,
                    LIVE_TRANSLATION_SCHEMA,
                    tokens=160,
                    temperature=0.15 if attempt == 0 else 0.1,
                )
                out_text = strip_invisible_unicode(str(res.get("text", ""))).strip()
                break
            except (IncompleteResponse, ValueError, KeyError, TypeError):
                if attempt == 1:
                    out_text = ""

        residue = check_target_script_residue(out_text, tgt_lang, source_lang=resolved_lang) if out_text else "empty"
        if residue is not None:
            if tgt_lang == "vi":
                retry_instr = "Dịch sang 100% tiếng Việt tự nhiên, KHÔNG để sót chữ Nhật, Hàn hay Trung."
            else:
                tgt_name = TARGET_LANG_NAMES.get(tgt_lang, "English")
                retry_instr = f"Translate into 100% natural {tgt_name}. {target_no_residue_rule(tgt_lang)}"
            retry_payload: dict[str, Any] = {
                "instruction": retry_instr,
                "previous_context": history_snap[-3:],
                "current": cleaned,
            }
            try:
                retry_res = client.ask_json(
                    system_prompt,
                    retry_payload,
                    LIVE_TRANSLATION_SCHEMA,
                    tokens=128,
                    temperature=0.1,
                )
                candidate = strip_invisible_unicode(str(retry_res.get("text", ""))).strip()
                if candidate:
                    out_text = candidate
            except (IncompleteResponse, ValueError, KeyError, TypeError):
                pass
            if out_text and check_target_script_residue(out_text, tgt_lang, source_lang=resolved_lang) is not None:
                out_text = ""

        return result(out_text, round((time.perf_counter() - t0) * 1000))
