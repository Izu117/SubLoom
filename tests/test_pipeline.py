"""Unit tests for Subtitles-Open offline SRT/VTT/ASS parsing, translation guards, and pipeline safety."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pytest

from Engine.asr_guards import (
    clean_qwen_artifacts,
    compute_qwen_token_budget,
    detect_script_language,
    is_repetitive,
    script_mismatch,
)
from Engine.pipeline import _sanitize_name
from Engine.srt_utils import (
    Cue,
    clean_source_text,
    read_ass,
    read_srt,
    read_vtt,
    split_long_cue_aligned,
    wrap_vietnamese_cue,
    write_srt,
)
from Engine.translate import _apply_glossary_leakthrough, load_translation_rules, translate_segments


def test_srt_vtt_ass_parsing_whitespace_and_vector_drawings(tmp_path: Path) -> None:
    srt_file = tmp_path / "sample.srt"
    srt_file.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nおはようございます\n   \n2\n00:00:04,000 --> 00:00:06,000\n안녕하세요\n",
        encoding="utf-8",
    )
    cues = read_srt(srt_file)
    assert len(cues) == 2
    assert cues[0].text == "おはようございます"
    assert cues[1].text == "안녕하세요"

    vtt_file = tmp_path / "sample.vtt"
    vtt_file.write_text(
        "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\n你好世界\n  \t \n00:00:04.000 --> 00:00:06.000\n谢谢你\n",
        encoding="utf-8",
    )
    vcues = read_vtt(vtt_file)
    assert len(vcues) == 2
    assert vcues[0].text == "你好世界"

    ass_file = tmp_path / "sample.ass"
    ass_file.write_text(
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\\p1}m 0 0 l 100 0 100 100{\\p0}\n"
        "Dialogue: 0,0:00:04.00,0:00:06.00,Default,,0,0,0,,{\\an8}今日はいい天気ですね\n",
        encoding="utf-8",
    )
    acues = read_ass(ass_file)
    assert len(acues) == 1
    assert acues[0].text == "今日はいい天気ですね"


def test_glossary_leakthrough_skips_ambiguous_multi_option_targets() -> None:
    terms = {
        "先輩": "senior / upperclassman",
        "店長": "store manager (formal)",
        "健太": "Kenta",
    }
    assert _apply_glossary_leakthrough("Hi 先輩 and 店長", terms) == "Hi 先輩 and 店長"
    assert _apply_glossary_leakthrough("Hi 健太!", terms) == "Hi Kenta!"


class _FakeTranslateClient:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.payloads: list[dict[str, Any]] = []

    def ask_json(
        self,
        system_prompt: str,
        user_payload: Any,
        schema: dict[str, Any],
        *,
        tokens: int = 2048,
        temperature: float = 0.15,
    ) -> dict[str, Any]:
        if isinstance(user_payload, dict):
            self.payloads.append(user_payload)
        return self._responses.pop(0)


def test_translate_segments_ja_ko_zh_to_en_with_repair_snapshot_and_theme() -> None:
    segments = [
        {"id": 1, "start": 0.0, "end": 2.0, "src": "健太、おはよう！"},
        {"id": 2, "start": 2.0, "end": 4.0, "src": "오늘 날씨 정말 좋네요"},
        {"id": 3, "start": 4.0, "end": 6.0, "src": "我们一起去吃午饭吧"},
    ]
    client = _FakeTranslateClient(
        [
            # 1) Auto-glossary extraction: includes one valid term present in segments + phantom/short terms
            {
                "theme": "Slice of life school episode",
                "terms": [
                    {"src": "健太", "tgt": "Kenta"},
                    {"src": "ミカ", "tgt": "Mika"},
                    {"src": "好", "tgt": "good"},
                ],
            },
            # 2) Initial batch: id=2 duplicates id=1, id=3 has invisible zero-width char
            {
                "translations": [
                    {"id": 1, "text": "Good morning, Kenta!"},
                    {"id": 2, "text": "Good morning, Kenta!"},
                    {"id": 3, "text": "Let's\u200b go grab lunch together."},
                ]
            },
            # 3) Repair for id=1 (duplicate sibling detected on original batch snapshot)
            {"id": 1, "text": "Morning, Kenta!"},
            # 4) Repair for id=2 (still flagged thanks to orig_batch snapshot!)
            {"id": 2, "text": "The weather is really nice today."},
        ]
    )

    system_prompt, rules = load_translation_rules(source_lang="auto", target_lang="en")
    out, audit = translate_segments(
        segments,
        client,
        system_prompt=system_prompt,
        rules=rules,
        batch_size=3,
        auto_glossary=True,
    )
    assert [row["text"] for row in out] == [
        "Morning, Kenta!",
        "The weather is really nice today.",
        "Let's go grab lunch together.",
    ]
    assert audit["auto_glossary"]["theme"] == "Slice of life school episode"
    assert audit["auto_glossary"]["added_terms"] == {"健太": "Kenta"}
    batch_payload = client.payloads[1]
    assert batch_payload["scene_theme"] == "Slice of life school episode"
    assert batch_payload["glossary_terms"] == {"健太": "Kenta"}
    assert len(audit["repairs"]) == 2
    assert audit["flagged"] == []


def test_translate_segments_prev_ctx_echo_and_vietnamese_target() -> None:
    segments = [
        {"id": 1, "start": 0.0, "end": 2.0, "src": "ありがとう"},
        {"id": 2, "start": 2.0, "end": 4.0, "src": "また明日ね"},
    ]
    client = _FakeTranslateClient(
        [
            {"translations": [{"id": 1, "text": "Cảm ơn nhiều nhé"}]},
            # Batch 2 echoes previous_context line!
            {"translations": [{"id": 2, "text": "Cảm ơn nhiều nhé"}]},
            # Repair fixes echo
            {"id": 2, "text": "Hẹn gặp lại ngày mai nhé"},
        ]
    )
    system_prompt, rules = load_translation_rules(source_lang="ja", target_lang="vi")
    out, audit = translate_segments(
        segments,
        client,
        system_prompt=system_prompt,
        rules=rules,
        batch_size=1,
        auto_glossary=False,
    )
    assert out[0]["text"] == "Cảm ơn nhiều nhé"
    assert out[1]["text"] == "Hẹn gặp lại ngày mai nhé"
    assert len(audit["repairs"]) == 1


def test_pipeline_alignment_mismatch_raises_before_mux(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import Engine.pipeline as pipe

    video_in = tmp_path / "demo.mp4"
    video_in.write_bytes(b"fake-mp4")
    cache_run = tmp_path / "Cache" / "align_test"
    cache_run.mkdir(parents=True)
    write_srt(cache_run / "src.srt", [Cue(1, 0.0, 2.0, "こんにちは"), Cue(2, 2.0, 4.0, "さようなら")])
    (cache_run / "segments.json").write_text(
        '[{"id":1,"start":0.0,"end":2.0,"src":"こんにちは"},{"id":2,"start":2.0,"end":4.0,"src":"さようなら"}]',
        encoding="utf-8",
    )

    mux_called = False

    def _fake_mux(*_args: Any, **_kwargs: Any) -> None:
        nonlocal mux_called
        mux_called = True

    def _fake_translate_stage(
        segments_path: Path,
        out_srt: Path,
        audit_out: Path,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        # Write shifted timestamp to trigger strict 1-to-1 timestamp alignment guard
        write_srt(out_srt, [Cue(1, 0.5, 2.0, "Hello"), Cue(2, 2.0, 4.0, "Goodbye")])
        audit_out.write_text('{"total_cues": 2}\n', encoding="utf-8")
        return {"total_cues": 2}

    monkeypatch.setattr(pipe, "CACHE_DIR", tmp_path / "Cache")
    monkeypatch.setattr(pipe, "OUTPUT_DIR", tmp_path / "Output")
    monkeypatch.setattr(pipe, "run_translate_stage", _fake_translate_stage)
    monkeypatch.setattr(pipe, "mux_softsub", _fake_mux)

    ns = argparse.Namespace(
        input=video_in,
        run="align_test",
        profile="gtx-low",
        source_lang="ja",
        target_lang="en",
        asr=None,
        llm=None,
        start=None,
        duration=None,
        no_demucs=True,
        from_stage="translate",
        glossary=None,
        pronouns=None,
        batch_size=8,
        gpu_layers=99,
        no_align=True,
        no_auto_glossary=True,
        no_wrap=True,
        mux=True,
    )
    with pytest.raises(RuntimeError, match="1-to-1 subtitle alignment mismatch"):
        pipe.run_pipeline(ns)
    assert mux_called is False


def test_sanitize_name_preserves_unique_cjk_filenames() -> None:
    assert _sanitize_name("align_test") == "align_test"
    n1 = _sanitize_name("第一話")
    n2 = _sanitize_name("第二話")
    assert n1 != n2
    assert n1.startswith("run_")
    assert _sanitize_name("ep_第一話") != _sanitize_name("ep_第二話")


def test_asr_guards_and_srt_cleanup_and_wrapping() -> None:
    assert compute_qwen_token_budget(1.0, min_tokens=32, max_tokens=256) == 45
    assert clean_qwen_artifacts("Hello\u200b 00000 ....  world!!!") == "Hello ... world!!"
    assert is_repetitive("ありがとうございます" * 6) is True
    assert is_repetitive("今日はいい天気ですね") is False
    assert script_mismatch("这是一段很长的中文句子测试", "ja") == "chinese_script_mismatch"
    assert script_mismatch("안녕하세요 반갑습니다", "ko") is None
    assert detect_script_language("안녕하세요") == "ko"
    assert detect_script_language("こんにちは") == "ja"
    assert detect_script_language("你好世界") == "zh"
    assert detect_script_language("Hello world") == "en"

    assert clean_source_text("ご視聴ありがとうございました。", lang="ja")[0] == ""
    assert clean_source_text("시청해 주셔서 감사합니다", lang="ko")[0] == ""
    assert clean_source_text("感谢观看", lang="zh")[0] == ""
    assert clean_source_text("Thank you for watching!", lang="en")[0] == ""
    assert clean_source_text("今日はいい天気ですね。", lang="ja")[0] == "今日はいい天気ですね。"

    wrapped = wrap_vietnamese_cue("Hôm nay thời tiết đẹp quá, chúng ta cùng nhau đi dạo ngoài công viên nhé!", max_line_chars=42, max_lines=2)
    lines = wrapped.splitlines()
    assert len(lines) == 2
    assert all(len(line) <= 44 for line in lines)

    aligned_parts = split_long_cue_aligned(
        0.0,
        4.0,
        "今日は本当に天気が良くて気持ちいいですね。みんなで公園へ出かけましょう！",
        [
            ("今日", 0.1, 0.4), ("は", 0.4, 0.5), ("本当に", 0.5, 0.9), ("天気", 0.9, 1.2),
            ("が", 1.2, 1.3), ("良くて", 1.3, 1.6), ("気持ち", 1.6, 1.9), ("いい", 1.9, 2.1),
            ("ですね", 2.1, 2.3), ("みんなで", 2.4, 2.8), ("公園", 2.8, 3.1), ("へ", 3.1, 3.2),
            ("出かけましょう", 3.2, 3.8),
        ],
        max_chars=24,
    )
    assert len(aligned_parts) == 2
    assert aligned_parts[0][1] <= aligned_parts[1][0] + 1e-6
    assert aligned_parts[0][2].endswith("。")
    assert aligned_parts[1][2].startswith("みんなで")
