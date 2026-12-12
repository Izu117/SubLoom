"""Unit tests for SubLoom offline SRT/VTT/ASS parsing, translation guards, and pipeline safety."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
from subprocess import run as run_process
import sys
from typing import Any

import pytest

from Engine.asr_guards import (
    clean_qwen_artifacts,
    compute_qwen_token_budget,
    detect_script_language,
    is_repetitive,
    script_mismatch,
)
from Engine.pipeline import _sanitize_name, build_parser
from Engine.srt_utils import (
    Cue,
    build_bilingual_cues,
    clean_source_text,
    read_ass,
    read_srt,
    read_vtt,
    split_long_cue_aligned,
    wrap_vietnamese_cue,
    write_bilingual_srt,
    write_srt,
)
from Engine.translate import (
    TARGET_LANGS,
    TARGET_LANG_ISO639_2,
    TARGET_LANG_NAMES,
    _apply_glossary_leakthrough,
    _needs_repair,
    check_target_script_residue,
    load_translation_rules,
    translate_segments,
)


def test_srt_reader_accepts_both_timestamp_separators_and_position_suffix(tmp_path: Path) -> None:
    path = tmp_path / "mixed.srt"
    path.write_text("1\n 1:02:03.450 --> 01:02:04,125 X1:0 X2:10\nCaption\n", encoding="utf-8-sig")
    assert read_srt(path) == [Cue(1, 3723.45, 3724.125, "Caption")]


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
    provenance = pipe._input_provenance(video_in, "video")
    cache_run = tmp_path / "Cache" / f"align_test_video_{pipe._hash_payload(provenance)}"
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
        force_stage=True,  # This fixture supplies synthetic ASR artifacts without a stage manifest.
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


@pytest.fixture
def stub_pipeline(monkeypatch, tmp_path):
    import Engine.pipeline as pipe

    calls = []

    def run(cmd, *, check):
        assert check

        def artifact(flag):
            return Path(cmd[cmd.index(flag) + 1])

        calls.append(cmd[2])
        if cmd[2] == "Engine.audio":
            artifact("--out-wav").write_bytes(artifact("--input").read_bytes())
        else:
            cue = Cue(1, 0.0, 2.0, artifact("--vocal-wav").read_text(encoding="utf-8"))
            write_srt(artifact("--src-srt-out"), [cue])
            artifact("--segments-out").write_text(
                json.dumps([{"id": 1, "start": 0.0, "end": 2.0, "src": cue.text}]), encoding="utf-8"
            )

    def translate(segments_path, out_srt, audit_out, **kwargs):
        calls.append("translate")
        segments = json.loads(segments_path.read_text(encoding="utf-8"))
        write_srt(out_srt, [Cue(s["id"], s["start"], s["end"], s["src"].upper()) for s in segments])

    monkeypatch.setattr(pipe, "CACHE_DIR", tmp_path / "Cache")
    monkeypatch.setattr(pipe, "OUTPUT_DIR", tmp_path / "Output")
    monkeypatch.setattr(pipe, "configure_env", lambda: None)
    monkeypatch.setattr(pipe.subprocess, "run", run)
    monkeypatch.setattr(pipe, "run_translate_stage", translate)
    return pipe, calls


def test_cache_isolated_between_video_and_subtitle_same_stem(stub_pipeline, tmp_path) -> None:
    pipe, calls = stub_pipeline
    video = tmp_path / "Folder-A" / "ep01.mp4"
    subtitle = tmp_path / "Folder-B" / "ep01.srt"
    video.parent.mkdir()
    subtitle.parent.mkdir()
    video.write_bytes(b"video dialogue")
    write_srt(subtitle, [Cue(1, 0.0, 2.0, "subtitle dialogue")])

    for source in (video, subtitle, video):
        assert pipe.run_pipeline(build_parser().parse_args([
            "--input", str(source), "--profile", "gtx-low", "--no-demucs",
        ])) == 0

    caches = {meta.parent.name.split("_")[1]: meta for meta in pipe.CACHE_DIR.glob("*/input_meta.json")}
    assert set(caches) == {"video", "subtitle"}
    assert len(list(pipe.CACHE_DIR.iterdir())) == 2
    for kind, source, content in (
        ("video", video, "video dialogue"), ("subtitle", subtitle, "subtitle dialogue"),
    ):
        assert json.loads(caches[kind].read_text(encoding="utf-8")) == pipe._input_provenance(source, kind)
        assert read_srt(caches[kind].with_name("src.srt"))[0].text == content
        outputs = list(pipe.OUTPUT_DIR.glob(f"ep01_{kind}_*/ep01.en.srt"))
        assert len(outputs) == 1 and read_srt(outputs[0])[0].text == content.upper()
    assert calls == ["Engine.audio", "Engine.asr", "translate", "translate", "translate"]


@pytest.mark.parametrize(
    ("same_input", "locked_dir"), [(True, "cache"), (False, "output run")],
    ids=["same-input-cache", "different-input-same-run"],
)
def test_concurrent_pipeline_run_fails_cleanly(stub_pipeline, monkeypatch, tmp_path, same_input, locked_dir) -> None:
    pipe, _ = stub_pipeline
    first = tmp_path / "first.srt"
    second = first if same_input else tmp_path / "second.srt"
    write_srt(first, [Cue(1, 0.0, 2.0, "first dialogue")])
    if not same_input:
        write_srt(second, [Cue(1, 0.0, 2.0, "second dialogue")])
    translate = pipe.run_translate_stage
    entry = (
        "import sys; from pathlib import Path; from Engine import pipeline; "
        "pipeline.CACHE_DIR = Path(sys.argv.pop(1)); pipeline.OUTPUT_DIR = Path(sys.argv.pop(1)); "
        "pipeline.configure_env = lambda: None; raise SystemExit(pipeline.main())"
    )
    common = ["--run", "shared", "--profile", "gtx-low"]

    def translate_while_contended(*args, **kwargs):
        contender = run_process(
            [sys.executable, "-c", entry, str(pipe.CACHE_DIR), str(pipe.OUTPUT_DIR),
             "--input", str(second), *common],
            capture_output=True, text=True, timeout=30, cwd=Path(pipe.__file__).resolve().parents[1],
        )
        assert contender.returncode == 1
        assert f"Another pipeline is using the {locked_dir} directory" in contender.stderr
        assert "Traceback" not in contender.stderr
        assert {path.name for path in (pipe.OUTPUT_DIR / "shared").iterdir()} == {".pipeline.lock"}
        return translate(*args, **kwargs)

    monkeypatch.setattr(pipe, "run_translate_stage", translate_while_contended)
    assert pipe.run_pipeline(build_parser().parse_args(["--input", str(first), *common])) == 0
    output = pipe.OUTPUT_DIR / "shared"
    assert read_srt(output / "first.en.srt")[0].text == "FIRST DIALOGUE"
    assert not (output / "second.en.srt").exists()

    monkeypatch.setattr(pipe, "run_translate_stage", translate)
    assert pipe.run_pipeline(build_parser().parse_args(["--input", str(first), *common])) == 0


def test_from_stage_checks_provenance_unless_forced(stub_pipeline, tmp_path) -> None:
    pipe, calls = stub_pipeline
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"alpha")
    base = ["--input", str(video), "--profile", "gtx-low", "--no-demucs"]
    resume = [*base, "--from-stage", "translate"]
    assert pipe.run_pipeline(build_parser().parse_args(base)) == 0
    assert pipe.run_pipeline(build_parser().parse_args(resume)) == 0
    assert pipe.run_pipeline(build_parser().parse_args([*base, "--from-stage", "mux"])) == 0

    meta = next(pipe.CACHE_DIR.glob("*/input_meta.json"))
    meta.write_text('{"input_kind": "subtitle"}', encoding="utf-8")
    with pytest.raises(ValueError, match="cache provenance is missing or mismatched"):
        pipe.run_pipeline(build_parser().parse_args(resume))
    assert pipe.run_pipeline(build_parser().parse_args([*resume, "--force-stage"])) == 0
    assert json.loads(meta.read_text(encoding="utf-8")) == {"input_kind": "subtitle"}
    assert calls == ["Engine.audio", "Engine.asr", "translate", "translate", "translate"]

    assert pipe.run_pipeline(build_parser().parse_args(base)) == 0
    assert calls[-3:] == ["Engine.audio", "Engine.asr", "translate"]
    original = video.stat()
    video.write_bytes(b"bravo")
    os.utime(video, ns=(original.st_atime_ns, original.st_mtime_ns))
    with pytest.raises(ValueError, match="cache provenance is missing or mismatched"):
        pipe.run_pipeline(build_parser().parse_args(resume))
    assert pipe.run_pipeline(build_parser().parse_args(base)) == 0
    assert len(list(pipe.CACHE_DIR.glob("*/input_meta.json"))) == 2
    assert calls[-3:] == ["Engine.audio", "Engine.asr", "translate"]

    subtitle = tmp_path / "demo.srt"
    write_srt(subtitle, [Cue(1, 0.0, 2.0, "subtitle")])
    subtitle_args = ["--input", str(subtitle), "--profile", "gtx-low"]
    with pytest.raises(ValueError, match="cache provenance is missing or mismatched"):
        pipe.run_pipeline(build_parser().parse_args([*subtitle_args, "--from-stage", "translate"]))
    assert pipe.run_pipeline(build_parser().parse_args(subtitle_args)) == 0
    assert pipe.run_pipeline(build_parser().parse_args([*subtitle_args, "--from-stage", "translate"])) == 0


def test_same_language_keeps_source_subtitle_distinct(stub_pipeline, tmp_path) -> None:
    pipe, _ = stub_pipeline
    subtitle = tmp_path / "demo.srt"
    write_srt(subtitle, [Cue(1, 0.0, 2.0, "original")])
    args = build_parser().parse_args([
        "--input", str(subtitle), "--run", "same_lang", "--profile", "gtx-low",
        "--source-lang", "en", "--target-lang", "en",
    ])
    assert pipe.run_pipeline(args) == 0
    output = pipe.OUTPUT_DIR / "same_lang"
    assert read_srt(output / "demo.src.srt")[0].text == "original"
    assert read_srt(output / "demo.en.srt")[0].text == "ORIGINAL"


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


def test_all_global_target_languages_prompts_metadata_and_surface_sync() -> None:
    expected = ("en", "vi", "es", "fr", "de", "pt", "id", "th", "ja", "ko", "zh")
    assert TARGET_LANGS == expected

    for tgt in expected:
        prompt, rules = load_translation_rules(source_lang="auto", target_lang=tgt, pronouns="polite")
        assert rules["target_lang"] == tgt
        assert "polite" in rules["pronoun_rule"]
        if tgt == "vi":
            assert "tiếng Việt" in prompt
        else:
            assert TARGET_LANG_NAMES[tgt] in prompt
        iso3 = TARGET_LANG_ISO639_2[tgt]
        assert len(iso3) == 3 and iso3.isalpha()

    with pytest.raises(ValueError, match="Unsupported target_lang"):
        load_translation_rules(source_lang="ja", target_lang="xx")

    # Ensure Extension/popup.html and Translate-Sub.ps1 expose the exact same 11 target languages
    repo_root = Path(__file__).resolve().parents[1]
    popup_html = (repo_root / "Extension" / "popup.html").read_text(encoding="utf-8")
    select_match = re.search(r'<select id="targetLangSelect">(.*?)</select>', popup_html, re.S)
    assert select_match is not None
    popup_langs = tuple(re.findall(r'<option value="([^"]+)">', select_match.group(1)))
    assert popup_langs == expected

    ps1_text = (repo_root / "Translate-Sub.ps1").read_text(encoding="utf-8")
    vs_match = re.search(r'\[ValidateSet\(([^)]+)\)\]\s*\[string\]\$TargetLang', ps1_text)
    assert vs_match is not None
    ps1_langs = tuple(re.findall(r'"([^"]+)"', vs_match.group(1)))
    assert ps1_langs == expected


def test_target_aware_script_residue_guards() -> None:
    # Latin / Thai non-CJK targets reject CJK & Hangul residue, accept native outputs
    native_samples = {
        "en": "Good morning, everyone!",
        "vi": "Chào buổi sáng mọi người!",
        "es": "¡Buenos días a todos!",
        "fr": "Bonjour tout le monde !",
        "de": "Guten Morgen zusammen!",
        "pt": "Bom dia a todos!",
        "id": "Selamat pagi semuanya!",
        "th": "สวัสดีตอนเช้าทุกคน",
    }
    for tgt, ok_text in native_samples.items():
        assert check_target_script_residue(ok_text, tgt, source_lang="ja") is None
        assert check_target_script_residue("おはようございます", tgt, source_lang="ja") == "cjk_residue"
        assert check_target_script_residue("안녕하세요", tgt, source_lang="ko") == "korean_residue"

    # Thai target catches untranslated English leak while allowing Thai + acronym
    assert check_target_script_residue("This is a test for the system", "th", source_lang="en") == "english_leak"
    assert check_target_script_residue("ใช้ AI ทดสอบวันนี้", "th", source_lang="en") is None

    # Japanese target allows Kanji+Kana and short Kanji, rejects Hangul, Chinese-only sentences, and English leaks
    assert check_target_script_residue("おはようございます", "ja", source_lang="en") is None
    assert check_target_script_residue("大丈夫", "ja", source_lang="zh") is None
    assert check_target_script_residue("안녕하세요", "ja", source_lang="ko") == "korean_residue"
    assert check_target_script_residue("这是一段很长的中文句子测试", "ja", source_lang="zh") == "chinese_residue"
    assert check_target_script_residue("The weather is very nice today", "ja", source_lang="en") == "english_leak"

    # Korean target allows Hangul, rejects Kana/Han and English leaks
    assert check_target_script_residue("안녕하세요, 오늘 날씨가 정말 좋네요", "ko", source_lang="ja") is None
    assert check_target_script_residue("おはようございます", "ko", source_lang="ja") == "cjk_residue"
    assert check_target_script_residue("今天天气真好", "ko", source_lang="zh") == "cjk_residue"
    assert check_target_script_residue("The weather is very nice today", "ko", source_lang="en") == "english_leak"

    # Simplified Chinese target allows Han, rejects Kana, Hangul, and English leaks
    assert check_target_script_residue("今天天气真好", "zh", source_lang="ja") is None
    assert check_target_script_residue("おはようございます", "zh", source_lang="ja") == "japanese_residue"
    assert check_target_script_residue("안녕하세요", "zh", source_lang="ko") == "korean_residue"
    assert check_target_script_residue("The weather is very nice today", "zh", source_lang="en") == "english_leak"

    # English -> Spanish catches verbatim untranslated English echo
    assert (
        _needs_repair(
            "The weather is really nice today.",
            "The weather is really nice today.",
            [],
            source_lang="en",
            target_lang="es",
        )
        == "untranslated_source_echo"
    )
    assert (
        _needs_repair(
            "The weather is really nice today.",
            "El clima está muy bonito hoy.",
            [],
            source_lang="en",
            target_lang="es",
        )
        is None
    )


def test_translate_segments_global_targets_es_ja_and_passthrough() -> None:
    # 1) JA -> ES with auto-glossary
    segments_ja = [
        {"id": 1, "start": 0.0, "end": 2.0, "src": "健太、おはよう！"},
        {"id": 2, "start": 2.0, "end": 4.0, "src": "今日は学校へ行こう。"},
    ]
    client_es = _FakeTranslateClient(
        [
            {"theme": "Episodio escolar", "terms": [{"src": "健太", "tgt": "Kenta"}]},
            {
                "translations": [
                    {"id": 1, "text": "¡Buenos días, Kenta!"},
                    {"id": 2, "text": "Vamos a la escuela hoy."},
                ]
            },
        ]
    )
    sys_es, rules_es = load_translation_rules(source_lang="ja", target_lang="es")
    out_es, audit_es = translate_segments(
        segments_ja, client_es, system_prompt=sys_es, rules=rules_es, batch_size=4, auto_glossary=True
    )
    assert [row["text"] for row in out_es] == ["¡Buenos días, Kenta!", "Vamos a la escuela hoy."]
    assert audit_es["repairs"] == []
    assert audit_es["flagged"] == []

    # 2) EN -> JA must NOT falsely trigger cjk_residue repair on valid Japanese output
    segments_en = [{"id": 1, "start": 0.0, "end": 2.0, "src": "Good morning, Kenta!"}]
    client_ja = _FakeTranslateClient([{"translations": [{"id": 1, "text": "おはよう、健太！"}]}])
    sys_ja, rules_ja = load_translation_rules(source_lang="en", target_lang="ja")
    out_ja, audit_ja = translate_segments(
        segments_en, client_ja, system_prompt=sys_ja, rules=rules_ja, batch_size=4, auto_glossary=False
    )
    assert out_ja[0]["text"] == "おはよう、健太！"
    assert audit_ja["repairs"] == []
    assert audit_ja["flagged"] == []

    # 3) JA -> JA same-language passthrough skips LLM completely
    sys_same, rules_same = load_translation_rules(source_lang="ja", target_lang="ja")
    out_same, audit_same = translate_segments(
        segments_ja, None, system_prompt=sys_same, rules=rules_same, batch_size=4, auto_glossary=False
    )
    assert [row["text"] for row in out_same] == ["健太、おはよう！", "今日は学校へ行こう。"]
    assert audit_same["target_lang"] == "ja"


def test_pipeline_mux_uses_iso639_2_for_global_target_lang(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import Engine.pipeline as pipe

    video_in = tmp_path / "demo.mp4"
    video_in.write_bytes(b"fake-mp4")
    provenance = pipe._input_provenance(video_in, "video")
    cache_run = tmp_path / "Cache" / f"mux_es_test_video_{pipe._hash_payload(provenance)}"
    cache_run.mkdir(parents=True)
    write_srt(cache_run / "src.srt", [Cue(1, 0.0, 2.0, "こんにちは")])
    (cache_run / "segments.json").write_text(
        '[{"id":1,"start":0.0,"end":2.0,"src":"こんにちは"}]',
        encoding="utf-8",
    )

    mux_langs: list[str] = []

    def _fake_mux(_ffmpeg: Any, _vid: Any, _srt: Any, _out: Any, *, lang: str = "vie") -> None:
        mux_langs.append(lang)

    def _fake_translate_stage(
        segments_path: Path,
        out_srt: Path,
        audit_out: Path,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        write_srt(out_srt, [Cue(1, 0.0, 2.0, "Hola")])
        audit_out.write_text('{"total_cues": 1}\n', encoding="utf-8")
        return {"total_cues": 1}

    monkeypatch.setattr(pipe, "CACHE_DIR", tmp_path / "Cache")
    monkeypatch.setattr(pipe, "OUTPUT_DIR", tmp_path / "Output")
    monkeypatch.setattr(pipe, "run_translate_stage", _fake_translate_stage)
    monkeypatch.setattr(pipe, "mux_softsub", _fake_mux)

    ns = argparse.Namespace(
        input=video_in,
        run="mux_es_test",
        profile="gtx-low",
        source_lang="ja",
        target_lang="es",
        asr=None,
        llm=None,
        start=None,
        duration=None,
        no_demucs=True,
        from_stage="translate",
        force_stage=True,  # This fixture supplies synthetic ASR artifacts without a stage manifest.
        glossary=None,
        pronouns=None,
        batch_size=8,
        gpu_layers=99,
        no_align=True,
        no_auto_glossary=True,
        no_wrap=True,
        mux=True,
    )
    assert pipe.run_pipeline(ns) == 0
    assert mux_langs == ["spa"]


def test_build_and_write_bilingual_srt_and_validation(tmp_path: Path) -> None:
    src_cues = [
        Cue(1, 0.0, 2.0, "おはようございます"),
        Cue(2, 2.5, 4.5, "OK"),
        Cue(3, 5.0, 8.0, "今日はいい天気ですね"),
    ]
    tgt_cues = [
        Cue(1, 0.0, 2.0, "Chào buổi sáng"),
        Cue(2, 2.5, 4.5, "OK"),
        Cue(3, 5.0, 8.0, "Hôm nay thời tiết\nthật đẹp nhỉ"),
    ]

    out_path = tmp_path / "episode01.vi.bilingual.srt"
    written = write_bilingual_srt(out_path, src_cues, tgt_cues, translated_first=True)
    assert len(written) == 3
    assert written[0].text == "Chào buổi sáng\nおはようございます"
    # Identical source and target text must not be duplicated onto two lines
    assert written[1].text == "OK"
    assert written[2].text == "Hôm nay thời tiết\nthật đẹp nhỉ\n今日はいい天気ですね"

    reloaded = read_srt(out_path)
    assert [c.text for c in reloaded] == [c.text for c in written]

    src_first = build_bilingual_cues(src_cues[:1], tgt_cues[:1], translated_first=False)
    assert src_first[0].text == "おはようございます\nChào buổi sáng"

    with pytest.raises(ValueError, match="cue count mismatch"):
        build_bilingual_cues(src_cues, tgt_cues[:2])

    shifted_tgt = [Cue(1, 0.25, 2.0, "Chào buổi sáng")]
    with pytest.raises(ValueError, match="timestamp mismatch"):
        build_bilingual_cues(src_cues[:1], shifted_tgt)


def test_pipeline_bilingual_export_and_alignment_guard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json
    import Engine.pipeline as pipe

    # CLI parser exposes --bilingual (default False)
    parsed_default = build_parser().parse_args(["--input", "sample.mp4"])
    assert parsed_default.bilingual is False
    parsed_bilingual = build_parser().parse_args(["--input", "sample.mp4", "--bilingual"])
    assert parsed_bilingual.bilingual is True

    # PowerShell wrapper exposes -Bilingual and forwards --bilingual
    repo_root = Path(__file__).resolve().parents[1]
    ps1_text = (repo_root / "Translate-Sub.ps1").read_text(encoding="utf-8")
    assert "[switch]$Bilingual" in ps1_text
    assert "--bilingual" in ps1_text

    sub_in = tmp_path / "clip.srt"
    write_srt(sub_in, [Cue(1, 0.0, 2.0, "こんにちは"), Cue(2, 2.5, 4.5, "ありがとう")])

    def _fake_translate_ok(
        segments_path: Path,
        out_srt: Path,
        audit_out: Path,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        write_srt(out_srt, [Cue(1, 0.0, 2.0, "Xin chào"), Cue(2, 2.5, 4.5, "Cảm ơn")])
        audit_out.write_text('{"total_cues": 2}\n', encoding="utf-8")
        return {"total_cues": 2}

    monkeypatch.setattr(pipe, "CACHE_DIR", tmp_path / "Cache")
    monkeypatch.setattr(pipe, "OUTPUT_DIR", tmp_path / "Output")
    monkeypatch.setattr(pipe, "run_translate_stage", _fake_translate_ok)

    # 1) Default (bilingual=False): no .bilingual.srt file created
    ns_plain = argparse.Namespace(
        input=sub_in,
        run="plain_run",
        profile="gtx-low",
        source_lang="ja",
        target_lang="vi",
        asr=None,
        llm=None,
        start=None,
        duration=None,
        no_demucs=True,
        from_stage=None,
        glossary=None,
        pronouns=None,
        batch_size=8,
        gpu_layers=99,
        no_align=True,
        no_auto_glossary=True,
        no_wrap=True,
        bilingual=False,
        mux=False,
    )
    assert pipe.run_pipeline(ns_plain) == 0
    plain_dir = tmp_path / "Output" / "plain_run"
    assert not (plain_dir / "clip.vi.bilingual.srt").exists()
    plain_audit = json.loads((plain_dir / "audit_report.json").read_text(encoding="utf-8"))
    assert plain_audit["outputs"]["bilingual_srt"] is None

    # 2) Bilingual enabled (bilingual=True): writes *.vi.bilingual.srt + records in audit_report.json
    ns_bi = argparse.Namespace(**{**vars(ns_plain), "run": "bi_run", "bilingual": True})
    assert pipe.run_pipeline(ns_bi) == 0
    bi_dir = tmp_path / "Output" / "bi_run"
    bi_path = bi_dir / "clip.vi.bilingual.srt"
    assert bi_path.is_file()
    bi_cues = read_srt(bi_path)
    assert len(bi_cues) == 2
    assert bi_cues[0].text == "Xin chào\nこんにちは"
    assert bi_cues[1].text == "Cảm ơn\nありがとう"
    bi_audit = json.loads((bi_dir / "audit_report.json").read_text(encoding="utf-8"))
    assert bi_audit["outputs"]["bilingual_srt"] == str(bi_path)

    # 3) Alignment mismatch must NOT emit a broken .bilingual.srt
    def _fake_translate_shifted(
        segments_path: Path,
        out_srt: Path,
        audit_out: Path,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        write_srt(out_srt, [Cue(1, 0.5, 2.0, "Xin chào"), Cue(2, 2.5, 4.5, "Cảm ơn")])
        audit_out.write_text('{"total_cues": 2}\n', encoding="utf-8")
        return {"total_cues": 2}

    monkeypatch.setattr(pipe, "run_translate_stage", _fake_translate_shifted)
    ns_bad = argparse.Namespace(**{**vars(ns_bi), "run": "bi_bad_align"})
    with pytest.raises(RuntimeError, match="1-to-1 subtitle alignment mismatch"):
        pipe.run_pipeline(ns_bad)
    assert not (tmp_path / "Output" / "bi_bad_align" / "clip.vi.bilingual.srt").exists()
