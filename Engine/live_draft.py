"""Unicode character-level LocalAgreement-2 hypothesis stabilizer for live ASR drafts."""

from __future__ import annotations

import re

_HAS_UNSPACED_CJK_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")


def _longest_common_prefix(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


class HypothesisBuffer:
    """Stabilize progressive ASR hypotheses across growing-window snapshots."""

    def __init__(self) -> None:
        self._prev: str = ""
        self._committed: str = ""

    def reset(self) -> None:
        """Clear prior hypothesis state on finalized utterance commit or stream reset."""
        self._prev = ""
        self._committed = ""

    def update(self, raw_text: str, *, lang: str = "") -> tuple[str, str]:
        """Compare raw_text against previous hypothesis and return (committed, volatile_draft)."""
        text = re.sub(r"\s+", " ", raw_text).strip()
        if not text:
            return self._committed, ""

        if not self._prev:
            self._prev = text
            return "", text

        lcp_len = _longest_common_prefix(self._prev, text)
        lcp = text[:lcp_len]
        lang_low = (lang or "").strip().lower()
        is_unspaced = lang_low in ("ja", "zh") or (
            lang_low not in ("en", "ko") and bool(_HAS_UNSPACED_CJK_RE.search(text))
        )

        if 0 < lcp_len < len(text):
            if is_unspaced:
                # Trim 1 trailing char to prevent premature kana->kanji / Chinese homophone lock-in.
                lcp = text[: lcp_len - 1]
            else:
                # Snap English/Korean prefix back to word boundary when diverging mid-word.
                if not text[lcp_len].isspace() and not lcp[-1].isspace():
                    last_sp = lcp.rfind(" ")
                    lcp = lcp[:last_sp] if last_sp != -1 else ""

        lcp_clean = lcp.rstrip()
        if text.startswith(self._committed):
            if len(lcp_clean) > len(self._committed):
                self._committed = lcp_clean
        else:
            self._committed = lcp_clean

        self._prev = text
        tail = text[len(self._committed) :].lstrip()
        return self._committed, tail
