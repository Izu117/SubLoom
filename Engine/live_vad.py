"""Streaming CPU Silero VAD speech segmenter for live audio capture."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from Engine.config import configure_env

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512  # Silero VAD requires 512 samples (32 ms) at 16 kHz.
FRAME_MS = FRAME_SAMPLES * 1000.0 / SAMPLE_RATE


@dataclass
class SpeechSegment:
    """One finalized speech chunk ready for ASR."""

    audio: np.ndarray
    duration_sec: float
    forced_split: bool = False


def _rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(math.sqrt(float(np.mean(np.square(samples, dtype=np.float64)))))


class _SileroFrameScorer:
    """Lazy CPU Silero VAD scorer with explicit state reset."""

    def __init__(self) -> None:
        self._model = None
        self._torch = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        configure_env()
        import torch
        from silero_vad import load_silero_vad

        self._torch = torch
        prev_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            self._model = load_silero_vad()
        finally:
            torch.set_num_threads(prev_threads)

    def __call__(self, frame: np.ndarray) -> float:
        self._ensure_loaded()
        assert self._torch is not None and self._model is not None
        with self._torch.no_grad():
            tensor = self._torch.from_numpy(frame.astype(np.float32, copy=False))
            return float(self._model(tensor, SAMPLE_RATE).item())

    def reset(self) -> None:
        if self._model is not None:
            self._model.reset_states()


class StreamingSpeechSegmenter:
    """Frame-by-frame streaming speech segmenter over mono 16 kHz float32 audio."""

    def __init__(
        self,
        *,
        threshold: float = 0.35,
        min_speech_ms: int = 350,
        min_silence_ms: int = 420,
        pre_pad_ms: int = 250,
        max_speech_ms: int = 5500,
        min_rms: float = 0.004,
        speech_prob_fn: Callable[[np.ndarray], float] | None = None,
    ) -> None:
        self.threshold = float(threshold)
        self.min_speech_frames = max(1, round(min_speech_ms / FRAME_MS))
        self.min_silence_frames = max(1, round(min_silence_ms / FRAME_MS))
        self.pre_pad_frames = max(1, round(pre_pad_ms / FRAME_MS))
        self.max_speech_frames = max(self.min_speech_frames + 2, round(max_speech_ms / FRAME_MS))
        self.min_rms = float(min_rms)

        self._silero_scorer = None if speech_prob_fn is not None else _SileroFrameScorer()
        self._prob_fn: Callable[[np.ndarray], float] = (
            speech_prob_fn if speech_prob_fn is not None else self._silero_scorer  # type: ignore[assignment]
        )

        self._remainder = np.zeros(0, dtype=np.float32)
        self._pre_ring: deque[np.ndarray] = deque(maxlen=self.pre_pad_frames)
        self._active_frames: list[np.ndarray] = []
        self._active_voiced: list[bool] = []
        self._in_speech = False
        self._voiced_frames = 0
        self._silence_frames = 0
        self._last_peek_frames = 0

    def set_threshold(self, threshold: float) -> None:
        """Update VAD trigger threshold live without dropping buffered state."""
        self.threshold = max(0.05, min(0.95, float(threshold)))

    def reset(self) -> None:
        """Clear all audio buffers and reset VAD recurrent states."""
        self._remainder = np.zeros(0, dtype=np.float32)
        self._pre_ring.clear()
        self._active_frames.clear()
        self._active_voiced.clear()
        self._in_speech = False
        self._voiced_frames = 0
        self._silence_frames = 0
        self._last_peek_frames = 0
        if self._silero_scorer is not None:
            self._silero_scorer.reset()

    def _emit_if_valid(
        self, frames: list[np.ndarray], *, voiced_count: int, forced_split: bool
    ) -> SpeechSegment | None:
        if not frames:
            return None
        if not forced_split and voiced_count < self.min_speech_frames:
            return None
        audio = np.concatenate(frames).astype(np.float32, copy=False)
        if audio.size < int(SAMPLE_RATE * 0.2):
            return None
        if _rms(audio) < self.min_rms:
            return None
        return SpeechSegment(
            audio=audio,
            duration_sec=round(audio.size / SAMPLE_RATE, 3),
            forced_split=forced_split,
        )

    def _finalize_silence(self) -> SpeechSegment | None:
        # Keep up to 4 trailing silence frames (128 ms) as post-padding so word endings aren't clipped.
        keep_tail = 4
        trim = max(0, self._silence_frames - keep_tail)
        frames = self._active_frames[: len(self._active_frames) - trim] if trim else list(self._active_frames)
        seg = self._emit_if_valid(frames, voiced_count=self._voiced_frames, forced_split=False)
        self._active_frames.clear()
        self._active_voiced.clear()
        self._in_speech = False
        self._voiced_frames = 0
        self._silence_frames = 0
        self._last_peek_frames = 0
        return seg

    def _split_at_low_energy(self) -> SpeechSegment | None:
        search_frames = min(len(self._active_frames) - 1, max(1, round(800 / FRAME_MS)))
        start_idx = max(self.min_speech_frames, len(self._active_frames) - search_frames)
        min_idx = min(range(start_idx, len(self._active_frames)), key=lambda i: _rms(self._active_frames[i]))
        head = self._active_frames[: min_idx + 1]
        tail = self._active_frames[min_idx + 1 :]
        tail_voiced = self._active_voiced[min_idx + 1 :]
        seg = self._emit_if_valid(head, voiced_count=max(self._voiced_frames, self.min_speech_frames), forced_split=True)
        if tail and any(tail_voiced):
            self._active_frames = tail
            self._active_voiced = tail_voiced
            self._in_speech = True
            self._voiced_frames = sum(1 for v in tail_voiced if v)
            trailing_silence = 0
            for v in reversed(tail_voiced):
                if v:
                    break
                trailing_silence += 1
            self._silence_frames = trailing_silence
        else:
            self._active_frames.clear()
            self._active_voiced.clear()
            self._in_speech = False
            self._voiced_frames = 0
            self._silence_frames = 0
        self._last_peek_frames = 0
        return seg

    def peek_active(
        self, *, min_voiced_ms: int = 350, interval_ms: int = 600
    ) -> np.ndarray | None:
        """Non-destructively snapshot current active speech buffer for interim draft ASR."""
        if not self._in_speech:
            return None
        min_voiced_frames = max(1, round(min_voiced_ms / FRAME_MS))
        if self._voiced_frames < min_voiced_frames:
            return None
        min_interval_frames = max(1, round(interval_ms / FRAME_MS))
        if (len(self._active_frames) - self._last_peek_frames) < min_interval_frames:
            return None
        audio = np.concatenate(self._active_frames).astype(np.float32, copy=False)
        if _rms(audio) < self.min_rms:
            return None
        self._last_peek_frames = len(self._active_frames)
        return audio

    def push(self, audio_f32: np.ndarray) -> list[SpeechSegment]:
        """Consume mono 16 kHz float32 samples and emit completed speech segments."""
        chunk = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            return []

        buf = chunk if self._remainder.size == 0 else np.concatenate((self._remainder, chunk))
        full_len = (buf.size // FRAME_SAMPLES) * FRAME_SAMPLES
        self._remainder = buf[full_len:].copy()

        emitted: list[SpeechSegment] = []
        for pos in range(0, full_len, FRAME_SAMPLES):
            frame = buf[pos : pos + FRAME_SAMPLES]
            prob = float(self._prob_fn(frame))
            is_voiced = prob >= self.threshold

            if not self._in_speech:
                if is_voiced:
                    self._in_speech = True
                    pre = list(self._pre_ring)
                    self._active_frames = pre + [frame]
                    self._active_voiced = [False] * len(pre) + [True]
                    self._pre_ring.clear()
                    self._voiced_frames = 1
                    self._silence_frames = 0
                else:
                    self._pre_ring.append(frame)
                continue

            self._active_frames.append(frame)
            self._active_voiced.append(is_voiced)
            if is_voiced:
                self._voiced_frames += 1
                self._silence_frames = 0
            else:
                self._silence_frames += 1
                if self._silence_frames >= self.min_silence_frames:
                    seg = self._finalize_silence()
                    if seg is not None:
                        emitted.append(seg)
                    continue

            if len(self._active_frames) >= self.max_speech_frames:
                seg = self._split_at_low_energy()
                if seg is not None:
                    emitted.append(seg)

        return emitted

    def flush(self) -> list[SpeechSegment]:
        """Emit any currently buffered active speech (e.g., on pause or stream end)."""
        if not self._in_speech:
            self._remainder = np.zeros(0, dtype=np.float32)
            return []
        if self._remainder.size > 0:
            self._active_frames.append(self._remainder)
            self._active_voiced.append(False)
            self._remainder = np.zeros(0, dtype=np.float32)
        seg = self._emit_if_valid(
            list(self._active_frames), voiced_count=self._voiced_frames, forced_split=False
        )
        self._active_frames.clear()
        self._active_voiced.clear()
        self._in_speech = False
        self._voiced_frames = 0
        self._silence_frames = 0
        self._last_peek_frames = 0
        self._pre_ring.clear()
        return [seg] if seg is not None else []
