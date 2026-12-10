"""Streaming CPU Silero VAD with dual-threshold hysteresis, adaptive endpointing, and speaker-change detection."""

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

# Precomputed Hann window and 12 log-spaced speech-band (300..3800 Hz) FFT bin edges for 512-sample frames.
_HANN_512 = np.hanning(FRAME_SAMPLES).astype(np.float32)
_FREQS_512 = np.fft.rfftfreq(FRAME_SAMPLES, d=1.0 / SAMPLE_RATE)
_BAND_EDGES_HZ = np.geomspace(300.0, 3800.0, 13)
_BAND_MASKS: list[np.ndarray] = [
    (_FREQS_512 >= _BAND_EDGES_HZ[i]) & (_FREQS_512 < _BAND_EDGES_HZ[i + 1])
    for i in range(12)
]
_SPEECH_MASK = (_FREQS_512 >= 300.0) & (_FREQS_512 <= 3800.0)
_SPEECH_FREQS = _FREQS_512[_SPEECH_MASK]


@dataclass
class SpeechSegment:
    """One finalized speech chunk ready for ASR with speaker turn metadata."""

    audio: np.ndarray
    duration_sec: float
    forced_split: bool = False
    speaker_id: str = "S1"
    speaker_changed: bool = False
    split_reason: str = "silence"


def _rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(math.sqrt(float(np.mean(np.square(samples, dtype=np.float64)))))


def extract_voice_signature(frame: np.ndarray) -> np.ndarray | None:
    """Extract a volume-invariant 14-dim speech timbre + pitch signature (300-3800 Hz, BGM-resistant).

    Returns a unit-L2 normalized float32 vector, or None if frame energy is too low.
    """
    if frame.size != FRAME_SAMPLES:
        return None
    rms = _rms(frame)
    if rms < 0.006:
        return None

    # 12 log-energy sub-bands across 300..3800 Hz (ignores low BGM bass <300 Hz & high hiss >3.8 kHz).
    mag = np.abs(np.fft.rfft(frame * _HANN_512)) + 1e-7
    power = mag * mag
    bands = np.empty(12, dtype=np.float32)
    for i, mask in enumerate(_BAND_MASKS):
        vals = power[mask]
        bands[i] = float(np.log1p(np.mean(vals) * 1e4)) if vals.size else 0.0

    # Mean-center bands so loudness variations do not look like speaker changes.
    bands = bands - float(np.mean(bands))

    # Spectral centroid in 300..3800 Hz (normalized to ~[-1, 1]).
    sp_mag = mag[_SPEECH_MASK]
    sp_sum = float(np.sum(sp_mag)) + 1e-7
    centroid_hz = float(np.sum(_SPEECH_FREQS * sp_mag) / sp_sum)
    centroid_feat = (centroid_hz - 1400.0) / 900.0

    # Pitch proxy via autocorrelation peak in human F0 range (85..340 Hz -> lags 47..188 at 16 kHz).
    centered = frame - float(np.mean(frame))
    ac = np.correlate(centered, centered, mode="full")[FRAME_SAMPLES - 1 :]
    e0 = float(ac[0]) + 1e-8
    pitch_slice = ac[47:189]
    if pitch_slice.size > 0:
        best_offset = int(np.argmax(pitch_slice))
        best_lag = 47 + best_offset
        voicing = float(pitch_slice[best_offset]) / e0
        f0_hz = SAMPLE_RATE / float(best_lag) if voicing > 0.28 else 160.0
    else:
        f0_hz = 160.0
    # Weight pitch slightly stronger so male (~110 Hz) vs female (~220 Hz) voices separate cleanly.
    pitch_feat = ((f0_hz - 165.0) / 70.0) * 1.35

    vec = np.concatenate(
        (bands, np.array([centroid_feat * 1.15, pitch_feat], dtype=np.float32))
    ).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6 or not math.isfinite(norm):
        return None
    return vec / norm


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    sim = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return 1.0 - sim


class _SpeakerTracker:
    """Lightweight rolling speaker bank (up to 4 speakers) for turn-taking and speaker-change detection."""

    def __init__(
        self,
        *,
        change_distance: float = 0.34,
        match_distance: float = 0.28,
        confirm_frames: int = 5,
        max_speakers: int = 4,
    ) -> None:
        self.change_distance = float(change_distance)
        self.match_distance = float(match_distance)
        self.confirm_frames = max(2, int(confirm_frames))
        self.max_speakers = max(2, int(max_speakers))

        self._bank: list[tuple[str, np.ndarray]] = []
        self._active_id: str = "S1"
        self._utterance_ema: np.ndarray | None = None
        self._utterance_samples: int = 0
        self._candidate_vecs: list[np.ndarray] = []

    @property
    def active_speaker_id(self) -> str:
        return self._active_id

    def reset_session(self) -> None:
        self._bank.clear()
        self._active_id = "S1"
        self._utterance_ema = None
        self._utterance_samples = 0
        self._candidate_vecs.clear()

    def reset_utterance(self) -> None:
        self._utterance_ema = None
        self._utterance_samples = 0
        self._candidate_vecs.clear()

    def _assign_speaker(self, centroid: np.ndarray) -> tuple[str, bool]:
        """Match centroid to an existing speaker in the rolling bank or register a new one."""
        norm = float(np.linalg.norm(centroid))
        if norm < 1e-6:
            return self._active_id, False
        unit = centroid / norm

        best_idx = -1
        best_dist = float("inf")
        for idx, (_sid, ref) in enumerate(self._bank):
            d = _cosine_distance(unit, ref)
            if d < best_dist:
                best_dist = d
                best_idx = idx

        prev_id = self._active_id
        if best_idx >= 0 and best_dist <= self.match_distance:
            sid, ref = self._bank[best_idx]
            updated = 0.80 * ref + 0.20 * unit
            u_norm = float(np.linalg.norm(updated))
            if u_norm > 1e-6:
                updated = updated / u_norm
            # Move matched speaker to most-recently-used slot.
            self._bank.pop(best_idx)
            self._bank.append((sid, updated))
            self._active_id = sid
        else:
            if len(self._bank) >= self.max_speakers:
                # Reuse the oldest speaker slot name if we exceed max_speakers.
                old_id, _ = self._bank.pop(0)
                sid = old_id
            else:
                sid = f"S{len(self._bank) + 1}"
            self._bank.append((sid, unit))
            self._active_id = sid

        changed = bool(prev_id and self._active_id != prev_id and len(self._bank) > 1)
        return self._active_id, changed

    def observe_voiced_frame(self, sig: np.ndarray | None, *, allow_split: bool) -> bool:
        """Update utterance speaker EMA; returns True if a sustained speaker change is confirmed."""
        if sig is None:
            return False

        if self._utterance_ema is None:
            self._utterance_ema = sig.copy()
            self._utterance_samples = 1
            self._candidate_vecs.clear()
            return False

        dist = _cosine_distance(self._utterance_ema, sig)
        if allow_split and self._utterance_samples >= 8 and dist >= self.change_distance:
            # Verify candidate frames are internally consistent (not random transient noise).
            if self._candidate_vecs:
                cand_mean = np.mean(self._candidate_vecs, axis=0)
                c_norm = float(np.linalg.norm(cand_mean))
                if c_norm > 1e-6 and _cosine_distance(cand_mean / c_norm, sig) > self.change_distance:
                    self._candidate_vecs = [sig]
                    return False
            self._candidate_vecs.append(sig)
            if len(self._candidate_vecs) >= self.confirm_frames:
                return True
            return False

        # Frame matches current speaker -> decay any transient candidate streak and update EMA.
        if self._candidate_vecs:
            self._candidate_vecs.clear()
        alpha = 0.18 if self._utterance_samples >= 6 else 0.35
        blended = (1.0 - alpha) * self._utterance_ema + alpha * sig
        b_norm = float(np.linalg.norm(blended))
        if b_norm > 1e-6:
            self._utterance_ema = blended / b_norm
        self._utterance_samples += 1
        return False

    def finalize_utterance(self) -> tuple[str, bool]:
        """Assign speaker ID for the completed utterance."""
        if self._utterance_ema is None:
            return self._active_id, False
        return self._assign_speaker(self._utterance_ema)

    def promote_candidate_as_new_utterance(self) -> None:
        """Start the next utterance's EMA from the confirmed new-speaker candidate frames."""
        if self._candidate_vecs:
            mean_vec = np.mean(self._candidate_vecs, axis=0).astype(np.float32)
            n = float(np.linalg.norm(mean_vec))
            self._utterance_ema = (mean_vec / n) if n > 1e-6 else None
            self._utterance_samples = len(self._candidate_vecs)
        else:
            self._utterance_ema = None
            self._utterance_samples = 0
        self._candidate_vecs.clear()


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
    """Frame-by-frame streaming speech segmenter with hysteresis, adaptive pauses, and speaker-change splits."""

    def __init__(
        self,
        *,
        threshold: float = 0.35,
        min_speech_ms: int = 280,
        min_silence_ms: int = 320,
        pre_pad_ms: int = 220,
        max_speech_ms: int = 3800,
        min_rms: float = 0.004,
        enable_speaker_split: bool = True,
        speech_prob_fn: Callable[[np.ndarray], float] | None = None,
        signature_fn: Callable[[np.ndarray], np.ndarray | None] | None = None,
    ) -> None:
        self.threshold = float(threshold)
        self.end_threshold = max(0.10, self.threshold - 0.14)
        self.min_speech_frames = max(1, round(min_speech_ms / FRAME_MS))
        self.min_silence_frames = max(2, round(min_silence_ms / FRAME_MS))
        self.pre_pad_frames = max(1, round(pre_pad_ms / FRAME_MS))
        self.max_speech_frames = max(self.min_speech_frames + 4, round(max_speech_ms / FRAME_MS))
        self.min_rms = float(min_rms)
        self.enable_speaker_split = bool(enable_speaker_split)

        self._silero_scorer = None if speech_prob_fn is not None else _SileroFrameScorer()
        self._prob_fn: Callable[[np.ndarray], float] = (
            speech_prob_fn if speech_prob_fn is not None else self._silero_scorer  # type: ignore[assignment]
        )
        self._sig_fn: Callable[[np.ndarray], np.ndarray | None] = (
            signature_fn if signature_fn is not None else extract_voice_signature
        )
        self._speaker = _SpeakerTracker()

        self._remainder = np.zeros(0, dtype=np.float32)
        self._pre_ring: deque[np.ndarray] = deque(maxlen=self.pre_pad_frames)
        self._active_frames: list[np.ndarray] = []
        self._active_voiced: list[bool] = []
        self._active_probs: list[float] = []
        self._in_speech = False
        self._onset_streak = 0
        self._voiced_frames = 0
        self._silence_frames = 0
        self._last_peek_frames = 0

    def set_threshold(self, threshold: float) -> None:
        """Update VAD trigger threshold live with matching hysteresis deactivation band."""
        self.threshold = max(0.05, min(0.95, float(threshold)))
        self.end_threshold = max(0.08, self.threshold - 0.14)

    def reset(self) -> None:
        """Clear all audio buffers, speaker bank, and VAD recurrent states."""
        self._remainder = np.zeros(0, dtype=np.float32)
        self._pre_ring.clear()
        self._active_frames.clear()
        self._active_voiced.clear()
        self._active_probs.clear()
        self._in_speech = False
        self._onset_streak = 0
        self._voiced_frames = 0
        self._silence_frames = 0
        self._last_peek_frames = 0
        self._speaker.reset_session()
        if self._silero_scorer is not None:
            self._silero_scorer.reset()

    def _effective_silence_frames(self) -> int:
        """Tighten pause duration as the current utterance grows so turns end crisply without 5s waits."""
        active_ms = len(self._active_frames) * FRAME_MS
        if active_ms >= 2800:
            return max(4, min(self.min_silence_frames, round(160 / FRAME_MS)))
        if active_ms >= 1700:
            return max(5, min(self.min_silence_frames, round(224 / FRAME_MS)))
        return self.min_silence_frames

    def _emit_if_valid(
        self,
        frames: list[np.ndarray],
        *,
        voiced_count: int,
        forced_split: bool,
        split_reason: str,
        speaker_id: str,
        speaker_changed: bool,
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
            speaker_id=speaker_id,
            speaker_changed=speaker_changed,
            split_reason=split_reason,
        )

    def _finalize_silence(self) -> SpeechSegment | None:
        # Keep up to 3 trailing silence frames (96 ms) as post-padding so word endings aren't clipped.
        keep_tail = 3
        trim = max(0, self._silence_frames - keep_tail)
        frames = self._active_frames[: len(self._active_frames) - trim] if trim else list(self._active_frames)
        speaker_id, speaker_changed = self._speaker.finalize_utterance()
        seg = self._emit_if_valid(
            frames,
            voiced_count=self._voiced_frames,
            forced_split=False,
            split_reason="silence",
            speaker_id=speaker_id,
            speaker_changed=speaker_changed,
        )
        self._active_frames.clear()
        self._active_voiced.clear()
        self._active_probs.clear()
        self._in_speech = False
        self._voiced_frames = 0
        self._silence_frames = 0
        self._last_peek_frames = 0
        self._speaker.reset_utterance()
        return seg

    def _split_at_speaker_change(self) -> SpeechSegment | None:
        """Emit previous speaker's turn cleanly right before the confirmed new speaker's frames."""
        tail_keep = min(len(self._active_frames) - 1, self._speaker.confirm_frames + 1)
        cut_idx = max(self.min_speech_frames, len(self._active_frames) - tail_keep)
        head = self._active_frames[:cut_idx]
        tail = self._active_frames[cut_idx:]
        tail_voiced = self._active_voiced[cut_idx:]
        tail_probs = self._active_probs[cut_idx:]

        speaker_id, speaker_changed = self._speaker.finalize_utterance()
        seg = self._emit_if_valid(
            head,
            voiced_count=max(sum(1 for v in self._active_voiced[:cut_idx] if v), self.min_speech_frames),
            forced_split=False,
            split_reason="speaker_change",
            speaker_id=speaker_id,
            speaker_changed=speaker_changed,
        )
        self._speaker.promote_candidate_as_new_utterance()

        if tail and any(tail_voiced):
            self._active_frames = tail
            self._active_voiced = tail_voiced
            self._active_probs = tail_probs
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
            self._active_probs.clear()
            self._in_speech = False
            self._voiced_frames = 0
            self._silence_frames = 0
        self._last_peek_frames = 0
        return seg

    def _split_at_low_energy(self) -> SpeechSegment | None:
        """Cut at the lowest combined energy + speech-probability valley in the last ~1s."""
        search_frames = min(len(self._active_frames) - 1, max(1, round(1000 / FRAME_MS)))
        start_idx = max(self.min_speech_frames, len(self._active_frames) - search_frames)
        min_idx = min(
            range(start_idx, len(self._active_frames)),
            key=lambda i: _rms(self._active_frames[i]) * (0.20 + self._active_probs[i]),
        )
        head = self._active_frames[: min_idx + 1]
        tail = self._active_frames[min_idx + 1 :]
        tail_voiced = self._active_voiced[min_idx + 1 :]
        tail_probs = self._active_probs[min_idx + 1 :]

        speaker_id, speaker_changed = self._speaker.finalize_utterance()
        seg = self._emit_if_valid(
            head,
            voiced_count=max(self._voiced_frames, self.min_speech_frames),
            forced_split=True,
            split_reason="max_duration",
            speaker_id=speaker_id,
            speaker_changed=speaker_changed,
        )
        if tail and any(tail_voiced):
            self._active_frames = tail
            self._active_voiced = tail_voiced
            self._active_probs = tail_probs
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
            self._active_probs.clear()
            self._in_speech = False
            self._voiced_frames = 0
            self._silence_frames = 0
            self._speaker.reset_utterance()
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
            frame_rms = _rms(frame)
            prob = 0.0 if frame_rms < self.min_rms * 0.5 else float(self._prob_fn(frame))

            if not self._in_speech:
                if prob >= self.threshold:
                    self._onset_streak += 1
                    self._pre_ring.append(frame)
                    # Require 2 consecutive voiced frames (64 ms) to filter clicks/pops while preserving pre-pad.
                    if self._onset_streak >= 2:
                        self._in_speech = True
                        pre = list(self._pre_ring)
                        self._active_frames = pre
                        self._active_voiced = [False] * max(0, len(pre) - 2) + [True] * min(2, len(pre))
                        self._active_probs = [0.0] * max(0, len(pre) - 2) + [prob] * min(2, len(pre))
                        self._pre_ring.clear()
                        self._voiced_frames = min(2, len(pre))
                        self._silence_frames = 0
                        self._onset_streak = 0
                        self._speaker.reset_utterance()
                        if self.enable_speaker_split:
                            self._speaker.observe_voiced_frame(self._sig_fn(frame), allow_split=False)
                else:
                    self._onset_streak = 0
                    self._pre_ring.append(frame)
                continue

            # Hysteresis: sustain speech down to end_threshold so soft syllables don't trigger premature silence.
            is_voiced = prob >= self.end_threshold
            self._active_frames.append(frame)
            self._active_voiced.append(is_voiced)
            self._active_probs.append(prob)

            if is_voiced:
                self._voiced_frames += 1
                self._silence_frames = 0
                if self.enable_speaker_split:
                    allow_split = (self._voiced_frames * FRAME_MS) >= 850.0
                    if self._speaker.observe_voiced_frame(self._sig_fn(frame), allow_split=allow_split):
                        seg = self._split_at_speaker_change()
                        if seg is not None:
                            emitted.append(seg)
                        continue
            else:
                self._silence_frames += 1
                if self._silence_frames >= self._effective_silence_frames():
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
            self._onset_streak = 0
            return []
        if self._remainder.size > 0:
            self._active_frames.append(self._remainder)
            self._active_voiced.append(False)
            self._active_probs.append(0.0)
            self._remainder = np.zeros(0, dtype=np.float32)
        speaker_id, speaker_changed = self._speaker.finalize_utterance()
        seg = self._emit_if_valid(
            list(self._active_frames),
            voiced_count=self._voiced_frames,
            forced_split=False,
            split_reason="flush",
            speaker_id=speaker_id,
            speaker_changed=speaker_changed,
        )
        self._active_frames.clear()
        self._active_voiced.clear()
        self._active_probs.clear()
        self._in_speech = False
        self._onset_streak = 0
        self._voiced_frames = 0
        self._silence_frames = 0
        self._last_peek_frames = 0
        self._pre_ring.clear()
        self._speaker.reset_utterance()
        return [seg] if seg is not None else []
