"""Audio extraction (ffmpeg) and Demucs vocal isolation (soundfile I/O, no torchaudio file I/O)."""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from Engine.config import FFMPEG, configure_env, register_cuda_dlls


def extract_audio(
    video_path: Path,
    out_wav: Path,
    *,
    start: str | None = None,
    duration: float | None = None,
    sample_rate: int = 44100,
    channels: int = 2,
    audio_filter: str | None = None,
) -> None:
    """Extract PCM16 WAV from video using local ffmpeg, supporting optional pilot -ss/-t and filters."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(FFMPEG), "-y"]
    if start:
        cmd.extend(["-ss", str(start)])
    cmd.extend(["-i", str(video_path)])
    if duration is not None and duration > 0:
        cmd.extend(["-t", str(duration)])
    cmd.append("-vn")
    if audio_filter:
        cmd.extend(["-af", audio_filter])
    cmd.extend(
        [
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            str(out_wav),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed (exit {proc.returncode}):\n{proc.stderr[-1500:]}")


def to_mono_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """Convert (samples, channels) or (samples,) float32 array to 16kHz mono float32."""
    mono = audio.mean(axis=1, dtype=np.float32) if audio.ndim == 2 else audio.astype(np.float32, copy=False)
    if orig_sr == 16000:
        return np.clip(mono, -1.0, 1.0)
    divisor = math.gcd(16000, int(orig_sr))
    up = 16000 // divisor
    down = int(orig_sr) // divisor
    resampled = resample_poly(mono, up, down).astype(np.float32, copy=False)
    return np.clip(resampled, -1.0, 1.0)


def separate_vocals(
    input_wav: Path,
    out_vocal_wav: Path,
    *,
    device: str = "cuda",
    chunk_sec: int = 600,
    pad_sec: int = 2,
) -> None:
    """Isolate the vocals stem via streaming chunked Demucs htdemucs (safe for 2h+ audio on 32GB RAM)."""
    configure_env()
    register_cuda_dlls()
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model("htdemucs")
    model.eval()
    target_sr = int(model.samplerate)
    vocals_idx = model.sources.index("vocals")
    use_device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    model.to(use_device)

    out_vocal_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_vocal_wav.with_suffix(".tmp.wav")
    tmp_out.unlink(missing_ok=True)

    try:
        with sf.SoundFile(str(input_wav), mode="r") as in_file:
            orig_sr = int(in_file.samplerate)
            total_frames = int(in_file.frames)
            chunk_frames = max(orig_sr, int(chunk_sec * orig_sr))
            pad_frames = max(0, int(pad_sec * orig_sr))
            total_chunks = max(1, math.ceil(total_frames / chunk_frames))

            with sf.SoundFile(str(tmp_out), mode="w", samplerate=16000, channels=1, subtype="PCM_16") as out_file:
                for idx in range(total_chunks):
                    core_start = idx * chunk_frames
                    core_end = min(total_frames, (idx + 1) * chunk_frames)
                    read_start = max(0, core_start - pad_frames)
                    read_end = min(total_frames, core_end + pad_frames)

                    in_file.seek(read_start)
                    wav_np = in_file.read(read_end - read_start, dtype="float32", always_2d=True)
                    if wav_np.shape[1] == 1:
                        wav_np = np.repeat(wav_np, 2, axis=1)
                    elif wav_np.shape[1] > 2:
                        wav_np = wav_np[:, :2]

                    if orig_sr != target_sr:
                        divisor = math.gcd(target_sr, orig_sr)
                        wav_np = resample_poly(
                            wav_np, target_sr // divisor, orig_sr // divisor, axis=0
                        ).astype(np.float32, copy=False)
                        trim_left = int(round((core_start - read_start) * target_sr / orig_sr))
                        core_len = int(round((core_end - core_start) * target_sr / orig_sr))
                    else:
                        trim_left = core_start - read_start
                        core_len = core_end - core_start
                    trim_right = min(len(wav_np), trim_left + core_len)

                    wav_tensor = torch.from_numpy(wav_np.T.copy())  # (2, samples)
                    ref = wav_tensor.mean(0)
                    ref_mean = ref.mean()
                    ref_std = ref.std()

                    if float(ref_std) < 1e-6:
                        vocals_np = np.zeros((max(0, trim_right - trim_left), 2), dtype=np.float32)
                    else:
                        norm_wav = (wav_tensor - ref_mean) / (ref_std + 1e-8)
                        with torch.no_grad():
                            sources = apply_model(
                                model,
                                norm_wav.unsqueeze(0),
                                device=use_device,
                                split=True,
                                overlap=0.25,
                                shifts=1,
                                progress=False,
                            )[0]
                        vocals_full = (sources[vocals_idx] * (ref_std + 1e-8) + ref_mean).cpu().numpy().T
                        vocals_np = vocals_full[trim_left:trim_right]
                        del sources, norm_wav, vocals_full

                    mono_16k = to_mono_16k(vocals_np, target_sr)
                    out_file.write(mono_16k)
                    print(
                        f"[demucs] chunk {idx + 1}/{total_chunks} ({core_end / orig_sr:.1f}s / {total_frames / orig_sr:.1f}s)",
                        flush=True,
                    )

                    del wav_np, wav_tensor, ref, vocals_np, mono_16k
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        tmp_out.replace(out_vocal_wav)
    finally:
        tmp_out.unlink(missing_ok=True)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"


def prepare_audio_stage(
    video_path: Path,
    raw_wav: Path,
    vocal_wav: Path,
    *,
    raw_16k_wav: Path | None = None,
    start: str | None = None,
    duration: float | None = None,
    use_demucs: bool = True,
    device: str = "cuda",
) -> dict[str, object]:
    """Extract loudnormed 16kHz raw WAV + Demucs vocal WAV (for dual-source VAD & clean ASR)."""
    if use_demucs:
        if raw_16k_wav is not None:
            extract_audio(
                video_path,
                raw_16k_wav,
                start=start,
                duration=duration,
                sample_rate=16000,
                channels=1,
                audio_filter=LOUDNORM_FILTER,
            )
        try:
            extract_audio(video_path, raw_wav, start=start, duration=duration, sample_rate=44100, channels=2)
            separate_vocals(raw_wav, vocal_wav, device=device)
        finally:
            raw_wav.unlink(missing_ok=True)
    else:
        if raw_16k_wav is not None:
            raw_16k_wav.unlink(missing_ok=True)
        raw_wav.unlink(missing_ok=True)
        extract_audio(
            video_path,
            vocal_wav,
            start=start,
            duration=duration,
            sample_rate=16000,
            channels=1,
            audio_filter=LOUDNORM_FILTER,
        )

    info = sf.info(str(vocal_wav))
    return {
        "video": str(video_path),
        "raw_wav": None,
        "raw_16k_wav": str(raw_16k_wav) if (use_demucs and raw_16k_wav is not None) else None,
        "vocal_wav": str(vocal_wav),
        "demucs": use_demucs,
        "loudnorm": True,
        "duration_sec": round(float(info.duration), 3),
        "sample_rate": int(info.samplerate),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1: Extract audio & isolate vocals.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--raw-wav", required=True, type=Path)
    parser.add_argument("--out-wav", required=True, type=Path)
    parser.add_argument("--raw-16k-out", type=Path, default=None)
    parser.add_argument("--meta-out", type=Path, default=None)
    parser.add_argument("--start", default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--no-demucs", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    meta = prepare_audio_stage(
        args.input,
        args.raw_wav,
        args.out_wav,
        raw_16k_wav=args.raw_16k_out,
        start=args.start,
        duration=args.duration,
        use_demucs=not args.no_demucs,
        device=args.device,
    )
    if args.meta_out:
        args.meta_out.parent.mkdir(parents=True, exist_ok=True)
        args.meta_out.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Audio ready: {meta['vocal_wav']} ({meta['duration_sec']}s, demucs={meta['demucs']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
