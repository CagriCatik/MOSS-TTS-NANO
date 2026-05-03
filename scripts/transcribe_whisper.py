"""Transcribe an audio file with a local faster-whisper model and write an SRT file.

Usage (from repo root):
    python scripts/transcribe_whisper.py \\
        --audio-path  data/german/raw/full_audio.wav \\
        --output-srt  data/german/raw/full_audio.srt
"""

from __future__ import annotations

import argparse
from pathlib import Path

from faster_whisper import WhisperModel

REPO_ROOT     = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO = str(REPO_ROOT / "data" / "german" / "raw" / "full_audio.wav")
DEFAULT_MODEL = str(REPO_ROOT / "models" / "whisper" / "turbo")
DEFAULT_SRT   = str(REPO_ROOT / "data" / "german" / "raw" / "full_audio.srt")


def format_timestamp(seconds: float) -> str:
    h  = int(seconds // 3600)
    m  = int((seconds % 3600) // 60)
    s  = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def transcribe(audio_path: str, model_path: str, output_srt: str) -> None:
    print(f"Loading Whisper model from: {model_path}")
    model = WhisperModel(model_path, device="cpu", compute_type="float32")

    print(f"Transcribing: {audio_path}")
    segments, info = model.transcribe(audio_path, beam_size=5, language="de")
    print(f"Detected language: {info.language} (p={info.language_probability:.2f})")

    Path(output_srt).parent.mkdir(parents=True, exist_ok=True)
    with open(output_srt, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            f.write(f"{i}\n")
            f.write(f"{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}\n")
            f.write(f"{seg.text.strip()}\n\n")
            print(f"  [{format_timestamp(seg.start)}] {seg.text.strip()}")

    print(f"\nSRT saved to: {output_srt}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Transcribe audio with faster-whisper and write SRT.")
    p.add_argument("--audio-path",  default=DEFAULT_AUDIO)
    p.add_argument("--model-path",  default=DEFAULT_MODEL,
                   help="Path to local faster-whisper model directory.")
    p.add_argument("--output-srt",  default=DEFAULT_SRT)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not Path(args.audio_path).exists():
        raise FileNotFoundError(f"Audio file not found: {args.audio_path}")
    transcribe(args.audio_path, args.model_path, args.output_srt)
