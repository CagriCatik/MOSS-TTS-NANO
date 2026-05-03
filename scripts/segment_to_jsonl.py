"""Convert a Whisper SRT file + audio into per-segment WAV files and a MOSS JSONL manifest.

Usage (from repo root):
    python scripts/segment_to_jsonl.py \\
        --input-audio  data/german/raw/full_audio.wav \\
        --input-srt    data/german/raw/full_audio.srt \\
        --output-dir   data/german/segments \\
        --output-jsonl data/german/german_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pydub import AudioSegment

MIN_DURATION_MS  = 1_000   # skip segments shorter than 1 s (Whisper noise / single words)
MAX_DURATION_MS  = 15_000  # skip segments longer than 15 s (risk of exceeding max_length)
LANGUAGE = "de"

REPO_ROOT        = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_AUDIO  = str(REPO_ROOT / "data" / "german" / "raw" / "full_audio.wav")
DEFAULT_INPUT_SRT    = str(REPO_ROOT / "data" / "german" / "raw" / "full_audio.srt")
DEFAULT_OUTPUT_DIR   = str(REPO_ROOT / "data" / "german" / "segments")
DEFAULT_OUTPUT_JSONL = str(REPO_ROOT / "data" / "german" / "german_train.jsonl")


def clean_text(text: str) -> str:
    text = text.replace("\n", " ").strip()
    text = re.sub(r"\[.*?\]|\(.*?\)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_time(time_str: str) -> int:
    time_str = time_str.strip().replace(",", ".")
    h, m, s = time_str.split(":")
    return int((int(h) * 3600 + int(m) * 60 + float(s)) * 1000)


def process(
    input_audio: str,
    input_srt: str,
    output_dir: str,
    output_jsonl: str,
    min_duration_ms: int,
    max_duration_ms: int,
) -> None:
    out_dir   = Path(output_dir)
    out_jsonl = Path(output_jsonl)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading audio: {input_audio}")
    audio = AudioSegment.from_file(input_audio)

    print(f"Reading SRT: {input_srt}")
    content = Path(input_srt).read_text(encoding="utf-8").strip()
    blocks  = re.split(r"\r?\n\s*\r?\n", content)

    records = []
    skipped_short = skipped_long = skipped_empty = 0

    for block in blocks:
        lines = block.strip().splitlines()
        if len(lines) < 3:
            continue

        time_parts = lines[1].split(" --> ")
        if len(time_parts) != 2:
            continue
        start_ms = parse_time(time_parts[0])
        end_ms   = parse_time(time_parts[1])
        duration = end_ms - start_ms

        if duration < min_duration_ms:
            skipped_short += 1
            continue
        if duration > max_duration_ms:
            skipped_long += 1
            continue

        raw_text = " ".join(lines[2:])
        cleaned  = clean_text(raw_text)
        if not cleaned:
            skipped_empty += 1
            continue

        segment_name = f"seg_{start_ms}.wav"
        segment_path = out_dir / segment_name
        audio[start_ms:end_ms].export(str(segment_path), format="wav")

        # Relative to the JSONL file so resolve_record_audio_paths works correctly.
        rel_path = segment_path.relative_to(out_jsonl.parent).as_posix()
        records.append({"audio": rel_path, "text": cleaned, "language": LANGUAGE})
        print(f"  {segment_name} ({duration / 1000:.1f}s) -> {cleaned[:60]}")

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"\nDone: {len(records)} segments written to {out_jsonl}\n"
        f"  Skipped: {skipped_short} too short (<{min_duration_ms/1000}s), "
        f"{skipped_long} too long (>{max_duration_ms/1000}s), "
        f"{skipped_empty} empty text"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert Whisper SRT + audio into MOSS training JSONL.")
    p.add_argument("--input-audio",     default=DEFAULT_INPUT_AUDIO)
    p.add_argument("--input-srt",       default=DEFAULT_INPUT_SRT)
    p.add_argument("--output-dir",      default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--output-jsonl",    default=DEFAULT_OUTPUT_JSONL)
    p.add_argument("--min-duration-ms", type=int, default=MIN_DURATION_MS)
    p.add_argument("--max-duration-ms", type=int, default=MAX_DURATION_MS)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process(
        args.input_audio, args.input_srt,
        args.output_dir,  args.output_jsonl,
        args.min_duration_ms, args.max_duration_ms,
    )
