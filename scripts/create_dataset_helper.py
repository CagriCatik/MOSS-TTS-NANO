"""Create a JSONL manifest by scanning a folder of WAV + matching TXT files.

Each .wav file needs a sibling .txt file with its transcript. This is an
alternative to the Whisper-based pipeline when you already have transcripts.

Usage (from repo root):
    python scripts/create_dataset_helper.py \\
        --audio-dir    data/german/segments \\
        --output-jsonl data/german/german_train.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT    = Path(__file__).resolve().parents[1]
DEFAULT_DIR  = str(REPO_ROOT / "data" / "german" / "segments")
DEFAULT_OUT  = str(REPO_ROOT / "data" / "german" / "german_train.jsonl")


def create_jsonl(audio_dir: str, output_jsonl: str, language: str = "de") -> None:
    audio_path = Path(audio_dir)
    out_path   = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    for wav_file in sorted(audio_path.glob("*.wav")):
        txt_file = wav_file.with_suffix(".txt")
        if not txt_file.exists():
            print(f"  Skipping {wav_file.name}: no matching .txt file")
            continue
        text = txt_file.read_text(encoding="utf-8").strip()
        if not text:
            continue
        # Path relative to JSONL file so resolve_record_audio_paths resolves correctly.
        rel = wav_file.relative_to(out_path.parent).as_posix()
        records.append({"audio": rel, "text": text, "language": language})

    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Written {len(records)} records to {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build MOSS JSONL from a folder of WAV+TXT pairs.")
    p.add_argument("--audio-dir",    default=DEFAULT_DIR)
    p.add_argument("--output-jsonl", default=DEFAULT_OUT)
    p.add_argument("--language",     default="de")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    create_jsonl(args.audio_dir, args.output_jsonl, args.language)
