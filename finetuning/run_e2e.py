#!/usr/bin/env python3
"""
End-to-end pipeline: full_audio.wav -> fine-tuned MOSS-TTS-Nano (German)

Steps:
  1. Transcribe  full_audio.wav  ->  full_audio.srt              (faster-whisper)
  2. Segment     wav + srt       ->  segments/ + raw JSONL        (pydub)
  3. Prepare     raw JSONL       ->  prepared JSONL               (codec encoding)
  4. Train       prepared JSONL  ->  fine-tuned checkpoint        (accelerate + sft.py)
  5. Export      checkpoint      ->  ONNX model dir               (export_moss_tts_browser_onnx.py)
  6. Test        ONNX model      ->  generated_audio/e2e_test_*.wav  (infer_onnx.py, CPU)

Usage:
  # Run everything from scratch:
  python finetuning/run_e2e.py

  # Skip to export + test after training is done:
  python finetuning/run_e2e.py --skip-transcribe --skip-segment --skip-prepare --skip-train

  # Re-run only the test with different sentences:
  python finetuning/run_e2e.py --skip-transcribe --skip-segment --skip-prepare --skip-train --skip-export

  # Force re-run all steps even if outputs exist:
  python finetuning/run_e2e.py --force

  # Use a specific training config:
  python finetuning/run_e2e.py --config finetuning/configs/sft_de.yaml

  # Multi-GPU with your own accelerate config:
  python finetuning/run_e2e.py --accelerate-config path/to/accelerate.yaml
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# ── Defaults ────────────────────────────────────────────────────────────────

DEFAULT_AUDIO            = "data/german/raw/full_audio.wav"
DEFAULT_SRT              = "data/german/raw/full_audio.srt"
DEFAULT_SEGMENTS_DIR     = "data/german/segments"
DEFAULT_RAW_JSONL        = "data/german/german_train.jsonl"
DEFAULT_PREPARED_JSONL   = "data/german/german_train_prepared.jsonl"
DEFAULT_CONFIG           = "finetuning/configs/sft_de.yaml"
DEFAULT_WHISPER_MODEL    = "models/whisper/turbo"
DEFAULT_CODEC_PATH       = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"
DEFAULT_TRAIN_OUTPUT_DIR = "output/last"
DEFAULT_ONNX_OUTPUT_DIR  = "models/MOSS-TTS-Nano-Finetuned-ONNX"
DEFAULT_TEST_PROMPT      = "data/german/segments_interactive/seg_0.wav"
DEFAULT_TEST_TEXTS = [
    "Hey Audi, aktiviere die Sitzheizung vorne links auf Stufe drei.",
    "Hey Audi, starte die Navigation nach München Hauptbahnhof.",
    "Hey Audi, erhöhe die Lautstärke.",
    "Hey Audi, schalte das Radio ein.",
    "Hey Audi, stelle die Klimaanlage auf zweiundzwanzig Grad.",
]


# ── Helpers ──────────────────────────────────────────────────────────────────

def banner(step: int, title: str) -> None:
    line = "=" * 60
    print(f"\n{line}")
    print(f"  Step {step}: {title}")
    print(line)


def run(cmd: list[str]) -> None:
    print(f"\n> {' '.join(cmd)}\n")
    result = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if result.returncode != 0:
        print(f"\nERROR: command exited with code {result.returncode}", file=sys.stderr)
        sys.exit(result.returncode)


# ── Steps ────────────────────────────────────────────────────────────────────

def step_transcribe(args: argparse.Namespace) -> None:
    banner(1, "Transcribe audio -> SRT")
    run([
        sys.executable, "scripts/transcribe_whisper.py",
        "--audio-path",  args.audio,
        "--model-path",  args.whisper_model,
        "--output-srt",  args.srt,
    ])


def step_segment(args: argparse.Namespace) -> None:
    banner(2, "Segment SRT + WAV -> segments/ + raw JSONL")
    run([
        sys.executable, "scripts/segment_to_jsonl.py",
        "--input-audio",     args.audio,
        "--input-srt",       args.srt,
        "--output-dir",      args.segments_dir,
        "--output-jsonl",    args.raw_jsonl,
        "--min-duration-ms", str(args.min_duration_ms),
        "--max-duration-ms", str(args.max_duration_ms),
    ])


def step_prepare(args: argparse.Namespace) -> None:
    banner(3, "Encode audio codes -> prepared JSONL")

    accelerate_cmd = _accelerate_prefix(args)
    run(accelerate_cmd + [
        "finetuning/prepare_data.py",
        "--codec-path",    args.codec_path,
        "--device",        "auto",
        "--input-jsonl",   args.raw_jsonl,
        "--output-jsonl",  args.prepared_jsonl,
    ])


def step_train(args: argparse.Namespace) -> None:
    banner(4, "Fine-tune model")
    accelerate_cmd = _accelerate_prefix(args)
    train_cmd = accelerate_cmd + [
        "finetuning/sft.py",
        "--config", args.config,
        "--train-jsonl", args.prepared_jsonl,
        "--output-dir", args.train_output_dir,
        "--codec-path", args.codec_path,
    ]
    run(train_cmd)


def step_export(args: argparse.Namespace) -> None:
    banner(5, "Export fine-tuned checkpoint -> ONNX")
    checkpoint = str(Path(args.train_output_dir) / "checkpoint-last")
    run([
        sys.executable, "scripts/export_finetuned_checkpoint_to_onnx.py",
        "--checkpoint", checkpoint,
        "--output-dir", args.onnx_output_dir,
        "--codec-onnx-dir", args.codec_onnx_dir,
        "--base-manifest", args.base_manifest,
        "--report-path", str(Path(args.onnx_output_dir) / "export_report.json"),
        "--force-export",
        "--skip-test",
    ])


def step_test(args: argparse.Namespace) -> None:
    banner(6, "CPU inference test with German reference texts")
    texts = args.test_texts if args.test_texts else DEFAULT_TEST_TEXTS
    for index, text in enumerate(texts, start=1):
        output_path = f"generated_audio/e2e_test_{index}.wav"
        print(f"\n  [{index}/{len(texts)}] {text}")
        cmd = [
            sys.executable, "infer_onnx.py",
            "--model-dir",         args.onnx_output_dir,
            "--text",              text,
            "--output-audio-path", output_path,
            "--execution-provider", "cpu",
            "--sample-mode",       "fixed",
            "--disable-wetext-processing",
            "--disable-normalize-tts-text",
        ]
        if Path(REPO_ROOT / args.test_prompt).exists():
            cmd += ["--prompt-audio-path", args.test_prompt]
        run(cmd)
    print(f"\n  Test audio saved to generated_audio/e2e_test_*.wav")


def _accelerate_prefix(args: argparse.Namespace) -> list[str]:
    # Use sys.executable so we find accelerate in the same venv running this script.
    cmd = [sys.executable, "-m", "accelerate.commands.launch"]
    if args.accelerate_config:
        cmd += ["--config_file", args.accelerate_config]
    return cmd


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="End-to-end pipeline: full_audio.wav -> fine-tuned MOSS-TTS-Nano",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g = p.add_argument_group("paths")
    g.add_argument("--audio",             default=DEFAULT_AUDIO,            help="Source WAV file")
    g.add_argument("--srt",               default=DEFAULT_SRT,              help="Whisper SRT output")
    g.add_argument("--segments-dir",      default=DEFAULT_SEGMENTS_DIR,     help="Directory for audio segments")
    g.add_argument("--raw-jsonl",         default=DEFAULT_RAW_JSONL,        help="Raw training JSONL")
    g.add_argument("--prepared-jsonl",    default=DEFAULT_PREPARED_JSONL,   help="Prepared JSONL with audio_codes")
    g.add_argument("--config",            default=DEFAULT_CONFIG,           help="Training YAML config")
    g.add_argument("--whisper-model",     default=DEFAULT_WHISPER_MODEL,    help="faster-whisper model directory")
    g.add_argument("--codec-path",        default=DEFAULT_CODEC_PATH,       help="MOSS-Audio-Tokenizer-Nano path or HF id")
    g.add_argument("--accelerate-config", default="",                       help="accelerate config file (multi-GPU)")
    g.add_argument("--train-output-dir",  default=DEFAULT_TRAIN_OUTPUT_DIR, help="Training output dir (overrides output_dir in config)")
    g.add_argument("--onnx-output-dir",   default=DEFAULT_ONNX_OUTPUT_DIR,  help="Where to write exported ONNX model")
    g.add_argument("--codec-onnx-dir", default="models/MOSS-Audio-Tokenizer-Nano-ONNX")
    g.add_argument("--base-manifest", default="models/MOSS-TTS-Nano-100M-ONNX/browser_poc_manifest.json")
    g.add_argument("--test-prompt",       default=DEFAULT_TEST_PROMPT,      help="Reference WAV for voice cloning during CPU test")
    g.add_argument("--test-texts",        nargs="+", default=None,          help="Sentences to synthesize in step 6 (defaults to built-in German commands)")

    g = p.add_argument_group("segmentation")
    g.add_argument("--min-duration-ms", type=int, default=1000,  help="Skip segments shorter than N ms")
    g.add_argument("--max-duration-ms", type=int, default=15000, help="Skip segments longer than N ms")

    g = p.add_argument_group("control")
    g.add_argument("--skip-transcribe", action="store_true", help="Skip step 1 (transcription)")
    g.add_argument("--skip-segment",    action="store_true", help="Skip step 2 (segmentation)")
    g.add_argument("--skip-prepare",    action="store_true", help="Skip step 3 (codec prepare)")
    g.add_argument("--skip-train",      action="store_true", help="Skip step 4 (training)")
    g.add_argument("--skip-export",     action="store_true", help="Skip step 5 (ONNX export)")
    g.add_argument("--skip-test",       action="store_true", help="Skip step 6 (CPU inference test)")
    g.add_argument("--force",           action="store_true", help="Deprecated: stages now run unless explicitly skipped")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.min_duration_ms <= 0 or args.max_duration_ms < args.min_duration_ms:
        raise SystemExit("Invalid segmentation duration bounds")
    if not args.skip_train and args.skip_export and not args.skip_test:
        raise SystemExit("Cannot test an existing ONNX model after training without exporting. Use --skip-test or enable export.")

    print("\nMOSS-TTS-Nano | German Fine-tuning Pipeline")
    print(f"  audio          : {args.audio}")
    print(f"  prepared jsonl : {args.prepared_jsonl}")
    print(f"  training config: {args.config}")
    print(f"  train output   : {args.train_output_dir}")
    print(f"  onnx output    : {args.onnx_output_dir}")
    print(f"  test prompt    : {args.test_prompt}")

    if not args.skip_transcribe:
        step_transcribe(args)
    else:
        print("\nStep 1: Transcribe - skipped via --skip-transcribe")

    if not args.skip_segment:
        step_segment(args)
    else:
        print("\nStep 2: Segment - skipped via --skip-segment")

    if not args.skip_prepare:
        step_prepare(args)
    else:
        print("\nStep 3: Prepare - skipped via --skip-prepare")

    if not args.skip_train:
        step_train(args)
    else:
        print("\nStep 4: Train - skipped via --skip-train")

    if not args.skip_export:
        step_export(args)
    else:
        print("\nStep 5: Export - skipped via --skip-export")

    if not args.skip_test:
        step_test(args)
    else:
        print("\nStep 6: Test - skipped via --skip-test")

    print("\n" + "=" * 60)
    print("  Pipeline complete.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
