from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DEFAULT_CHECKPOINT_ROOT = REPO_ROOT / "output" / "last"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "models" / "MOSS-TTS-Nano-Finetuned-ONNX"
DEFAULT_CODEC_ONNX_DIR = REPO_ROOT / "models" / "MOSS-Audio-Tokenizer-Nano-ONNX"
DEFAULT_BASE_MANIFEST = REPO_ROOT / "models" / "MOSS-TTS-Nano-100M-ONNX" / "browser_poc_manifest.json"
DEFAULT_TEST_AUDIO = REPO_ROOT / "output" / "onnx_cpu_smoke.wav"
DEFAULT_REPORT_PATH = DEFAULT_OUTPUT_DIR / "cpu_smoke_test_report.json"

TTS_REQUIRED_FILES = (
    "tts_browser_onnx_meta.json",
    "tokenizer.model",
    "moss_tts_prefill.onnx",
    "moss_tts_decode_step.onnx",
    "moss_tts_local_decoder.onnx",
    "moss_tts_local_cached_step.onnx",
    "moss_tts_local_fixed_sampled_frame.onnx",
    "moss_tts_global_shared.data",
    "moss_tts_local_shared.data",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export a fine-tuned MOSS-TTS-Nano checkpoint to browser-style ONNX assets "
            "and run a CPU-only smoke test with CPU/RAM monitoring."
        )
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT_ROOT),
        help="Checkpoint dir or output root. If an output root is given, checkpoint-last or the latest checkpoint-epoch-N is used.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for exported ONNX assets.")
    parser.add_argument(
        "--codec-onnx-dir",
        default=str(DEFAULT_CODEC_ONNX_DIR),
        help="Existing MOSS-Audio-Tokenizer-Nano ONNX directory.",
    )
    parser.add_argument(
        "--base-manifest",
        default=str(DEFAULT_BASE_MANIFEST),
        help="Existing browser_poc_manifest.json used for voices/text samples and prompt template metadata.",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--sample-seq-len", type=int, default=24)
    parser.add_argument("--sample-past-len", type=int, default=24)
    parser.add_argument("--disable-eager-attn", action="store_true")
    parser.add_argument("--force-export", action="store_true", help="Re-export even if ONNX files already exist.")
    parser.add_argument(
        "--no-copy-codec",
        action="store_true",
        help="Do not copy codec ONNX assets into output-dir; reference --codec-onnx-dir from the manifest instead.",
    )
    parser.add_argument("--skip-export", action="store_true", help="Only assemble/test an existing ONNX export.")
    parser.add_argument("--skip-test", action="store_true", help="Export/assemble only; do not run CPU smoke test.")
    parser.add_argument("--threads", type=int, default=4, help="ONNX Runtime CPU intra-op threads for the smoke test.")
    parser.add_argument("--max-new-frames", type=int, default=24, help="Short smoke-test generation budget.")
    parser.add_argument("--text", default="Hey, dies ist ein kurzer CPU Test.", help="Text for CPU smoke test.")
    parser.add_argument("--voice", default="Adam", help="Built-in voice used when no prompt audio is selected.")
    parser.add_argument(
        "--prompt-audio",
        default="auto",
        help="Reference audio path, 'auto' for first data/german/segments/*.wav, or 'none' for built-in voice.",
    )
    parser.add_argument("--sample-mode", choices=("fixed", "full", "greedy"), default="fixed")
    parser.add_argument("--do-sample", type=int, choices=(0, 1), default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-output-audio", default=str(DEFAULT_TEST_AUDIO))
    parser.add_argument("--report-path", default=str(DEFAULT_REPORT_PATH))
    parser.add_argument("--monitor-interval", type=float, default=0.5)
    return parser.parse_args()


def format_bytes(value: int | float) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(size) < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def checkpoint_epoch_number(path: Path) -> int:
    prefix = "checkpoint-epoch-"
    if not path.name.startswith(prefix):
        return -1
    try:
        return int(path.name[len(prefix) :])
    except ValueError:
        return -1


def is_loadable_checkpoint(path: Path) -> bool:
    return (path / "config.json").is_file() and (path / "pytorch_model.bin").is_file()


def resolve_checkpoint_path(raw_value: str | Path) -> Path:
    path = Path(raw_value).expanduser()
    if path.exists() and is_loadable_checkpoint(path):
        return path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"checkpoint path does not exist: {path}")

    checkpoint_last = path / "checkpoint-last"
    if is_loadable_checkpoint(checkpoint_last):
        return checkpoint_last.resolve()

    candidates = [
        child
        for child in path.iterdir()
        if child.is_dir() and checkpoint_epoch_number(child) >= 0 and is_loadable_checkpoint(child)
    ]
    if candidates:
        return max(candidates, key=checkpoint_epoch_number).resolve()

    raise FileNotFoundError(
        f"no loadable checkpoint found in {path}; expected checkpoint-last or checkpoint-epoch-N "
        "with config.json and pytorch_model.bin"
    )


class ResourceMonitor:
    def __init__(self, root_pid: int, *, interval: float) -> None:
        self.root_pid = int(root_pid)
        self.interval = max(0.1, float(interval))
        self.samples: list[dict[str, float | int]] = []
        self._last_wall_time: float | None = None
        self._last_cpu_time: float | None = None
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> "ResourceMonitor":
        self._prime_cpu_counters()
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=max(2.0, self.interval * 4))

    def summary(self) -> dict[str, float | int]:
        if not self.samples:
            return {
                "samples": 0,
                "max_cpu_percent": 0.0,
                "avg_cpu_percent": 0.0,
                "max_rss_bytes": 0,
                "max_process_count": 0,
            }
        cpu_values = [float(sample["cpu_percent"]) for sample in self.samples]
        rss_values = [int(sample["rss_bytes"]) for sample in self.samples]
        process_counts = [int(sample["process_count"]) for sample in self.samples]
        return {
            "samples": len(self.samples),
            "max_cpu_percent": max(cpu_values),
            "avg_cpu_percent": sum(cpu_values) / len(cpu_values),
            "max_rss_bytes": max(rss_values),
            "max_process_count": max(process_counts),
        }

    def _prime_cpu_counters(self) -> None:
        self._last_wall_time = time.perf_counter()
        self._last_cpu_time = self._total_cpu_time()

    def _process_tree(self) -> list[psutil.Process]:
        try:
            root = psutil.Process(self.root_pid)
        except psutil.Error:
            return []
        processes = [root]
        try:
            processes.extend(root.children(recursive=True))
        except psutil.Error:
            pass
        return processes

    def _sample(self) -> None:
        now = time.perf_counter()
        total_cpu_time = self._total_cpu_time()
        if self._last_wall_time is None or self._last_cpu_time is None:
            cpu_percent = 0.0
        else:
            wall_delta = max(now - self._last_wall_time, 1e-9)
            cpu_delta = max(total_cpu_time - self._last_cpu_time, 0.0)
            cpu_percent = (cpu_delta / wall_delta) * 100.0
        self._last_wall_time = now
        self._last_cpu_time = total_cpu_time

        rss_bytes = 0
        process_count = 0
        for proc in self._process_tree():
            try:
                with proc.oneshot():
                    rss_bytes += int(proc.memory_info().rss)
                    process_count += 1
            except (psutil.Error, OSError):
                continue
        self.samples.append(
            {
                "timestamp": time.time(),
                "cpu_percent": cpu_percent,
                "rss_bytes": rss_bytes,
                "process_count": process_count,
            }
        )

    def _run(self) -> None:
        while not self._stop_event.wait(self.interval):
            self._sample()

    def _total_cpu_time(self) -> float:
        total = 0.0
        for proc in self._process_tree():
            try:
                times = proc.cpu_times()
                total += float(times.user) + float(times.system)
            except (psutil.Error, OSError):
                continue
        return total


def run_command_with_monitor(command: list[str], *, label: str, cwd: Path, interval: float) -> dict[str, float | int]:
    print(f"\n[{label}] {' '.join(command)}")
    process = subprocess.Popen(command, cwd=str(cwd))
    with ResourceMonitor(process.pid, interval=interval) as monitor:
        return_code = process.wait()
    summary = monitor.summary()
    print(
        f"[{label}] return_code={return_code} "
        f"max_cpu={summary['max_cpu_percent']:.1f}% "
        f"avg_cpu={summary['avg_cpu_percent']:.1f}% "
        f"max_rss={format_bytes(int(summary['max_rss_bytes']))}"
    )
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)
    return summary


def tts_export_is_complete(output_dir: Path) -> bool:
    return all((output_dir / name).exists() for name in TTS_REQUIRED_FILES)


def read_exported_checkpoint(output_dir: Path) -> str | None:
    tts_meta_path = output_dir / "tts_browser_onnx_meta.json"
    if not tts_meta_path.is_file():
        return None
    try:
        payload = json.loads(tts_meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    value = payload.get("checkpoint_path")
    return str(value) if value else None


def export_tts_onnx(args: argparse.Namespace, checkpoint_path: Path, output_dir: Path) -> dict[str, float | int] | None:
    if args.skip_export:
        exported_checkpoint = read_exported_checkpoint(output_dir)
        if exported_checkpoint and Path(exported_checkpoint).name != checkpoint_path.name:
            print(
                "[export] warning: --skip-export is using existing ONNX files from "
                f"{exported_checkpoint}, while resolved checkpoint is {checkpoint_path.name}"
            )
        print("[export] skipped by --skip-export")
        return None
    if tts_export_is_complete(output_dir) and not args.force_export:
        exported_checkpoint = read_exported_checkpoint(output_dir)
        if exported_checkpoint and Path(exported_checkpoint).name != checkpoint_path.name:
            print(
                "[export] existing ONNX files were exported from "
                f"{exported_checkpoint}, but resolved checkpoint is {checkpoint_path.name}; re-exporting."
            )
        else:
            print(f"[export] existing ONNX files found, skipping export: {output_dir}")
            return None

    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(REPO_ROOT / "onnx" / "export_hf_to_tts_onnx.py"),
        "--checkpoint-path",
        str(checkpoint_path),
        "--output-dir",
        str(output_dir),
        "--opset",
        str(args.opset),
        "--sample-seq-len",
        str(args.sample_seq_len),
        "--sample-past-len",
        str(args.sample_past_len),
    ]
    if args.disable_eager_attn:
        command.append("--disable-eager-attn")
    return run_command_with_monitor(command, label="export", cwd=REPO_ROOT, interval=args.monitor_interval)


def copy_codec_assets(codec_dir: Path, output_dir: Path, *, copy_codec: bool) -> Path:
    codec_meta_path = codec_dir / "codec_browser_onnx_meta.json"
    if not codec_meta_path.is_file():
        raise FileNotFoundError(f"codec ONNX metadata not found: {codec_meta_path}")
    if not copy_codec:
        return codec_meta_path.resolve()

    destination = output_dir / codec_dir.name
    destination.mkdir(parents=True, exist_ok=True)
    for child in codec_dir.iterdir():
        target = destination / child.name
        if child.is_dir():
            shutil.copytree(child, target, dirs_exist_ok=True)
        else:
            shutil.copy2(child, target)
    return (destination / "codec_browser_onnx_meta.json").resolve()


def relative_manifest_path(base_dir: Path, target: Path) -> str:
    return Path(os.path.relpath(target.resolve(), start=base_dir.resolve())).as_posix()


def assemble_browser_manifest(
    *,
    output_dir: Path,
    base_manifest_path: Path,
    codec_meta_path: Path,
) -> Path:
    if not base_manifest_path.is_file():
        raise FileNotFoundError(f"base browser manifest not found: {base_manifest_path}")
    tts_meta_path = output_dir / "tts_browser_onnx_meta.json"
    if not tts_meta_path.is_file():
        raise FileNotFoundError(f"TTS ONNX metadata not found: {tts_meta_path}")

    manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    tts_meta = json.loads(tts_meta_path.read_text(encoding="utf-8"))
    tts_config = tts_meta["model_config"]
    manifest = copy.deepcopy(manifest)
    manifest["model_files"] = {
        "tts_meta": "tts_browser_onnx_meta.json",
        "codec_meta": relative_manifest_path(output_dir, codec_meta_path),
        "tokenizer_model": "tokenizer.model",
    }
    manifest["tts_config"] = {
        "n_vq": int(tts_config["n_vq"]),
        "audio_pad_token_id": int(tts_config["audio_pad_token_id"]),
        "pad_token_id": int(tts_config["pad_token_id"]),
        "im_start_token_id": int(tts_config["im_start_token_id"]),
        "im_end_token_id": int(tts_config["im_end_token_id"]),
        "audio_start_token_id": int(tts_config["audio_start_token_id"]),
        "audio_end_token_id": int(tts_config["audio_end_token_id"]),
        "audio_user_slot_token_id": int(tts_config["audio_user_slot_token_id"]),
        "audio_assistant_slot_token_id": int(tts_config["audio_assistant_slot_token_id"]),
        "audio_codebook_sizes": [int(item) for item in tts_config["audio_codebook_sizes"]],
        "vocab_size": int(tts_config["vocab_size"]),
    }

    manifest_path = output_dir / "browser_poc_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def resolve_prompt_audio(raw_value: str) -> Path | None:
    normalized = str(raw_value or "").strip()
    if not normalized or normalized.lower() == "none":
        return None
    if normalized.lower() != "auto":
        return Path(normalized).expanduser().resolve()
    segments_dir = REPO_ROOT / "data" / "german" / "segments"
    candidates = sorted(segments_dir.glob("*.wav"))
    return candidates[0].resolve() if candidates else None


def verify_cpu_providers(runtime: Any) -> dict[str, list[str]]:
    providers = {name: list(session.get_providers()) for name, session in runtime.sessions.items()}
    bad = {
        name: session_providers
        for name, session_providers in providers.items()
        if "CPUExecutionProvider" not in session_providers or "CUDAExecutionProvider" in session_providers
    }
    if bad:
        raise RuntimeError(f"ONNX Runtime sessions are not CPU-only: {bad}")
    return providers


def run_cpu_smoke_test(args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    from moss_tts_nano.onnx_tts_runtime import OnnxTtsRuntime

    prompt_audio_path = resolve_prompt_audio(args.prompt_audio)
    output_audio_path = Path(args.test_output_audio).expanduser().resolve()
    print(f"[cpu-test] model_dir={output_dir}")
    print(f"[cpu-test] prompt_audio={prompt_audio_path or 'built-in voice: ' + args.voice}")
    print(f"[cpu-test] output_audio={output_audio_path}")

    started_at = time.perf_counter()
    with ResourceMonitor(os.getpid(), interval=args.monitor_interval) as monitor:
        runtime = OnnxTtsRuntime(
            model_dir=output_dir,
            thread_count=args.threads,
            max_new_frames=args.max_new_frames,
            do_sample=bool(args.do_sample),
            sample_mode=args.sample_mode,
            execution_provider="cpu",
        )
        providers = verify_cpu_providers(runtime)
        runtime.warmup()
        result = runtime.synthesize(
            text=args.text,
            voice=args.voice,
            prompt_audio_path=prompt_audio_path,
            output_audio_path=output_audio_path,
            sample_mode=args.sample_mode,
            do_sample=bool(args.do_sample),
            max_new_frames=args.max_new_frames,
            enable_wetext=False,
            enable_normalize_tts_text=True,
            seed=args.seed,
        )
    elapsed = time.perf_counter() - started_at
    summary = monitor.summary()
    audio_path = Path(str(result["audio_path"]))
    if not audio_path.is_file() or audio_path.stat().st_size <= 44:
        raise RuntimeError(f"CPU smoke test did not produce a valid WAV file: {audio_path}")

    report = {
        "model_dir": str(output_dir.resolve()),
        "execution_provider_requested": "cpu",
        "session_providers": providers,
        "elapsed_seconds": elapsed,
        "monitor": summary,
        "monitor_human": {
            "max_cpu_percent": f"{summary['max_cpu_percent']:.1f}%",
            "avg_cpu_percent": f"{summary['avg_cpu_percent']:.1f}%",
            "max_rss": format_bytes(int(summary["max_rss_bytes"])),
        },
        "text": args.text,
        "prompt_audio": str(prompt_audio_path) if prompt_audio_path else None,
        "output_audio": str(audio_path.resolve()),
        "output_audio_bytes": audio_path.stat().st_size,
        "sample_rate": int(result["sample_rate"]),
        "generated_frames": int(result["audio_token_ids"].shape[0]),
        "sample_mode": str(result["sample_mode"]),
        "do_sample": bool(result["do_sample"]),
    }
    print(
        "[cpu-test] ok "
        f"elapsed={elapsed:.2f}s "
        f"frames={report['generated_frames']} "
        f"max_cpu={summary['max_cpu_percent']:.1f}% "
        f"avg_cpu={summary['avg_cpu_percent']:.1f}% "
        f"max_rss={format_bytes(int(summary['max_rss_bytes']))}"
    )
    return report


def main() -> None:
    args = parse_args()
    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    output_dir = Path(args.output_dir).expanduser().resolve()
    codec_dir = Path(args.codec_onnx_dir).expanduser().resolve()
    base_manifest_path = Path(args.base_manifest).expanduser().resolve()
    report_path = Path(args.report_path).expanduser().resolve()

    print(f"checkpoint: {checkpoint_path}")
    print(f"onnx output: {output_dir}")
    export_summary = export_tts_onnx(args, checkpoint_path, output_dir)
    codec_meta_path = copy_codec_assets(codec_dir, output_dir, copy_codec=not args.no_copy_codec)
    manifest_path = assemble_browser_manifest(
        output_dir=output_dir,
        base_manifest_path=base_manifest_path,
        codec_meta_path=codec_meta_path,
    )
    print(f"manifest: {manifest_path}")

    report: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "exported_checkpoint": read_exported_checkpoint(output_dir),
        "output_dir": str(output_dir),
        "manifest": str(manifest_path),
        "codec_meta": str(codec_meta_path),
        "export_monitor": export_summary,
    }
    if not args.skip_test:
        report["cpu_smoke_test"] = run_cpu_smoke_test(args, output_dir)
    else:
        print("[cpu-test] skipped by --skip-test")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
