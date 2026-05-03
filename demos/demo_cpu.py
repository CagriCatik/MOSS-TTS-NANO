from __future__ import annotations

import argparse
import logging
import threading
import time
import timeit
import wave
import numpy as np
from pathlib import Path

import psutil
import torch
import torchaudio.functional as F
import yaml
from rich.columns import Columns
from rich.console import Console
from rich.live import Live
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table

from moss_tts_nano.onnx_tts_runtime import OnnxTtsRuntime

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "demo_cpu.yaml"

# ── Hardcoded fallbacks (overridden by YAML) ──────────────────────────────────
DEFAULT_MODEL_DIR          = "models/MOSS-TTS-Nano-Finetuned-ONNX"
DEFAULT_THREADS            = 4
DEFAULT_EXECUTION_PROVIDER = "cpu"
DEFAULT_DO_SAMPLE          = True
DEFAULT_AUDIO_TEMP         = 0.8
DEFAULT_AUDIO_TOP_P        = 0.95
DEFAULT_AUDIO_TOP_K        = 25
DEFAULT_TEXT_TEMP          = 1.0
DEFAULT_TEXT_TOP_P         = 1.0
DEFAULT_TEXT_TOP_K         = 50
DEFAULT_REPETITION_PENALTY = 2.0
DEFAULT_MAX_NEW_FRAMES     = 200
DEFAULT_FRAME_MULTIPLIER   = 12
DEFAULT_SPEED              = 1.0
DEFAULT_OUTPUT_PATH_BASE   = "generated_audio/cpu_interactive"
DEFAULT_LANGUAGE           = "de"

console = Console()
logging.basicConfig(
    level="INFO",
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, console=console, show_path=False)],
)
logger = logging.getLogger("moss-cpu-demo")


def _load_config(path: str | Path | None) -> dict:
    if path is None:
        return {}
    p = Path(path).expanduser()
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_hw_stats() -> dict:
    cpu_percent = psutil.cpu_percent(interval=None)
    ram = psutil.virtual_memory()
    return {
        "cpu": f"[bold magenta]{cpu_percent}%[/bold magenta]",
        "ram": f"[bold green]{ram.percent}%[/bold green] ({ram.used // (1024 ** 2)}MB)",
    }


def create_dashboard(stats: dict, config: dict, status_text: str = "Idle") -> Panel:
    hw_table = Table(show_header=True, header_style="bold cyan", expand=True, title="Hardware")
    hw_table.add_column("Resource", style="dim")
    hw_table.add_column("Usage", justify="right")
    hw_table.add_row("CPU", stats["cpu"])
    hw_table.add_row("RAM", stats["ram"])
    hw_table.add_row("Threads", str(config["threads"]))
    hw_table.add_row("Provider", f"[bold white]{config['execution_provider']}[/bold white]")

    cfg_table = Table(show_header=True, header_style="bold yellow", expand=True, title="Generation Config")
    cfg_table.add_column("Setting", style="dim")
    cfg_table.add_column("Value", justify="right")
    cfg_table.add_row("Sample", "[bold green]on[/bold green]" if config["do_sample"] else "off")
    cfg_table.add_row("Speed", f"{config['speed']}x")
    cfg_table.add_row("Audio Temp", str(config["audio_temperature"]))
    cfg_table.add_row("Top P", str(config["audio_top_p"]))
    cfg_table.add_row("Rep Penalty", str(config["audio_repetition_penalty"]))
    cfg_table.add_row("Max Frames", str(config["max_new_frames"]))

    columns = Columns([
        Panel(hw_table, border_style="bright_blue"),
        Panel(cfg_table, border_style="bright_yellow"),
    ])
    return Panel(
        columns,
        title="[bold cyan]MOSS-TTS-Nano CPU Interactive Demo[/bold cyan]",
        subtitle=f"[bold white]{status_text}[/bold white]",
        border_style="bright_cyan",
    )


def save_waveform(path: str, waveform_np: np.ndarray, sample_rate: int, speed: float) -> Path:
    waveform = torch.from_numpy(waveform_np).T  # (channels, samples)
    if speed != 1.0:
        waveform, _ = F.speed(waveform, sample_rate, speed)
    audio = waveform.T.numpy()
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype(np.int16)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(int(pcm16.shape[1]))
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(pcm16.tobytes())
    return output_path


def _apply_generation_defaults(runtime: OnnxTtsRuntime, config: dict) -> None:
    gd = runtime.manifest["generation_defaults"]
    gd["audio_temperature"]      = config["audio_temperature"]
    gd["audio_top_p"]            = config["audio_top_p"]
    gd["audio_top_k"]            = config["audio_top_k"]
    gd["text_temperature"]       = config["text_temperature"]
    gd["text_top_p"]             = config["text_top_p"]
    gd["text_top_k"]             = config["text_top_k"]
    gd["audio_repetition_penalty"] = config["audio_repetition_penalty"]


def main() -> None:
    # ── Two-pass config: resolve --config first, then load YAML ───────────────
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=str(_DEFAULT_CONFIG_PATH))
    pre_args, _ = pre.parse_known_args()
    cfg = _load_config(pre_args.config)

    parser = argparse.ArgumentParser(description="MOSS-TTS-Nano CPU interactive demo (ONNX finetuned model)")
    parser.add_argument("--config",             default=pre_args.config,    help="YAML config file")
    parser.add_argument("--model-dir",          help="ONNX model directory")
    parser.add_argument("--threads",  type=int, help="CPU thread count")
    parser.add_argument("--execution-provider", help="onnxruntime execution provider (cpu/cuda)")

    parser.set_defaults(
        model_dir          = cfg.get("model_dir",          DEFAULT_MODEL_DIR),
        threads            = cfg.get("threads",            DEFAULT_THREADS),
        execution_provider = cfg.get("execution_provider", DEFAULT_EXECUTION_PROVIDER),
    )
    args = parser.parse_args()

    # ── Runtime config dict (slash commands mutate this live) ─────────────────
    config = {
        "language":               cfg.get("language",               DEFAULT_LANGUAGE),
        "do_sample":              cfg.get("do_sample",              DEFAULT_DO_SAMPLE),
        "seed":                   cfg.get("seed"),
        "speed":                  cfg.get("speed",                  DEFAULT_SPEED),
        "audio_temperature":      cfg.get("audio_temperature",      DEFAULT_AUDIO_TEMP),
        "audio_top_p":            cfg.get("audio_top_p",            DEFAULT_AUDIO_TOP_P),
        "audio_top_k":            cfg.get("audio_top_k",            DEFAULT_AUDIO_TOP_K),
        "text_temperature":       cfg.get("text_temperature",       DEFAULT_TEXT_TEMP),
        "text_top_p":             cfg.get("text_top_p",             DEFAULT_TEXT_TOP_P),
        "text_top_k":             cfg.get("text_top_k",             DEFAULT_TEXT_TOP_K),
        "audio_repetition_penalty": cfg.get("audio_repetition_penalty", DEFAULT_REPETITION_PENALTY),
        "max_new_frames":         cfg.get("max_new_frames",         DEFAULT_MAX_NEW_FRAMES),
        "threads":                args.threads,
        "execution_provider":     args.execution_provider,
    }
    frame_multiplier  = cfg.get("frame_multiplier",  DEFAULT_FRAME_MULTIPLIER)
    output_path_base  = cfg.get("output_path_base",  DEFAULT_OUTPUT_PATH_BASE)

    console.clear()
    console.print(Panel.fit(
        "[bold cyan]MOSS-TTS-Nano CPU Interactive Demo[/bold cyan]\n"
        f"[dim]Loading ONNX model from {args.model_dir} ...[/dim]",
        border_style="cyan",
    ))

    psutil.cpu_percent(interval=None)

    # ── Load model ────────────────────────────────────────────────────────────
    try:
        load_start = timeit.default_timer()
        with Live(create_dashboard(get_hw_stats(), config, "Loading ONNX model..."),
                  refresh_per_second=4, console=console) as live:
            runtime = OnnxTtsRuntime(
                model_dir=args.model_dir,
                thread_count=args.threads,
                execution_provider=args.execution_provider,
            )
            live.update(create_dashboard(get_hw_stats(), config, "Model ready!"))
            time.sleep(0.8)
        load_elapsed = timeit.default_timer() - load_start
        console.print(f"[dim]Model loaded in {load_elapsed:.2f}s[/dim]")
    except Exception as e:
        logger.error(f"Failed to load ONNX model: {e}")
        return

    # ── Interactive loop ──────────────────────────────────────────────────────
    session_count = 0
    while True:
        console.print(
            "\n[bold cyan]Enter text[/bold cyan] "
            "[dim](or /help for commands):[/dim]"
        )
        user_input = input("> ").strip()

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            break

        if user_input.startswith("/"):
            parts = user_input[1:].split(maxsplit=1)
            cmd   = parts[0].lower() if parts else ""
            val   = parts[1].strip() if len(parts) > 1 else ""

            if cmd == "help":
                console.print(
                    "[yellow]Commands:[/yellow]\n"
                    "  /speed <v>        — playback speed (0.5–2.0, default 1.0)\n"
                    "  /temp <v>         — audio temperature\n"
                    "  /top_p <v>        — audio top-p\n"
                    "  /penalty <v>      — repetition penalty\n"
                    "  /max <n>          — max generated frames\n"
                    "  /sample on|off    — toggle stochastic sampling\n"
                    "  /wetext on|off    — toggle WeTextProcessing normalizer\n"
                    "  exit              — quit"
                )
            elif cmd == "speed" and val:
                config["speed"] = float(val)
                console.print(f"[green]Speed -> {val}x[/green]")
            elif cmd == "temp" and val:
                config["audio_temperature"] = float(val)
                console.print(f"[green]Audio temp -> {val}[/green]")
            elif cmd == "top_p" and val:
                config["audio_top_p"] = float(val)
                console.print(f"[green]Top-p -> {val}[/green]")
            elif cmd == "penalty" and val:
                config["audio_repetition_penalty"] = float(val)
                console.print(f"[green]Repetition penalty -> {val}[/green]")
            elif cmd == "max" and val:
                config["max_new_frames"] = int(val)
                console.print(f"[green]Max frames -> {val}[/green]")
            elif cmd == "sample" and val:
                config["do_sample"] = val.lower() in ("on", "1", "true", "yes")
                console.print(f"[green]Sampling -> {'on' if config['do_sample'] else 'off'}[/green]")
            elif cmd == "wetext" and val:
                config["_wetext"] = val.lower() in ("on", "1", "true", "yes")
                console.print(f"[green]WeTextProcessing -> {'on' if config.get('_wetext') else 'off'}[/green]")
            else:
                console.print("[red]Unknown command or missing value. Type /help for options.[/red]")
            continue

        # ── Synthesis ─────────────────────────────────────────────────────────
        session_count += 1
        num_words    = len(user_input.split())
        dynamic_max  = min(config["max_new_frames"], max(50, num_words * frame_multiplier))
        output_path  = f"{output_path_base}_{session_count}.wav"
        status_msg   = f"Synthesizing ({num_words} words)…"

        with Live(create_dashboard(get_hw_stats(), config, status_msg),
                  refresh_per_second=4, console=console) as live:
            _apply_generation_defaults(runtime, config)

            result_container: dict = {}

            def _synth(text: str) -> None:
                try:
                    result_container["result"] = runtime.synthesize(
                        text=text,
                        prompt_audio_path=None,
                        output_audio_path=None,
                        do_sample=config["do_sample"],
                        streaming=True,
                        max_new_frames=dynamic_max,
                        enable_wetext=bool(config.get("_wetext", False)),
                        enable_normalize_tts_text=False,
                        seed=config["seed"],
                    )
                except Exception as exc:
                    result_container["error"] = exc

            synth_start  = timeit.default_timer()
            synth_thread = threading.Thread(target=_synth, args=(user_input,))
            synth_thread.start()
            while synth_thread.is_alive():
                live.update(create_dashboard(get_hw_stats(), config, status_msg))
                time.sleep(0.2)
            synth_elapsed = timeit.default_timer() - synth_start

            if "error" in result_container:
                live.update(create_dashboard(
                    get_hw_stats(), config,
                    f"[red]Error: {result_container['error']}[/red]",
                ))
                time.sleep(2)
                continue

            res = result_container["result"]
            live.update(create_dashboard(get_hw_stats(), config, "Saving…"))
            saved_path = save_waveform(output_path, res["waveform"], res["sample_rate"], config["speed"])
            frames_generated = int(res["audio_token_ids"].shape[0])

            live.update(create_dashboard(get_hw_stats(), config, "Done!"))
            time.sleep(0.4)

        console.print(
            f"[bold green]Done![/bold green] Saved: [bold]{saved_path}[/bold] "
            f"[dim](frames {frames_generated}/{dynamic_max}, {synth_elapsed:.2f}s)[/dim]"
        )


if __name__ == "__main__":
    main()
