from __future__ import annotations

import argparse
import logging
import os
import random
import time
import timeit
import wave
import numpy as np
from pathlib import Path

# Required by PyTorch for deterministic CuBLAS behavior on CUDA >= 10.2.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import yaml
import psutil
import torch
import torchaudio.functional as F
from rich.columns import Columns
from rich.console import Console
from rich.live import Live
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table

from moss_tts_nano.moss_tts_nano_runtime import NanoTTSService

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "demo_torch.yaml"


def _load_config(path: str | Path | None) -> dict:
    if path is None:
        return {}
    p = Path(path).expanduser()
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ── Defaults ─────────────────────────────────────────────────────────────────

# These defaults are the main tuning surface for the demo. Values that must be
# known before model load are exposed as argparse flags below; per-request
# values are copied into the runtime config dict and can also be changed with
# slash commands in the interactive loop.

# Model assets. Override these at startup with:
#   python demo_torch.py --checkpoint <checkpoint-or-output-root> --codec-path <repo-or-path>
# If this points at an output root, the demo picks checkpoint-last when it
# exists, otherwise the highest checkpoint-epoch-N directory.
DEFAULT_CHECKPOINT = "output/last"
DEFAULT_CODEC_PATH = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"

# Metadata shown in the dashboard. The selected checkpoint and optional
# --prompt-audio are what actually determine voice behavior at synthesis time.
DEFAULT_VOICE         = "German-Finetune"
DEFAULT_LANGUAGE      = "de"

# Audio post-processing speed is deterministic. 1.0 writes the generated
# waveform unchanged; values above 1.0 make output faster/shorter, below 1.0
# slower/longer. Tune with: /speed <value>
DEFAULT_SPEED         = 0.8

# Deterministic generation controls. Greedy decoding is deterministic because
# it selects the highest-scoring token instead of sampling. Temperature and
# top_p are kept neutral here; they only affect output when do_sample=True.
DEFAULT_DO_SAMPLE     = False
DEFAULT_SEED          = 42
DEFAULT_AUDIO_TEMP    = 1.0
DEFAULT_TEXT_TEMP     = 1.0
DEFAULT_TOP_P         = 1.0
# Repetition penalty is deterministic, but it still changes greedy token
# selection. Use 1.0 for neutral argmax; keep >1.0 to reduce looping.
DEFAULT_REPETITION_PENALTY = 2.0

# Length controls. The demo estimates a frame budget from word count, then
# clamps it to DEFAULT_MAX_NEW_FRAMES. Increase FRAME_MULTIPLIER or the max if
# long sentences get cut off; decrease them if generation runs too long.
# DEFAULT_MAX_NEW_FRAMES can be changed during a session with: /frames <value>
DEFAULT_FRAME_MULTIPLIER   = 20
DEFAULT_MAX_NEW_FRAMES     = 375

# File prefix used for numbered outputs: <base>_1.wav, <base>_2.wav, ...
OUTPUT_PATH_BASE      = "generated_audio/german_interactive"

console = Console()
logging.basicConfig(
    level="INFO",
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, console=console, show_path=False)]
)
logger = logging.getLogger("moss-german-demo")

def configure_determinism(seed: int | None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False

    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as e:
        logger.warning(f"Could not enable PyTorch deterministic algorithms: {e}")

def parse_on_off(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError("expected on/off, true/false, yes/no, or 1/0")

def checkpoint_epoch_number(path: Path) -> int:
    prefix = "checkpoint-epoch-"
    if not path.name.startswith(prefix):
        return -1
    try:
        return int(path.name[len(prefix):])
    except ValueError:
        return -1

def resolve_checkpoint_path(value: str) -> str:
    raw = value.strip()
    path = Path(raw).expanduser()

    if path.exists():
        if (path / "config.json").exists() and (path / "pytorch_model.bin").exists():
            return str(path.resolve())

        checkpoint_last = path / "checkpoint-last"
        if checkpoint_last.exists():
            return str(checkpoint_last.resolve())

        epoch_checkpoints = [
            child for child in path.iterdir()
            if child.is_dir() and checkpoint_epoch_number(child) >= 0
        ]
        if epoch_checkpoints:
            latest = max(epoch_checkpoints, key=checkpoint_epoch_number)
            return str(latest.resolve())

        raise FileNotFoundError(
            f"No loadable checkpoint found in {path}. Expected checkpoint-last "
            "or checkpoint-epoch-N containing config.json and pytorch_model.bin."
        )

    if raw.startswith(("output/", "output\\", "models/", "models\\", ".", "~")):
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")

    return raw

def get_hw_stats():
    cpu_percent = psutil.cpu_percent(interval=None)
    ram = psutil.virtual_memory()
    
    vram_str = "N/A (CPU Mode)"
    if torch.cuda.is_available():
        try:
            vram_used = torch.cuda.memory_allocated() // (1024**2)
            vram_reserved = torch.cuda.memory_reserved() // (1024**2)
            vram_str = f"{vram_used}MB (Used) / {vram_reserved}MB (Res)"
        except Exception:
            vram_str = "Error"
            
    return {
        "cpu": f"[bold magenta]{cpu_percent}%[/bold magenta]",
        "ram": f"[bold green]{ram.percent}%[/bold green]",
        "vram": f"[bold blue]{vram_str}[/bold blue]"
    }

def create_dashboard(stats: dict, config: dict, status_text: str = "Idle"):
    hw_table = Table(show_header=True, header_style="bold cyan", expand=True, title="Hardware")
    hw_table.add_column("Resource")
    hw_table.add_column("Usage", justify="right")
    hw_table.add_row("CPU", stats["cpu"])
    hw_table.add_row("RAM", stats["ram"])
    hw_table.add_row("VRAM", stats["vram"])
    
    cfg_table = Table(show_header=True, header_style="bold yellow", expand=True, title="Finetuned Config")
    cfg_table.add_column("Setting")
    cfg_table.add_column("Value", justify="right")
    cfg_table.add_row("Model", "German Finetune (PyTorch)")
    cfg_table.add_row("Lang", f"[bold green]{config['language']}[/bold green]")
    cfg_table.add_row("Sample", "on" if config["do_sample"] else "[bold green]off[/bold green]")
    cfg_table.add_row("Seed", str(config["seed"]))
    cfg_table.add_row("Speed", f"{config['speed']}x")
    cfg_table.add_row("Temp", f"{config['audio_temperature']}")
    cfg_table.add_row("Top P", f"{config['audio_top_p']}")
    
    columns = Columns([Panel(hw_table, border_style="bright_blue"), Panel(cfg_table, border_style="bright_yellow")])
    
    return Panel(
        columns,
        title="[bold red]MOSS-TTS-Nano GERMAN INTERACTIVE[/bold red]",
        subtitle=f"[bold white]{status_text}[/bold white]",
        border_style="bright_red"
    )

def save_waveform_with_speed(path: str, waveform: torch.Tensor, sample_rate: int, speed: float):
    # The service returns a torch waveform; normalize it to (channels, samples)
    # before optional speed adjustment and manual WAV writing.
    waveform = waveform.detach().cpu()
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    elif waveform.ndim == 2 and waveform.shape[0] > waveform.shape[1]:
        waveform = waveform.T
    elif waveform.ndim != 2:
        raise ValueError(f"Expected waveform shape (channels, samples), got {tuple(waveform.shape)}")
    
    if speed != 1.0:
        waveform, _ = F.speed(waveform, sample_rate, speed)
        
    audio = waveform.T.numpy()
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype(np.int16)
    
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(int(waveform.shape[0]))
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(pcm16.tobytes())
    return output_path

def main():
    # Two-pass parse: resolve --config first, then load YAML before full parse.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=str(_DEFAULT_CONFIG_PATH))
    pre_args, _ = pre.parse_known_args()
    cfg = _load_config(pre_args.config)

    parser = argparse.ArgumentParser(description="MOSS-TTS-Nano German fine-tune interactive demo")
    parser.add_argument("--config", default=pre_args.config,
                        help="YAML config file (default: demo_torch.yaml next to this script)")
    parser.add_argument("--checkpoint", help="Path to fine-tuned checkpoint directory")
    parser.add_argument("--codec-path", help="MOSS-Audio-Tokenizer path or HF repo id")
    parser.add_argument("--prompt-audio", default=None,
                        help="Reference audio for voice cloning (optional)")
    parser.add_argument("--sample", action="store_true", default=None,
                        help="Enable stochastic sampling. Default is deterministic greedy decoding.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed used for deterministic setup and sampled generation.")

    # YAML values become argparse defaults; CLI args override them.
    parser.set_defaults(
        checkpoint=cfg.get("checkpoint", DEFAULT_CHECKPOINT),
        codec_path=cfg.get("codec_path", DEFAULT_CODEC_PATH),
        prompt_audio=cfg.get("prompt_audio"),
        sample=cfg.get("do_sample", DEFAULT_DO_SAMPLE),
        seed=cfg.get("seed", DEFAULT_SEED),
    )

    args = parser.parse_args()
    configure_determinism(args.seed)
    checkpoint_path = resolve_checkpoint_path(args.checkpoint)

    console.clear()
    console.print(Panel.fit(
        "[bold red]Lade Deutsches Finetune Modell...[/bold red]\n"
        f"[dim]Checkpoint: {checkpoint_path}[/dim]",
        border_style="red"
    ))

    # Runtime config is the single source of truth for per-request parameters.
    # Order of precedence: CLI args > YAML config > hardcoded DEFAULT_* constants.
    # Slash commands mutate these values live during a session.
    config = {
        "voice":               cfg.get("voice",               DEFAULT_VOICE),
        "speed":               cfg.get("speed",               DEFAULT_SPEED),
        "language":            cfg.get("language",            DEFAULT_LANGUAGE),
        "do_sample":           bool(args.sample),
        "seed":                int(args.seed),
        "audio_temperature":   cfg.get("audio_temperature",   DEFAULT_AUDIO_TEMP),
        "audio_top_p":         cfg.get("audio_top_p",         DEFAULT_TOP_P),
        "text_temperature":    cfg.get("text_temperature",    DEFAULT_TEXT_TEMP),
        "text_top_p":          cfg.get("text_top_p",          DEFAULT_TOP_P),
        "max_new_frames":      cfg.get("max_new_frames",      DEFAULT_MAX_NEW_FRAMES),
        "repetition_penalty":  cfg.get("repetition_penalty",  DEFAULT_REPETITION_PENALTY),
    }
    frame_multiplier = cfg.get("frame_multiplier", DEFAULT_FRAME_MULTIPLIER)
    output_path_base = cfg.get("output_path_base", OUTPUT_PATH_BASE)

    try:
        status_msg = "Loading PyTorch model..."
        load_started_at = timeit.default_timer()
        with Live(create_dashboard(get_hw_stats(), config, status_msg), refresh_per_second=4, console=console) as live:
            service = NanoTTSService(
                checkpoint_path=checkpoint_path,
                audio_tokenizer_path=args.codec_path,
                device="auto",
            )
            status_msg = "Warmup (first run takes a moment)..."
            live.update(create_dashboard(get_hw_stats(), config, status_msg))
            service.warmup(text="Hallo.")
            status_msg = "Ready!"
            live.update(create_dashboard(get_hw_stats(), config, status_msg))
            time.sleep(1)
        load_elapsed = timeit.default_timer() - load_started_at
        console.print(f"[dim]Model load + warmup: {load_elapsed:.2f}s[/dim]")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return

    session_count = 0
    status_msg = "Ready!"
    while True:
        console.print(
            "\n[bold cyan]Enter German text[/bold cyan] "
            "[dim](or 'exit' | /sample on|off | /seed <n> | /speed <v> | "
            "/temp <v> | /top_p <v> | /frames <v>):[/dim]"
        )
        user_input = input("> ").strip()

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            break

        if user_input.startswith("/"):
            # Live parameterization: slash commands change only this running
            # session. To expose another knob, add a branch here that validates
            # the value and updates config["your_key"], then pass that key to
            # synthesize() below if it is not already used.
            parts = user_input[1:].split()
            cmd = parts[0].lower() if parts else ""
            if cmd == "sample" and len(parts) > 1:
                try:
                    config["do_sample"] = parse_on_off(parts[1])
                    console.print(f"[green]Sampling -> {'on' if config['do_sample'] else 'off'}[/green]")
                except ValueError as e:
                    console.print(f"[yellow]/sample expects on or off ({e})[/yellow]")
            elif cmd == "seed" and len(parts) > 1:
                config["seed"] = int(parts[1])
                configure_determinism(config["seed"])
                console.print(f"[green]Seed -> {parts[1]}[/green]")
            elif cmd == "speed" and len(parts) > 1:
                config["speed"] = float(parts[1])
                console.print(f"[green]Speed -> {parts[1]}x[/green]")
            elif cmd == "temp" and len(parts) > 1:
                config["audio_temperature"] = float(parts[1])
                console.print(f"[green]Audio temp -> {parts[1]}[/green]")
            elif cmd == "top_p" and len(parts) > 1:
                config["audio_top_p"] = float(parts[1])
                config["text_top_p"] = float(parts[1])
                console.print(f"[green]Top_p -> {parts[1]}[/green]")
            elif cmd == "frames" and len(parts) > 1:
                config["max_new_frames"] = int(parts[1])
                console.print(f"[green]Max frames -> {parts[1]}[/green]")
            else:
                console.print(
                    "[yellow]Commands: /sample on|off  /seed <n>  /speed <v>  "
                    "/temp <v>  /top_p <v>  /frames <v>  exit[/yellow]"
                )
            continue

        session_count += 1
        output_path = f"{output_path_base}_{session_count}.wav"

        # Scale max frames to text length. frame_multiplier estimates frames per
        # word; 50 is a minimum budget for short prompts; max_new_frames is the
        # hard cap controlled by /frames.
        num_words = len(user_input.split())
        dynamic_max_frames = min(config["max_new_frames"], max(50, num_words * frame_multiplier))

        status_msg = f"Synthesizing ({num_words} words)..."
        with Live(create_dashboard(get_hw_stats(), config, status_msg), refresh_per_second=4, console=console) as live:
            try:
                synth_started_at = timeit.default_timer()
                res = service.synthesize(
                    # Generation parameters are intentionally pulled from
                    # config so CLI defaults and live slash commands share the
                    # same path into the model call.
                    text=user_input,
                    mode="voice_clone" if args.prompt_audio else "continuation",
                    output_audio_path=output_path,
                    prompt_audio_path=args.prompt_audio,
                    audio_temperature=config["audio_temperature"],
                    audio_top_p=config["audio_top_p"],
                    audio_repetition_penalty=config["repetition_penalty"],
                    text_temperature=config["text_temperature"],
                    text_top_p=config["text_top_p"],
                    max_new_frames=dynamic_max_frames,
                    do_sample=config["do_sample"],
                    seed=config["seed"],
                )

                status_msg = "Saving audio..."
                live.update(create_dashboard(get_hw_stats(), config, status_msg))

                if config["speed"] == 1.0:
                    saved_path = Path(res["audio_path"])
                else:
                    saved_path = save_waveform_with_speed(
                        output_path,
                        res["waveform"],
                        res["sample_rate"],
                        config["speed"],
                    )
                total_elapsed = timeit.default_timer() - synth_started_at
                runtime_elapsed = float(res.get("elapsed_seconds", total_elapsed))
                save_elapsed = max(0.0, total_elapsed - runtime_elapsed)
                generated_frames = int(res["audio_token_ids"].shape[0])

                status_msg = "Done!"
                live.update(create_dashboard(get_hw_stats(), config, status_msg))
                time.sleep(0.5)

            except Exception as e:
                status_msg = f"[red]Error: {e}[/red]"
                live.update(create_dashboard(get_hw_stats(), config, status_msg))
                time.sleep(2)
                continue

        console.print(
            f"[bold green]Done![/bold green] Saved: [bold]{saved_path}[/bold] "
            f"[dim](frames {generated_frames}/{dynamic_max_frames}, synthesis {runtime_elapsed:.2f}s, "
            f"save/post {save_elapsed:.2f}s, total {total_elapsed:.2f}s)[/dim]"
        )

if __name__ == "__main__":
    main()
