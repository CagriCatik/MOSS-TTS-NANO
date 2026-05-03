from __future__ import annotations

import argparse
import logging
import threading
import time
import wave
import numpy as np
from pathlib import Path

import psutil
import torch
import torchaudio.functional as F
from rich.columns import Columns
from rich.console import Console
from rich.live import Live
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table

from moss_tts_nano.onnx_tts_runtime import OnnxTtsRuntime, DEFAULT_BROWSER_ONNX_MODEL_DIR

# ── Defaults ─────────────────────────────────────────────────────────────────
# Voices: Adam (M), Bella (F), Junhao (M/ZH), Xiaoyu (F/ZH), Trump (M/EN)
DEFAULT_VOICE          = "Adam"
DEFAULT_SPEED          = 1.0
DEFAULT_LANGUAGE       = "de"
DEFAULT_AUDIO_TEMP     = 0.75   # 0.7-0.8 is the sweet spot: natural but stable
DEFAULT_TEXT_TEMP      = 0.7
DEFAULT_TOP_P          = 0.95
DEFAULT_MAX_NEW_FRAMES = 375
DEFAULT_THREADS        = 4
OUTPUT_PATH_BASE       = "generated_audio/interactive_output"

# Setup Rich Console and Logging
console = Console()
logging.basicConfig(
    level="INFO",
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, console=console, show_path=False)]
)
logger = logging.getLogger("moss-demo")

def get_hw_stats():
    """Fetch current hardware usage statistics."""
    cpu_percent = psutil.cpu_percent(interval=None)
    ram = psutil.virtual_memory()
    
    vram_str = "N/A (CPU Mode)"
    if torch.cuda.is_available():
        try:
            vram_used = torch.cuda.memory_allocated() // (1024**2)
            vram_reserved = torch.cuda.memory_reserved() // (1024**2)
            vram_str = f"{vram_used}MB (Used) / {vram_reserved}MB (Reserved)"
        except Exception:
            vram_str = "Error"
            
    return {
        "cpu": f"[bold magenta]{cpu_percent}%[/bold magenta]",
        "ram": f"[bold green]{ram.percent}%[/bold green] ({ram.used // (1024**2)}MB)",
        "vram": f"[bold blue]{vram_str}[/bold blue]"
    }

def create_dashboard(stats: dict, config: dict, status_text: str = "Idle"):
    """Create a rich dashboard layout."""
    # Hardware Table
    hw_table = Table(show_header=True, header_style="bold cyan", expand=True, title="Hardware Usage")
    hw_table.add_column("Resource", style="dim")
    hw_table.add_column("Usage", justify="right")
    hw_table.add_row("CPU", stats["cpu"])
    hw_table.add_row("RAM", stats["ram"])
    hw_table.add_row("VRAM", stats["vram"])
    
    # Config Table
    cfg_table = Table(show_header=True, header_style="bold yellow", expand=True, title="Model Configuration")
    cfg_table.add_column("Setting", style="dim")
    cfg_table.add_column("Value", justify="right")
    cfg_table.add_row("Voice", f"[bold white]{config['voice']}[/bold white]")
    cfg_table.add_row("Language", f"[bold green]{config['language']}[/bold green]")
    cfg_table.add_row("Speed", f"{config['speed']}x")
    cfg_table.add_row("Audio Temp", f"{config['audio_temperature']}")
    cfg_table.add_row("Top P", f"{config['audio_top_p']}")
    cfg_table.add_row("Text Temp", f"{config['text_temperature']}")
    cfg_table.add_row("Max Frames", f"{config['max_new_frames']}")
    
    # Combine into columns
    columns = Columns([Panel(hw_table, border_style="bright_blue"), Panel(cfg_table, border_style="bright_yellow")])
    
    return Panel(
        columns,
        title="[bold green]MOSS-TTS-Nano Interactive Dashboard[/bold green]",
        subtitle=f"[bold white]{status_text}[/bold white]",
        border_style="bright_green"
    )

def save_waveform_with_speed(path: str, waveform_np: np.ndarray, sample_rate: int, speed: float):
    """Save waveform with optional speed adjustment."""
    waveform = torch.from_numpy(waveform_np).T # (channels, samples)
    
    if speed != 1.0:
        # Use torchaudio.functional.speed for simple resampling speed change
        waveform, _ = F.speed(waveform, sample_rate, speed)
        
    # Convert back to numpy and save as WAV
    # We use wave module to stay consistent with the original implementation's format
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

def main():
    parser = argparse.ArgumentParser(description="MOSS-TTS-Nano Configurable Demo")
    parser.add_argument("--voice", default=DEFAULT_VOICE, help="Initial voice name")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED, help="Initial speed factor")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="CPU threads")
    args = parser.parse_args()

    console.clear()
    console.print(Panel.fit(
        "[bold white]MOSS-TTS-Nano Configurable Demo[/bold white]\n"
        "[dim]Initializing hardware monitoring and model runtime...[/dim]",
        border_style="green"
    ))

    # Initial Model Configuration using constants
    config = {
        "voice": args.voice,
        "speed": args.speed,
        "language": DEFAULT_LANGUAGE,
        "audio_temperature": DEFAULT_AUDIO_TEMP,
        "audio_top_p": DEFAULT_TOP_P,
        "text_temperature": DEFAULT_TEXT_TEMP,
        "max_new_frames": DEFAULT_MAX_NEW_FRAMES,
    }
    
    psutil.cpu_percent(interval=None) 
    
    try:
        status_msg = "Loading Model..."
        with Live(create_dashboard(get_hw_stats(), config, status_msg), refresh_per_second=4, console=console) as live:
            runtime = OnnxTtsRuntime(model_dir=None, thread_count=args.threads, execution_provider="cpu")
            builtin_voices = [v["voice"] for v in runtime.list_builtin_voices()]
            status_msg = "Model Ready!"
            live.update(create_dashboard(get_hw_stats(), config, status_msg))
            time.sleep(1)
    except Exception as e:
        logger.error(f"Initialization failed: {e}")
        return

    session_count = 0
    while True:
        console.print("\n[bold cyan]Input text or command[/bold cyan] [dim](type '/help' for options):[/dim]")
        user_input = input("> ").strip()
        
        if not user_input: continue
        if user_input.lower() in ("quit", "exit"): break
        
        # Handle Commands
        if user_input.startswith("/"):
            parts = user_input[1:].split()
            cmd = parts[0].lower()
            if cmd == "help":
                console.print("[yellow]Commands:[/yellow]\n"
                              "  /voices        - List all built-in speakers\n"
                              "  /voice <name>  - Select a speaker (e.g., Junhao, Trump)\n"
                              "  /lang <val>    - Set language hint (Auto-detect by default)\n"
                              "  /speed <val>   - Change speed (0.5 to 2.0)\n"
                              "  /temp <val>    - Change audio temperature\n"
                              "  /top_p <val>   - Change top_p (0.0 to 1.0)\n"
                              "  /max <val>     - Change max frames\n"
                              "  /exit          - Quit")
            elif cmd == "voices":
                console.print(f"[bold yellow]Available Speakers:[/bold yellow]\n{', '.join(builtin_voices)}")
            elif cmd == "voice" and len(parts) > 1:
                new_voice = parts[1]
                if new_voice in builtin_voices:
                    config["voice"] = new_voice
                    console.print(f"[green]Speaker set to {new_voice}[/green]")
                else:
                    console.print(f"[red]Speaker '{new_voice}' not found. Use /voices to see the list.[/red]")
            elif cmd == "lang" and len(parts) > 1:
                config["language"] = parts[1]
                console.print(f"[green]Language hint set to {parts[1]} (Note: model primarily uses auto-detection)[/green]")
            elif cmd == "speed" and len(parts) > 1:
                config["speed"] = float(parts[1])
                console.print(f"[green]Speed set to {parts[1]}x[/green]")
            elif cmd == "temp" and len(parts) > 1:
                config["audio_temperature"] = float(parts[1])
                console.print(f"[green]Audio Temperature set to {parts[1]}[/green]")
            elif cmd == "top_p" and len(parts) > 1:
                config["audio_top_p"] = float(parts[1])
                console.print(f"[green]Top P set to {parts[1]}[/green]")
            elif cmd == "max" and len(parts) > 1:
                config["max_new_frames"] = int(parts[1])
                console.print(f"[green]Max frames set to {parts[1]}[/green]")
            else:
                console.print("[red]Unknown command or missing value.[/red]")
            continue

        # Synthesis
        session_count += 1
        output_path = f"{OUTPUT_PATH_BASE}_{session_count}.wav"
        status_msg = f"Synthesizing '{user_input[:20]}...'"
        
        with Live(create_dashboard(get_hw_stats(), config, status_msg), refresh_per_second=4, console=console) as live:
            # Apply config to runtime
            runtime.manifest["generation_defaults"]["audio_temperature"] = config["audio_temperature"]
            runtime.manifest["generation_defaults"]["audio_top_p"] = config["audio_top_p"]
            runtime.manifest["generation_defaults"]["text_temperature"] = config["text_temperature"]
            runtime.manifest["generation_defaults"]["max_new_frames"] = config["max_new_frames"]
            
            result_container = {}
            def run_synth(text):
                try:
                    res = runtime.synthesize(
                        text=text,
                        voice=config["voice"],
                        prompt_audio_path=None, # DISABLED VOICE CLONING AS REQUESTED
                        output_audio_path=None,
                        streaming=True,
                        enable_wetext=False,
                        enable_normalize_tts_text=False
                    )
                    result_container["result"] = res
                except Exception as e:
                    result_container["error"] = e

            synth_thread = threading.Thread(target=run_synth, args=(user_input,))
            synth_thread.start()
            
            while synth_thread.is_alive():
                live.update(create_dashboard(get_hw_stats(), config, status_msg))
                time.sleep(0.2)
            
            if "error" in result_container:
                status_msg = f"[red]Error: {result_container['error']}[/red]"
                live.update(create_dashboard(get_hw_stats(), config, status_msg))
                time.sleep(2)
                continue
                
            # Post-process speed if needed
            res = result_container["result"]
            status_msg = "Applying Speed Post-processing..." if config["speed"] != 1.0 else "Saving..."
            live.update(create_dashboard(get_hw_stats(), config, status_msg))
            
            saved_path = save_waveform_with_speed(
                output_path, 
                res["waveform"], 
                res["sample_rate"], 
                config["speed"]
            )
            
            status_msg = "Done!"
            live.update(create_dashboard(get_hw_stats(), config, status_msg))
            time.sleep(0.5)

        console.print(f"[bold green]✓ Complete![/bold green] Saved to: [bold]{saved_path}[/bold]")

if __name__ == "__main__":
    main()
