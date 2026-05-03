from __future__ import annotations

import csv
import logging
import threading
import time
import timeit
import wave
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
import torchaudio.functional as F

from moss_tts_nano.onnx_tts_runtime import OnnxTtsRuntime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("batch_tts")

# ── Config ───────────────────────────────────────────────────────────────────
MODEL_DIR        = "models/MOSS-TTS-Nano-Finetuned-ONNX"
OUTPUT_DIR       = Path("generated_audio/batch_cases")
THREADS          = 4
DO_SAMPLE        = True
AUDIO_TEMP       = 0.8
AUDIO_TOP_P      = 0.95
AUDIO_TOP_K      = 25
TEXT_TEMP        = 1.0
TEXT_TOP_P       = 1.0
TEXT_TOP_K       = 50
REP_PENALTY      = 2.0
FRAME_MULTIPLIER = 12
MAX_FRAMES_CAP   = 300
SPEED            = 1.0
MONITOR_HZ       = 4           # hardware samples per second

# ── Cases ────────────────────────────────────────────────────────────────────
CASES: list[tuple[str, str]] = [
    # Navigation
    ("nav_route_stuttgart",  "Hey Audi, navigiere nach Stuttgart und zeige mir die schnellste Route."),
    ("nav_avoid_motorway",   "Hey Audi, ändere die Route und vermeide Autobahnen."),
    ("nav_charging_station", "Hey Audi, starte die Navigation zum nächsten Ladepunkt."),
    ("nav_eta",              "Hey Audi, zeige mir die voraussichtliche Ankunftszeit."),
    # Climate
    ("climate_temp_22",      "Hey Audi, stelle die Temperatur auf zweiundzwanzig Grad ein."),
    ("climate_seat_heat",    "Hey Audi, aktiviere die Sitzheizung auf der Fahrerseite."),
    ("climate_auto",         "Hey Audi, schalte die Klimaanlage auf Automatik."),
    # Media
    ("media_radio_wdr",      "Hey Audi, spiele WDR zwei."),
    ("media_volume_up",      "Hey Audi, erhöhe die Lautstärke um fünf Stufen."),
    ("media_next_track",     "Hey Audi, spiele das nächste Lied."),
    # Phone
    ("phone_call_home",      "Hey Audi, ruf zuhause an."),
    ("phone_read_messages",  "Hey Audi, lies mir die neuen Nachrichten vor."),
    # Status
    ("status_range",         "Hey Audi, wie weit kann ich noch fahren?"),
    ("status_diagnostics",   "Hey Audi, führe eine Fahrzeugdiagnose durch und zeige das Ergebnis."),
    ("status_ready",         "Hey Audi, bist du bereit und kannst du den Sprachdialog annehmen?"),
]

# ── Hardware constants (read once at startup) ─────────────────────────────────
_CUDA          = torch.cuda.is_available()
_TOTAL_RAM_MB  = psutil.virtual_memory().total / 1024 ** 2
_TOTAL_VRAM_MB = (torch.cuda.get_device_properties(0).total_memory / 1024 ** 2
                  if _CUDA else 0.0)


# ── Hardware monitor ──────────────────────────────────────────────────────────
class HwMonitor:
    """Background thread that samples CPU / RAM / VRAM at MONITOR_HZ."""

    def __init__(self) -> None:
        self._interval  = 1.0 / MONITOR_HZ
        self._phase     = "loading"
        self._lock      = threading.Lock()
        self._samples: list[dict] = []
        self._running   = False
        self._thread: threading.Thread | None = None
        self._t0        = 0.0

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def _read(self) -> dict:
        with self._lock:
            phase = self._phase
        ram = psutil.virtual_memory()
        if _CUDA:
            free_b, total_b = torch.cuda.mem_get_info(0)
            vram_mb  = (total_b - free_b) / 1024 ** 2
            vram_pct = 100.0 * vram_mb / _TOTAL_VRAM_MB
        else:
            vram_mb  = None
            vram_pct = None
        return {
            "t_s":      round(time.perf_counter() - self._t0, 3),
            "phase":    phase,
            "cpu_pct":  psutil.cpu_percent(interval=None),
            "ram_mb":   round(ram.used / 1024 ** 2, 1),
            "ram_pct":  round(ram.percent, 1),
            "vram_mb":  round(vram_mb, 1) if vram_mb is not None else "",
            "vram_pct": round(vram_pct, 1) if vram_pct is not None else "",
        }

    def _loop(self) -> None:
        psutil.cpu_percent(interval=None)          # warm-up; first call returns 0
        while self._running:
            sample = self._read()
            with self._lock:
                self._samples.append(sample)
            log.debug(
                "HW  cpu=%-5s%%  ram=%s MB (%-4s%%)  vram=%s MB",
                sample["cpu_pct"], sample["ram_mb"],
                sample["ram_pct"], sample["vram_mb"] or "n/a",
            )
            time.sleep(self._interval)

    def start(self) -> None:
        self._t0      = time.perf_counter()
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True, name="hw-monitor")
        self._thread.start()
        log.info("Hardware monitor started — %.0f Hz | CUDA=%s | total RAM %.0f MB | total VRAM %.0f MB",
                 MONITOR_HZ, _CUDA, _TOTAL_RAM_MB, _TOTAL_VRAM_MB)

    def stop(self) -> list[dict]:
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        with self._lock:
            return list(self._samples)

    def elapsed(self) -> float:
        return time.perf_counter() - self._t0


# ── CSV export ────────────────────────────────────────────────────────────────
_CSV_FIELDS = ["t_s", "phase", "cpu_pct", "ram_mb", "ram_pct", "vram_mb", "vram_pct"]

def export_csv(samples: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        w.writeheader()
        w.writerows(samples)
    log.info("CSV log exported → %s  (%d rows)", path, len(samples))


# ── Plot ──────────────────────────────────────────────────────────────────────
_CAT_COLOR = {
    "nav":     "#4e79a7",
    "climate": "#f28e2b",
    "media":   "#59a14f",
    "phone":   "#e15759",
    "status":  "#9c755f",
    "loading": "#c0bfbf",
}

def _cat(name: str) -> str:
    return name.split("_")[0]

def _color(name: str) -> str:
    return _CAT_COLOR.get(_cat(name), "#cccccc")


def plot_hw(
    samples: list[dict],
    spans: list[tuple[str, float, float]],   # (case_name, t_start, t_end)
    path: Path,
) -> None:
    ts      = [s["t_s"]    for s in samples]
    cpu     = [s["cpu_pct"] for s in samples]
    ram_mb  = [s["ram_mb"]  for s in samples]
    ram_pct = [s["ram_pct"] for s in samples]

    has_vram = _CUDA and any(s["vram_mb"] != "" for s in samples)
    vram_mb  = [s["vram_mb"] if s["vram_mb"] != "" else 0.0 for s in samples]

    nrows = 3 if has_vram else 2
    fig, axes = plt.subplots(nrows, 1, figsize=(18, 4 * nrows), sharex=True)
    fig.suptitle("MOSS-TTS-Nano Finetuned — Hardware Profile", fontsize=13, fontweight="bold")

    ax_cpu, ax_ram = axes[0], axes[1]
    ax_vr = axes[2] if has_vram else None

    # ── Shaded synthesis spans ────────────────────────────────────────────────
    seen_cats: set[str] = set()
    for ax in axes:
        # loading phase (from 0 to first case)
        if spans:
            ax.axvspan(0, spans[0][1], alpha=0.12, color=_CAT_COLOR["loading"], linewidth=0)
        for name, t0, t1 in spans:
            ax.axvspan(t0, t1, alpha=0.18, color=_color(name), linewidth=0)
            seen_cats.add(_cat(name))

    # ── Case tick labels on CPU panel ─────────────────────────────────────────
    for name, t0, _t1 in spans:
        ax_cpu.axvline(t0, color="#999999", linewidth=0.7, linestyle="--", alpha=0.8)
        label = name.replace("_", "\n")
        ax_cpu.text(t0 + 0.15, 101, label, fontsize=5, va="bottom",
                    color="#444444", clip_on=True, rotation=0)

    # ── CPU ───────────────────────────────────────────────────────────────────
    ax_cpu.plot(ts, cpu, color="#e15759", linewidth=1.3, label="CPU %")
    ax_cpu.set_ylabel("CPU (%)")
    ax_cpu.set_ylim(0, 110)
    ax_cpu.set_yticks(range(0, 101, 20))
    ax_cpu.grid(axis="y", linewidth=0.4, alpha=0.5)
    ax_cpu.legend(loc="upper right", fontsize=8)

    # ── RAM ───────────────────────────────────────────────────────────────────
    ax_ram.plot(ts, ram_mb, color="#4e79a7", linewidth=1.3, label="RAM (MB)")
    ax_r2 = ax_ram.twinx()
    ax_r2.plot(ts, ram_pct, color="#76b7b2", linewidth=0.9, linestyle=":",
               alpha=0.8, label="RAM %")
    ax_r2.set_ylabel("RAM (%)", color="#76b7b2", fontsize=9)
    ax_r2.tick_params(axis="y", labelcolor="#76b7b2")
    ax_r2.set_ylim(0, 105)
    ax_ram.set_ylabel(f"RAM (MB)  [total {_TOTAL_RAM_MB:.0f} MB]")
    ax_ram.grid(axis="y", linewidth=0.4, alpha=0.5)
    lines  = ax_ram.get_lines() + ax_r2.get_lines()
    labels = [l.get_label() for l in lines]
    ax_ram.legend(lines, labels, loc="upper right", fontsize=8)

    # ── VRAM ──────────────────────────────────────────────────────────────────
    if ax_vr is not None:
        ax_vr.plot(ts, vram_mb, color="#f28e2b", linewidth=1.3, label="VRAM (MB)")
        ax_vr.set_ylabel(f"VRAM (MB)  [total {_TOTAL_VRAM_MB:.0f} MB]")
        ax_vr.set_ylim(bottom=0)
        ax_vr.grid(axis="y", linewidth=0.4, alpha=0.5)
        ax_vr.legend(loc="upper right", fontsize=8)
        ax_vr.set_xlabel("Time (s)")
    else:
        ax_ram.set_xlabel("Time (s)")

    # ── Category legend ───────────────────────────────────────────────────────
    patches = [mpatches.Patch(color=_CAT_COLOR["loading"], alpha=0.4, label="Model loading")]
    for cat in sorted(seen_cats):
        patches.append(mpatches.Patch(color=_CAT_COLOR.get(cat, "#ccc"),
                                      alpha=0.4, label=cat.capitalize()))
    fig.legend(handles=patches, loc="lower center", ncol=len(patches),
               fontsize=8, framealpha=0.85, bbox_to_anchor=(0.5, -0.01))

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("HW profile plot saved → %s", path)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _dynamic_max_frames(text: str) -> int:
    words = len(text.split())
    return min(MAX_FRAMES_CAP, max(50, words * FRAME_MULTIPLIER))


def _save_wav(path: Path, waveform_np: np.ndarray, sample_rate: int, speed: float) -> None:
    waveform = torch.from_numpy(waveform_np).T
    if speed != 1.0:
        waveform, _ = F.speed(waveform, sample_rate, speed)
    audio = waveform.T.numpy()
    pcm16 = np.round(np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(int(pcm16.shape[1]))
        f.setsampwidth(2)
        f.setframerate(int(sample_rate))
        f.writeframes(pcm16.tobytes())


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    monitor = HwMonitor()
    monitor.set_phase("loading")
    monitor.start()

    # ── Load model ────────────────────────────────────────────────────────────
    log.info("Loading model from %s ...", MODEL_DIR)
    load_start = timeit.default_timer()
    runtime = OnnxTtsRuntime(
        model_dir=MODEL_DIR,
        thread_count=THREADS,
        execution_provider="cpu",
    )
    gd = runtime.manifest["generation_defaults"]
    gd["audio_temperature"]        = AUDIO_TEMP
    gd["audio_top_p"]              = AUDIO_TOP_P
    gd["audio_top_k"]              = AUDIO_TOP_K
    gd["text_temperature"]         = TEXT_TEMP
    gd["text_top_p"]               = TEXT_TOP_P
    gd["text_top_k"]               = TEXT_TOP_K
    gd["audio_repetition_penalty"] = REP_PENALTY
    load_elapsed = timeit.default_timer() - load_start
    log.info("Model ready in %.2fs", load_elapsed)

    # ── Synthesis loop ────────────────────────────────────────────────────────
    results: list[dict]                        = []
    spans:   list[tuple[str, float, float]]    = []

    for idx, (name, text) in enumerate(CASES, 1):
        out_path   = OUTPUT_DIR / f"{name}.wav"
        max_frames = _dynamic_max_frames(text)

        monitor.set_phase(name)
        t_start = monitor.elapsed()

        log.info("[%02d/%02d] %s", idx, len(CASES), name)
        log.info("         text       : %s", text)
        log.info("         max_frames : %d", max_frames)

        t0 = timeit.default_timer()
        result = runtime.synthesize(
            text=text,
            output_audio_path=str(out_path),
            do_sample=DO_SAMPLE,
            streaming=True,
            max_new_frames=max_frames,
            enable_wetext=False,
            enable_normalize_tts_text=False,
        )
        elapsed = timeit.default_timer() - t0

        t_end = monitor.elapsed()
        spans.append((name, t_start, t_end))

        if SPEED != 1.0:
            _save_wav(out_path, result["waveform"], result["sample_rate"], SPEED)

        frames = int(result["audio_token_ids"].shape[0])
        log.info("         saved      : %s  (%d frames, %.2fs)", out_path, frames, elapsed)
        results.append({"name": name, "frames": frames, "elapsed": elapsed})

    monitor.set_phase("idle")
    time.sleep(0.5)                   # let monitor capture a few idle samples
    samples = monitor.stop()

    # ── Export ────────────────────────────────────────────────────────────────
    csv_path  = OUTPUT_DIR / "hw_log.csv"
    plot_path = OUTPUT_DIR / "hw_profile.png"
    export_csv(samples, csv_path)
    plot_hw(samples, spans, plot_path)

    # ── Summary ───────────────────────────────────────────────────────────────
    total = sum(r["elapsed"] for r in results)
    log.info("─" * 60)
    log.info("Done — %d files in %.1fs", len(results), total)

    print("\n── Per-case summary ────────────────────────────────────────")
    print(f"{'Case':<30}  {'Frames':>6}  {'Time':>7}")
    print("─" * 50)
    for r in results:
        print(f"{r['name']:<30}  {r['frames']:>6}  {r['elapsed']:>6.2f}s")
    print("─" * 50)
    print(f"{'TOTAL':<30}  {'':>6}  {total:>6.2f}s")
    print(f"\nOutputs  → {OUTPUT_DIR}/")
    print(f"CSV log  → {csv_path}")
    print(f"HW plot  → {plot_path}")


if __name__ == "__main__":
    main()
