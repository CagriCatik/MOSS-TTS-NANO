"""Download audio from a YouTube URL and save as WAV.

Usage (from repo root):
    python scripts/download_audio.py \\
        --url https://www.youtube.com/watch?v=... \\
        --output-name data/german/raw/full_audio
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import yt_dlp

REPO_ROOT    = Path(__file__).resolve().parents[1]
DEFAULT_URL  = ""
DEFAULT_OUT  = str(REPO_ROOT / "data" / "german" / "raw" / "full_audio")


def resolve_ffmpeg_executable(ffmpeg_location: str | None = None) -> Path:
    if ffmpeg_location:
        location = Path(ffmpeg_location).expanduser()
        if location.is_dir():
            for executable_name in ("ffmpeg.exe", "ffmpeg"):
                executable = location / executable_name
                if executable.exists():
                    return executable
        if location.exists():
            return location

        executable = shutil.which(ffmpeg_location)
        if executable:
            return Path(executable)

        raise FileNotFoundError(f"ffmpeg not found at --ffmpeg-location={ffmpeg_location}")

    executable = shutil.which("ffmpeg")
    if executable:
        return Path(executable)

    for candidate_dir in (Path("C:/ffmpeg/bin"),):
        executable = candidate_dir / "ffmpeg.exe"
        if executable.exists():
            return executable

    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError(
            "ffmpeg was not found on PATH or at C:/ffmpeg/bin. Install it, pass "
            "--ffmpeg-location, or install the Python fallback with: pip install imageio-ffmpeg"
        ) from exc

    return Path(imageio_ffmpeg.get_ffmpeg_exe())


def download(url: str, output_name: str, ffmpeg_location: str | None = None, keep_source: bool = False) -> None:
    output_base = Path(output_name)
    output_path = output_base if output_base.suffix.lower() == ".wav" else output_base.with_suffix(".wav")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    source_template = str(output_path.with_name(f"{output_path.stem}.download.%(ext)s"))

    ydl_opts: dict = {
        "format": "bestaudio/best",
        "outtmpl": source_template,
    }

    print(f"Downloading: {url}")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        requested_downloads = info.get("requested_downloads") or []
        downloaded_path = requested_downloads[0].get("filepath") if requested_downloads else ydl.prepare_filename(info)

    source_path = Path(downloaded_path)
    ffmpeg_executable = resolve_ffmpeg_executable(ffmpeg_location)

    print(f"Converting to WAV with: {ffmpeg_executable}")
    subprocess.run(
        [
            str(ffmpeg_executable),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source_path),
            "-vn",
            "-ar",
            "48000",
            "-ac",
            "1",
            str(output_path),
        ],
        check=True,
    )

    if not keep_source:
        source_path.unlink(missing_ok=True)

    print(f"Saved to: {output_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download YouTube audio as WAV for TTS fine-tuning.")
    p.add_argument("--url",         required=True, help="YouTube video URL.")
    p.add_argument("--output-name", default=DEFAULT_OUT,
                   help="Output base path (without extension).")
    p.add_argument("--ffmpeg-location", default=None,
                   help="ffmpeg executable or directory. Defaults to PATH, then imageio-ffmpeg if installed.")
    p.add_argument("--keep-source", action="store_true",
                   help="Keep the downloaded compressed source audio next to the WAV.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download(args.url, args.output_name, args.ffmpeg_location, args.keep_source)
