"""Project-local tools (ffmpeg, deno) on PATH; nothing is installed system-wide."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV_SCRIPTS = Path(sys.executable).parent
EXE = ".exe" if os.name == "nt" else ""
FFMPEG = VENV_SCRIPTS / f"ffmpeg{EXE}"
YTDLP = VENV_SCRIPTS / f"yt-dlp{EXE}"
MODELS = ROOT / "models"
FONTS = ROOT / "fonts"
WORK = ROOT / "work"          # temporary clip downloads: deleted after each render
OUTPUT = ROOT / "output"      # finished Shorts
DATA = ROOT / "data"          # small JSON: jobs, per-channel layouts


def ensure_ffmpeg() -> str:
    if not FFMPEG.exists():
        import imageio_ffmpeg
        shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), FFMPEG)
    return str(FFMPEG)


def setup() -> None:
    ensure_ffmpeg()
    path = os.environ.get("PATH", "")
    if str(VENV_SCRIPTS) not in path.split(os.pathsep):
        os.environ["PATH"] = str(VENV_SCRIPTS) + os.pathsep + path
    for d in (WORK, OUTPUT, DATA):
        d.mkdir(parents=True, exist_ok=True)


setup()
