"""One-time download of the models ShortsMaker needs (setup.bat runs this). Safe to run again.

  models/face_detection_yunet_2023mar.onnx   OpenCV YuNet face detector (finds the streamer's webcam)
  models/nudenet_classifier_lite.onnx        NudeNet frame classifier ("check these moments" hints)
  models/whisper/                            faster-whisper "small" (captions), ~480 MB
The NudeNet box detector ships inside the `nudenet` pip package.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODELS = Path(__file__).resolve().parent.parent / "models"
FILES = [
    ("face_detection_yunet_2023mar.onnx",
     "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
     "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", {}),
    ("nudenet_classifier_lite.onnx",     # NudeNet v0 release asset "classifier_lite.onnx", via the GitHub API
     "https://api.github.com/repos/notAI-tech/NudeNet/releases/assets/31200012",
     "cb4d9952476ccb9f31cfe87369a882a0bfd69836b1501793cdbcd36f1ddaa2be",
     {"Accept": "application/octet-stream", "User-Agent": "ShortsMaker-setup"}),
]


def fetch(name: str, url: str, sha256: str, headers: dict) -> None:
    dest = MODELS / name
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha256:
        print(f"  ok   {name}")
        return
    print(f"  get  {name} ...", flush=True)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=600) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError(f"{name}: checksum mismatch, not saved")
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)


def main() -> int:
    MODELS.mkdir(exist_ok=True)
    print("Models:")
    import tools  # noqa: F401  (copies ffmpeg into .venv)
    for name, url, sha, headers in FILES:
        fetch(name, url, sha, headers)
    print("  get  whisper small (first time ~480 MB) ...", flush=True)
    import captions
    captions._get_model()
    print("  ok   whisper small")
    return 0


if __name__ == "__main__":
    sys.exit(main())
