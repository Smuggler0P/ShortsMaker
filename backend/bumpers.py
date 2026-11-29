"""Optional intro / outro: the user's own video or picture, joined before and / or after a Short.

Files live in data/bumpers (add them in the app, or copy them there). A Short can have an intro, an outro,
both or neither. The Short is rendered as usual first; join() then puts the pieces around it, so hook,
teaser, captions and blurs are not affected. A file that isn't 9:16 is shown whole on a blurred copy of
itself; a picture stays for IMAGE_SECS.
"""
from __future__ import annotations

import re
import subprocess
import uuid
from pathlib import Path

import render as render_mod
from tools import DATA, FFMPEG

DIR = DATA / "bumpers"
VIDEO_EXT = (".mp4", ".mov", ".webm", ".mkv")
IMAGE_EXT = (".jpg", ".jpeg", ".png")
IMAGE_SECS = 2.0
MAX_SECS = 15.0                      # a longer video is cut here
MAX_BYTES = 200 * 1024 * 1024
_BAD = r'\\/:*?"<>|%\x00-\x1f'       # no paths; "%" would be read by ffmpeg as a picture-sequence pattern
_WRONG_TYPE = "Use a video (MP4, MOV, WebM, MKV) or a picture (JPG, PNG)"


def valid_name(name) -> str:
    """name if it is a plain intro / outro file name, else ""."""
    if not isinstance(name, str) or not re.fullmatch(f"[^{_BAD}]{{1,150}}", name) or name.startswith("."):
        return ""
    return name if name.lower().endswith(VIDEO_EXT + IMAGE_EXT) else ""


def path_of(name: str | None) -> Path | None:
    """The file chosen for a Short; None = no intro / outro. ValueError if the chosen file is gone."""
    if not name:
        return None
    if not valid_name(name) or not (DIR / name).is_file():
        raise ValueError(f"Intro / outro file not found: {name}. Pick another one, or None.")
    return DIR / name


def listing() -> list[dict]:
    if not DIR.exists():
        return []
    return [{"name": p.name, "image": p.suffix.lower() in IMAGE_EXT}
            for p in sorted(DIR.iterdir(), key=lambda p: p.name.lower()) if p.is_file() and valid_name(p.name)]


def probe(path: Path) -> dict:
    """{"secs": how long it plays, "audio": has sound, "image": is a picture}. ValueError if unusable."""
    import av
    image = path.suffix.lower() in IMAGE_EXT
    try:
        with av.open(str(path)) as c:
            if not c.streams.video:
                raise ValueError(_WRONG_TYPE)
            audio = bool(c.streams.audio) and not image
            secs = IMAGE_SECS if image else (c.duration or 0) / 1_000_000
            last = None
            for frame in c.decode(video=0):          # must really decode; some WebM files don't store a length
                last = frame.time or 0.0
                if image or secs > 0 or last >= MAX_SECS:
                    break
            if last is None:
                raise ValueError(f"No picture found in {path.name}")
            if secs <= 0:
                secs = last
    except (av.FFmpegError, OSError) as exc:
        raise ValueError(f"Can't read this file as a video or picture ({str(exc)[:120]})") from exc
    return {"secs": round(min(MAX_SECS, max(0.1, secs)), 3), "audio": audio, "image": image}


async def save(name: str, chunks) -> dict:
    """Store an uploaded file (chunks: async iterator of bytes). Never replaces an existing file."""
    base = str(name or "").replace("\\", "/").rsplit("/", 1)[-1]
    stem, dot, ext = base.rpartition(".")
    ext = "." + ext.lower()
    if not dot or ext not in VIDEO_EXT + IMAGE_EXT:
        raise ValueError(_WRONG_TYPE)
    stem = re.sub(f"[{_BAD}]", "_", stem).strip(" .")[:60] or "file"
    DIR.mkdir(parents=True, exist_ok=True)
    tmp = DIR / f".upload-{uuid.uuid4().hex}{ext}"       # starts with "." so it is never listed
    try:
        size = 0
        with open(tmp, "wb") as fh:
            async for chunk in chunks:
                size += len(chunk)
                if size > MAX_BYTES:
                    raise ValueError(f"The file is bigger than {MAX_BYTES // 2 ** 20} MB")
                fh.write(chunk)
        if not size:
            raise ValueError("The file is empty")
        info = probe(tmp)
        dest, n = DIR / f"{stem}{ext}", 2
        while dest.exists():
            dest, n = DIR / f"{stem} ({n}){ext}", n + 1
        tmp.rename(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return {"name": dest.name, "secs": info["secs"]}


def join(body: Path, body_secs: float, intro: Path | None, outro: Path | None, out: Path, fps: int = 30,
         quality: int = 21, log=lambda m: None) -> dict:
    """[intro] + body (a finished Short) + [outro] -> out. Intro / outro sound is brought to the same
    loudness as the Short. Returns {"intro_secs", "outro_secs"} (0 = not used)."""
    ow, oh = render_mod.OW, render_mod.OH
    inputs, graph, pads = [], [], []
    added = {"intro_secs": 0.0, "outro_secs": 0.0}
    segments = [(k, p) for k, p in (("intro_secs", intro), (None, body), ("outro_secs", outro)) if p is not None]
    for i, (key, path) in enumerate(segments):
        info = probe(path)
        secs = info["secs"] if key else body_secs
        if key:
            added[key] = secs
        if info["image"]:
            inputs += ["-loop", "1", "-framerate", str(fps)]
        inputs += ["-t", f"{secs:.3f}", "-i", str(path.resolve())]
        v = f"[{i}:v:0]"
        if key:                      # any shape -> 1080x1920: whole picture on a blurred copy of itself
            graph.append(
                f"{v}split[s{i}][f{i}];[s{i}]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,"
                f"boxblur=12:2,eq=brightness=-0.12:saturation=1.2,scale={ow}:{oh}[bg{i}];"
                f"[f{i}]scale={ow}:{oh}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos[fg{i}];"
                f"[bg{i}][fg{i}]overlay=(W-w)/2:(H-h)/2[fit{i}]")
            v = f"[fit{i}]"
        # picture and sound of every piece get exactly the same length, so nothing drifts after a join
        graph.append(f"{v}fps={fps},tpad=stop_mode=clone:stop_duration={secs:.3f},trim=duration={secs:.3f},"
                     f"setpts=PTS-STARTPTS,setsar=1,format=yuv420p[v{i}]")
        if info["audio"]:
            level = "loudnorm=I=-14:TP=-1.5:LRA=11," if key else ""      # the Short is already levelled
            graph.append(f"[{i}:a:0]{level}aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,apad,"
                         f"atrim=duration={secs:.3f},asetpts=PTS-STARTPTS[a{i}]")
        else:
            graph.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={secs:.3f},aformat=sample_fmts=fltp[a{i}]")
        pads.append(f"[v{i}][a{i}]")
    graph.append(f"{''.join(pads)}concat=n={len(segments)}:v=1:a=1[vc][a]")

    def run(enc: str):
        pix = "nv12" if enc == "h264_qsv" else "yuv420p"
        codec = (["-c:v", "h264_qsv", "-preset", "medium", "-global_quality", str(quality), "-look_ahead_depth", "0"]
                 if enc == "h264_qsv" else ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(quality)])
        cmd = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y", *inputs,
               "-filter_complex", ";".join(graph + [f"[vc]format={pix}[v]"]), "-map", "[v]", "-map", "[a]", *codec,
               "-profile:v", "high", "-g", str(fps * 2), "-c:a", "aac", "-b:a", "128k", "-ar", "48000",
               "-movflags", "+faststart", str(out.resolve())]
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")

    enc = render_mod.encoder()
    r = run(enc)
    if r.returncode != 0 and enc == "h264_qsv":
        log("Intel encoder failed on the intro / outro, retrying with the CPU encoder...")
        r = run("libx264")
    if r.returncode != 0:
        raise RuntimeError("ffmpeg (intro / outro): " + r.stderr.strip()[-800:])
    return added
