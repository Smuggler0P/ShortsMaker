"""Download ONLY a clip's time window of a YouTube video, never the full stream.

Fast path (DASH mp4 with a segment index):
  * yt-dlp resolves the stream URLs once per video (cached ~1 h; URLs stay valid for hours).
  * Video (avc1, up to 1080p) and audio (m4a, ORIGINAL language) are fragmented mp4 files whose
    `sidx` box maps every ~5 s segment to a byte range. We read that index, then fetch just the
    segments that cover the clip, split over several connections at once (one connection is
    throttled to ~1.5 MB/s; 6 together are ~3-4x faster).
  * Output = init segment + those fragments: a valid mp4 that ffmpeg can seek in. Each file
    records the video time of its first frame (`video_t0` / `audio_t0`).
Fallback: yt-dlp --download-sections (slower: one connection, via ffmpeg).

Files live in work/<job>/ and are deleted after the Short is rendered (pipeline.py).
"""
from __future__ import annotations

import json
import struct
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools import FFMPEG, YTDLP

VIDEO_FMT = "bv*[height<=1080][vcodec^=avc1][protocol=https]/bv*[height<=1080][protocol=https]"
AUDIO_FMT = "ba[ext=m4a][protocol=https]/ba[protocol=https]"
SORT = ["lang", "res:1080", "fps", "vcodec:avc1"]
CHUNK = 1_500_000          # bytes per parallel request
WORKERS = 6

_info_cache: dict[str, tuple[float, dict]] = {}
_info_lock = threading.Lock()


# --------------------------------------------------------------------------- #
# stream URLs
# --------------------------------------------------------------------------- #
def video_info(url: str, max_age: float = 3600) -> dict:
    """yt-dlp metadata incl. the chosen video + audio formats (cached per URL)."""
    with _info_lock:
        hit = _info_cache.get(url)
        if hit and time.time() - hit[0] < max_age:
            return hit[1]
    import yt_dlp
    opts = {"quiet": True, "no_warnings": True, "noplaylist": True, "skip_download": True,
            "ffmpeg_location": str(FFMPEG), "format": f"({VIDEO_FMT})+({AUDIO_FMT})",
            "format_sort": SORT}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    fmts = info.get("requested_formats") or []
    out = {"id": info.get("id"), "title": info.get("title"), "channel": info.get("channel"),
           "channel_id": info.get("channel_id"), "duration": info.get("duration"),
           "language": info.get("language"),
           "video": _fmt(fmts[0]) if len(fmts) > 0 else None,
           "audio": _fmt(fmts[1]) if len(fmts) > 1 else None}
    with _info_lock:
        _info_cache[url] = (time.time(), out)
    return out


def _fmt(f: dict) -> dict:
    return {"id": f.get("format_id"), "url": f.get("url"), "headers": f.get("http_headers") or {},
            "ext": f.get("ext"), "width": f.get("width"), "height": f.get("height"), "fps": f.get("fps"),
            "language": f.get("language"), "filesize": f.get("filesize") or f.get("filesize_approx")}


# --------------------------------------------------------------------------- #
# fragmented-mp4 index
# --------------------------------------------------------------------------- #
def _get(url: str, headers: dict, a: int, b: int, retries: int = 4) -> bytes:
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={**headers, "Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            if len(data) == b - a + 1:
                return data
        except Exception:
            if i == retries - 1:
                raise
        time.sleep(0.5 * (i + 1))
    raise RuntimeError(f"short read {a}-{b}")


def _boxes(buf: bytes, pos: int = 0):
    while pos + 8 <= len(buf):
        size, typ = struct.unpack(">I4s", buf[pos:pos + 8])
        hdr = 8
        if size == 1:
            size = struct.unpack(">Q", buf[pos + 8:pos + 16])[0]
            hdr = 16
        if size < hdr:
            return
        yield typ.decode("latin-1"), pos, size, hdr
        pos += size


def read_index(f: dict) -> dict:
    """Parse ftyp/moov (init) + sidx of a DASH mp4 -> init bytes and per-segment (time, byte) table."""
    head = _get(f["url"], f["headers"], 0, 65535)
    init_end = None
    sidx = None
    for typ, pos, size, hdr in _boxes(head):
        if typ == "moov":
            init_end = pos + size
        if typ == "sidx":
            if pos + size > len(head):
                head = head + _get(f["url"], f["headers"], len(head), pos + size - 1)
            sidx = (pos, size, hdr)
            break
    if init_end is None or sidx is None:
        raise ValueError("no sidx index")
    pos, size, hdr = sidx
    b = head[pos + hdr:pos + size]
    version = b[0]
    _ref_id, timescale = struct.unpack(">II", b[4:12])
    if version == 0:
        ept, first_off = struct.unpack(">II", b[12:20]); o = 20
    else:
        ept, first_off = struct.unpack(">QQ", b[12:28]); o = 28
    count = struct.unpack(">H", b[o + 2:o + 4])[0]
    o += 4
    off = pos + size + first_off
    t = ept / timescale
    segs = []
    for _ in range(count):
        ref, dur, _sap = struct.unpack(">III", b[o:o + 12]); o += 12
        n = ref & 0x7FFFFFFF
        segs.append({"t": t, "dur": dur / timescale, "a": off, "b": off + n - 1})
        off += n
        t += dur / timescale
    return {"init": head[:init_end], "segments": segs}


def _fetch_range(f: dict, idx: dict, s0: float, s1: float, dest: Path, pool: ThreadPoolExecutor) -> float:
    segs = [s for s in idx["segments"] if s["t"] + s["dur"] > s0 and s["t"] < s1]
    if not segs:
        raise ValueError("clip outside the video")
    a, b = segs[0]["a"], segs[-1]["b"]
    parts = [(x, min(b, x + CHUNK - 1)) for x in range(a, b + 1, CHUNK)]
    data = list(pool.map(lambda r: _get(f["url"], f["headers"], *r), parts))
    with open(dest, "wb") as fh:
        fh.write(idx["init"])
        for d in data:
            fh.write(d)
    return segs[0]["t"]


def fetch_clip(url: str, start: float, end: float, dest_dir: Path, pad: float = 3.0,
               log=lambda m: None) -> dict:
    """Download [start - pad, end + pad]. Returns
    {"video", "audio" (paths or None if muxed), "video_t0", "audio_t0", "width", "height", "fps",
     "seconds", "bytes", "method"}. *_t0 = absolute video time of each file's first frame."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    s0, s1 = max(0.0, start - pad), end + pad
    t0 = time.time()
    try:
        info = video_info(url)
        v, a = info["video"], info["audio"]
        if not v or not a:
            raise ValueError("no separate DASH video + audio")
        log(f"Downloading {s1 - s0:.0f}s of {v.get('height')}p{int(v.get('fps') or 0)} video...")
        with ThreadPoolExecutor(WORKERS) as pool:
            fv = pool.submit(read_index, v)
            fa = pool.submit(read_index, a)
            iv, ia = fv.result(), fa.result()
            vp, ap = dest_dir / "video.mp4", dest_dir / "audio.m4a"
            vt0 = _fetch_range(v, iv, s0, s1, vp, pool)
            at0 = _fetch_range(a, ia, s0, s1, ap, pool)
        return {"video": str(vp), "audio": str(ap), "video_t0": vt0, "audio_t0": at0,
                "width": v.get("width"), "height": v.get("height"), "fps": v.get("fps") or 30,
                "seconds": round(time.time() - t0, 1), "bytes": vp.stat().st_size + ap.stat().st_size,
                "method": "parallel ranges", "info": {k: info[k] for k in ("id", "title", "channel", "channel_id", "language")}}
    except Exception as exc:
        log(f"Fast download unavailable ({exc}); using yt-dlp sections...")
    return _fetch_ytdlp(url, s0, s1, dest_dir, t0, log)


def _fetch_ytdlp(url: str, s0: float, s1: float, dest_dir: Path, t0: float, log) -> dict:
    cmd = [str(YTDLP), "--no-warnings", "--no-playlist", "--quiet", "--no-progress",
           "--ffmpeg-location", str(FFMPEG),
           "-f", "bv*[height<=1080]+ba/b[height<=1080]/b", "-S", ",".join(SORT),
           "--download-sections", f"*{s0:.2f}-{s1:.2f}", "--merge-output-format", "mp4",
           "-o", str(dest_dir / "source.%(ext)s"), "--print", "after_move:filepath", url]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError("yt-dlp failed: " + (r.stderr or r.stdout).strip()[-600:])
    path = Path((r.stdout.strip().splitlines() or [""])[-1])
    if not path.exists():
        path = next(iter(sorted(dest_dir.glob("source.*"))), None)
        if path is None:
            raise RuntimeError("yt-dlp produced no file")
    p = probe(path)
    return {"video": str(path), "audio": None, "video_t0": s0, "audio_t0": s0,
            "width": p["width"], "height": p["height"], "fps": p["fps"],
            "seconds": round(time.time() - t0, 1), "bytes": path.stat().st_size, "method": "yt-dlp sections",
            "info": {}}


def probe(path: Path) -> dict:
    import cv2
    cap = cv2.VideoCapture(str(path))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    return {"width": w, "height": h, "fps": round(fps, 3)}


if __name__ == "__main__":
    import sys
    import tools  # noqa: F401
    url, a, b = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    r = fetch_clip(url, a, b, Path(sys.argv[4]), log=print)
    print(json.dumps(r, indent=1))
