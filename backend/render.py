"""Compose a vertical 1080x1920 Short from a landscape clip with ffmpeg.

Layouts (all 1080x1920):
  game_top   game panel on top, webcam below          (gaming + facecam; default)
  cam_top    webcam on top, game below
  game_fit   blurred background, whole game frame (16:9) in the middle, webcam at the bottom
  face       9:16 window that follows the streamer's face (just chatting / full-screen cam)
  blur_fit   whole frame on a blurred background (gameplay without a cam)
  center     plain 9:16 centre crop
Text: hook at the top for the first seconds, word-by-word captions where they don't cover a face.
Encode: Intel Quick Sync (h264_qsv) when available, else libx264. Audio loudness-normalised to
-14 LUFS (what Shorts / Reels play at).
"""
from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path

from tools import FFMPEG, FONTS

OW, OH = 1080, 1920
LAYOUTS = ["game_top", "cam_top", "game_fit", "face", "blur_fit", "center"]
LAYOUT_LABELS = {
    "game_top": "Game top, cam bottom", "cam_top": "Cam top, game bottom",
    "game_fit": "Full game + cam (blurred bg)", "face": "Follow face (just chatting)",
    "blur_fit": "Full frame, blurred bg", "center": "Centre crop",
}

_encoder: str | None = None
_enc_lock = threading.Lock()


def encoder() -> str:
    """h264_qsv if the Intel GPU encoder works on this machine, else libx264."""
    global _encoder
    with _enc_lock:
        if _encoder is None:
            r = subprocess.run([str(FFMPEG), "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.2",
                                "-c:v", "h264_qsv", "-f", "null", "-"], capture_output=True)
            _encoder = "h264_qsv" if r.returncode == 0 else "libx264"
    return _encoder


def default_layout(det: dict) -> str:
    return {"split": "game_top", "face": "face", "game": "blur_fit"}.get(det.get("kind"), "blur_fit")


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


def _crop_to_aspect(box_px: tuple[float, float, float, float], aspect: float, W: int, H: int,
                    focus: tuple[float, float] | None = None) -> tuple[int, int, int, int]:
    """Largest crop of `aspect` (w/h) inside box (x0,y0,x1,y1), centred on focus (or the box centre).
    Returns ffmpeg crop w, h, x, y (even, inside the frame)."""
    x0, y0, x1, y1 = box_px
    bw, bh = x1 - x0, y1 - y0
    if bw / bh > aspect:
        h = bh; w = bh * aspect
    else:
        w = bw; h = bw / aspect
    fx, fy = focus if focus else ((x0 + x1) / 2, (y0 + y1) / 2)
    x = min(max(fx - w / 2, x0), x1 - w)
    y = min(max(fy - h / 2, y0), y1 - h)
    w, h = _even(w), _even(h)
    x = int(min(max(0, x), W - w)); y = int(min(max(0, y), H - h))
    return w, h, x, y


def plan(layout: str, det: dict, W: int, H: int, opts: dict) -> dict:
    """Filter graph + where the text goes for one layout. det: layout.detect() result (fractions)."""
    gb = det.get("game") or [0, 0, 1, 1]
    game_px = (gb[0] * W, gb[1] * H, gb[2] * W, gb[3] * H)
    cam = det.get("cam")
    face = det.get("face")
    zoom = float(opts.get("game_zoom", 1.0))
    if layout in ("game_top", "cam_top", "game_fit") and not cam:
        layout = "blur_fit"
    if layout == "face" and not face and not det.get("face_path"):
        layout = "center"

    bg = ("[0:v]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=12:2,"
          "eq=brightness=-0.12:saturation=1.2,scale=1080:1920[bg]")

    if layout in ("game_top", "cam_top"):
        cam_px = (cam[0] * W, cam[1] * H, cam[2] * W, cam[3] * H)
        cam_aspect = (cam_px[2] - cam_px[0]) / max(1.0, cam_px[3] - cam_px[1])
        hc = _even(min(860, max(600, OW / cam_aspect)) * float(opts.get("cam_scale", 1.0)))
        hg = OH - hc
        fx = (face[0] * W, face[1] * H) if face else None
        cw, ch, cx, cy = _crop_to_aspect(cam_px, OW / hc, W, H, fx)
        # game: the middle of the game area, zoomed; keep away from the webcam if it would show
        gx0, gy0, gx1, gy1 = game_px
        gh = (gy1 - gy0) / zoom
        gw = min(gx1 - gx0, gh * OW / hg)
        centre = (gx0 + gx1) / 2 + float(opts.get("game_shift", 0.0)) * (gx1 - gx0)
        gcx = centre
        if cam_px[0] < centre + gw / 2 and cam_px[2] > centre - gw / 2:   # webcam inside the crop
            left_room = cam_px[0] - gx0
            right_room = gx1 - cam_px[2]
            gcx = (gx0 + cam_px[0]) / 2 if left_room > right_room else (cam_px[2] + gx1) / 2
            gcx = min(max(gcx, gx0 + gw / 2), gx1 - gw / 2)
        gw_, gh_, gx, gy = _crop_to_aspect((gcx - gw / 2, (gy0 + gy1) / 2 - gh / 2, gcx + gw / 2, (gy0 + gy1) / 2 + gh / 2),
                                           OW / hg, W, H)
        g = f"[0:v]crop={gw_}:{gh_}:{gx}:{gy},scale={OW}:{hg}:flags=lanczos,setsar=1[g]"
        c = f"[0:v]crop={cw}:{ch}:{cx}:{cy},scale={OW}:{hc}:flags=lanczos,setsar=1[c]"
        stack = "[g][c]vstack=inputs=2[v0]" if layout == "game_top" else "[c][g]vstack=inputs=2[v0]"
        seam = hg if layout == "game_top" else hc
        return {"layout": layout, "graph": ";".join([g, c, stack]),
                "caption_y": seam, "hook_y": 260 if layout == "game_top" else hc + 260}

    if layout == "game_fit":
        cam_px = (cam[0] * W, cam[1] * H, cam[2] * W, cam[3] * H)
        hc = 700
        fx = (face[0] * W, face[1] * H) if face else None
        cw, ch, cx, cy = _crop_to_aspect(cam_px, OW / hc, W, H, fx)
        gx0, gy0, gx1, gy1 = game_px
        gw_, gh_, gx, gy = _crop_to_aspect(game_px, 16 / 9, W, H)
        hg = _even(OW * 9 / 16)
        top = 360
        graph = ";".join([
            bg,
            f"[0:v]crop={gw_}:{gh_}:{gx}:{gy},scale={OW}:{hg}:flags=lanczos,setsar=1[g]",
            f"[0:v]crop={cw}:{ch}:{cx}:{cy},scale={OW}:{hc}:flags=lanczos,setsar=1[c]",
            f"[bg][g]overlay=0:{top}[b1]", f"[b1][c]overlay=0:{OH - hc}[v0]",
        ])
        return {"layout": layout, "graph": graph, "caption_y": (top + hg + OH - hc) // 2, "hook_y": top // 2}

    if layout == "face":
        cw = _even(H * 9 / 16) if W / H > 9 / 16 else _even(W)
        ch = _even(cw * 16 / 9)
        path = det.get("face_path") or [[0.0, face[0]]]
        sx = lambda fx: int(min(max(fx * W - cw / 2, 0), W - cw))   # noqa: E731
        cmds = "\n".join(f"{t:.2f} crop@fc x {sx(fx)};" for t, fx in path)
        graph = (f"[0:v]sendcmd=f=facecmds.txt,crop@fc=w={cw}:h={ch}:x={sx(path[0][1])}:y={int((H - ch) / 2)},"
                 f"scale={OW}:{OH}:flags=lanczos,setsar=1[v0]")
        return {"layout": layout, "graph": graph, "caption_y": 1520, "hook_y": 300, "files": {"facecmds.txt": cmds}}

    if layout == "center":
        cw, ch, cx, cy = _crop_to_aspect(game_px, 9 / 16, W, H)
        return {"layout": layout, "graph": f"[0:v]crop={cw}:{ch}:{cx}:{cy},scale={OW}:{OH}:flags=lanczos,setsar=1[v0]",
                "caption_y": 1400, "hook_y": 300}

    # blur_fit: whole (letterbox-trimmed) frame across the width, on a blurred copy of itself
    gw_, gh_, gx, gy = _crop_to_aspect(game_px, (game_px[2] - game_px[0]) / (game_px[3] - game_px[1]), W, H)
    hg = _even(OW * gh_ / gw_)
    top = (OH - hg) // 2
    graph = ";".join([bg, f"[0:v]crop={gw_}:{gh_}:{gx}:{gy},scale={OW}:{hg}:flags=lanczos,setsar=1[g]",
                      f"[bg][g]overlay=0:{top}[v0]"])
    return {"layout": "blur_fit", "graph": graph, "caption_y": top + hg + 170, "hook_y": max(160, top - 190)}


def render(src: dict, clip_start: float, clip_end: float, layout: str, det: dict, ass_text: str | None,
           out_path: Path, workdir: Path, opts: dict | None = None, log=lambda m: None) -> dict:
    """src: fetch.fetch_clip() result. ass_text: subtitles (already positioned for this layout)."""
    opts = opts or {}
    W, H = int(src["width"]), int(src["height"])
    p = plan(layout, det, W, H, opts)
    workdir.mkdir(parents=True, exist_ok=True)
    for name, text in (p.get("files") or {}).items():
        (workdir / name).write_text(text, encoding="utf-8")
    fps = int(opts.get("fps", 30))
    graph = p["graph"]
    blur = opts.get("_blur") or []
    if blur:
        import safety
        uses = graph.count("[0:v]")
        pre, labels = safety.blur_chain(blur, W, H, "0:v", uses, fps=src.get("fps") or 30)
        for lab in labels:
            graph = graph.replace("[0:v]", f"[{lab}]", 1)
        graph = pre + ";" + graph
    manual = opts.get("_manual_blur") or []
    out_label = "v0"
    if manual:                 # boxes the user drew on the Short itself: blur the finished picture (before captions)
        import safety
        # stronger than the auto blur: a hand-picked box is meant to hide even the body's outline
        pre2, l2 = safety.blur_chain(manual, OW, OH, "v0", 1, fps=fps, prefix="m", strength=72)
        graph += ";" + pre2
        out_label = l2[0]
    vf = graph + f";[{out_label}]fps={fps}"
    clip_dur = clip_end - clip_start
    teaser = opts.get("_teaser")               # (from, to) inside the clip, played first
    dur = clip_dur + (teaser[1] - teaser[0] if teaser else 0.0)     # length of the finished Short
    if teaser:                 # cut the finished picture into [moment] + [whole clip], with a short white flash
        a, b = teaser
        vf += (f"[all];[all]split[t0][t1];[t0]trim={a:.3f}:{b:.3f},setpts=PTS-STARTPTS[tz];"
               f"[t1]setpts=PTS-STARTPTS,fade=t=in:st=0:d=0.15:color=white[main];"
               f"[tz][main]concat=n=2:v=1:a=0")
    hook = opts.get("_hook_png")
    if hook:                   # hook with emoji, drawn by Pillow: overlay it centred at the hook position
        hidx = 2 if src.get("audio") else 1
        hs = max(0.3, float(hook["secs"]))
        hy = max(0, int(hook["y"] - hook["h"] / 2))
        vf += (f"[pre];[{hidx}:v]format=rgba,fade=t=in:st=0:d=0.12:alpha=1,"
               f"fade=t=out:st={max(0.0, hs - 0.2):.2f}:d=0.2:alpha=1[hk];"
               f"[pre][hk]overlay=x=(W-w)/2:y={hy}:enable='between(t,0,{hs:.2f})':eof_action=pass")
    if ass_text:
        (workdir / "subs.ass").write_text(ass_text, encoding="utf-8")
        fonts = os.path.relpath(FONTS, workdir).replace("\\", "/")
        vf += f",ass=subs.ass:fontsdir={fonts}"
    enc = encoder()
    vf += ",format=nv12[v]" if enc == "h264_qsv" else ",format=yuv420p[v]"
    cmd = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
           "-ss", f"{clip_start - src['video_t0']:.3f}", "-t", f"{clip_dur:.3f}", "-i", os.path.abspath(src["video"])]
    if src.get("audio"):
        cmd += ["-ss", f"{clip_start - src['audio_t0']:.3f}", "-t", f"{clip_dur:.3f}", "-i", os.path.abspath(src["audio"])]
    if hook:
        cmd += ["-loop", "1", "-framerate", str(fps), "-t", f"{dur:.3f}", "-i", os.path.abspath(hook["path"])]
    amap = "1:a:0" if src.get("audio") else "0:a:0?"
    loud = "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000"
    if teaser:                 # the same cut for the sound; tiny fades so the joins don't click
        a, b = teaser
        ain = "1:a:0" if src.get("audio") else "0:a:0"
        vf += (f";[{ain}]asplit[s0][s1];[s0]atrim={a:.3f}:{b:.3f},asetpts=PTS-STARTPTS,"
               f"afade=t=out:st={b - a - 0.05:.3f}:d=0.05[az];[s1]asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.05[am];"
               f"[az][am]concat=n=2:v=0:a=1,{loud}[a]")
        amap = "[a]"
    cmd += ["-filter_complex", vf, "-map", "[v]", "-map", amap]
    if enc == "h264_qsv":
        cmd += ["-c:v", "h264_qsv", "-preset", "medium", "-global_quality", str(opts.get("quality", 21)),
                "-look_ahead_depth", "0"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(opts.get("quality", 21))]
    cmd += ["-profile:v", "high", "-g", str(fps * 2)]
    if not teaser:             # with a teaser the loudness filter is already inside the graph
        cmd += ["-af", loud]
    cmd += ["-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart", "-t", f"{dur:.3f}", os.path.abspath(out_path)]
    log(f"Rendering {p['layout']} ({enc})...")
    r = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 and enc == "h264_qsv":
        log("Intel encoder failed on this clip, retrying with the CPU encoder...")
        i = cmd.index("h264_qsv")
        cmd[i - 1:i + 7] = ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(opts.get("quality", 21))]
        cmd = [x if x != vf else vf.replace("format=nv12", "format=yuv420p") for x in cmd]
        r = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError("ffmpeg: " + r.stderr.strip()[-800:])
    return {"layout": p["layout"], "encoder": enc}


def text_positions(layout: str, det: dict, W: int, H: int, opts: dict | None = None) -> dict:
    p = plan(layout, det, W, H, opts or {})
    return {"layout": p["layout"], "caption_y": p["caption_y"], "hook_y": p["hook_y"]}


def cover(short: Path, at: float, dest: Path) -> None:
    subprocess.run([str(FFMPEG), "-loglevel", "error", "-y", "-ss", f"{at:.2f}", "-i", str(short),
                    "-frames:v", "1", "-q:v", "3", str(dest)], check=True)
