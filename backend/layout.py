"""Where is the streamer's webcam, where is the game? (works on ~16 sampled frames)

  1. Sample frames across the clip (960 px wide, in memory).
  2. Faces (OpenCV YuNet). The STREAMER's face is the one that stays in the same place in most
     frames; faces in the game (GTA characters...) move around, so they don't form a stable track.
  3. Face size decides the kind of stream:
       big face (fills much of the frame)  -> "face"  : just chatting / full-screen cam -> follow the face
       small stable face                   -> "split" : game + webcam overlay
       no stable face                      -> "game"  : gameplay only
  4. Webcam box: overlay borders and the cam's own room stay still while the game moves, so we
     look for the strongest STILL edges around the face (median edge map over all frames), falling
     back to a typical cam shape around the face.
  5. Letterbox: black bars above/below the game are cut from the game panel.
Coordinates returned are fractions of the source frame (0..1), so they work at any resolution.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from tools import FFMPEG, MODELS

SW, SH = 960, 540          # analysis size (16:9 sources; other ratios are padded by scale)
_FACE_MODEL = MODELS / "face_detection_yunet_2023mar.onnx"


def sample_frames(video: str, seek: float, dur: float, n: int = 16, w: int = SW, h: int = SH) -> np.ndarray:
    """n frames evenly over [seek, seek+dur) of the file, as (n, h, w, 3) BGR uint8."""
    fps = max(n / max(dur, 1.0), 0.05)
    cmd = [str(FFMPEG), "-loglevel", "error", "-ss", f"{max(0.0, seek):.3f}", "-t", f"{dur:.3f}", "-i", video,
           "-vf", f"fps={fps:.5f},scale={w}:{h}", "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    k = len(raw) // (w * h * 3)
    return np.frombuffer(raw[: k * w * h * 3], np.uint8).reshape(k, h, w, 3)


_detector = None


def faces(frame: np.ndarray, min_score: float = 0.7) -> list[tuple]:
    """[(x, y, w, h, score)] in pixels of `frame`."""
    global _detector
    h, w = frame.shape[:2]
    if _detector is None:
        _detector = cv2.FaceDetectorYN.create(str(_FACE_MODEL), "", (w, h), 0.6, 0.3, 50)
    _detector.setInputSize((w, h))
    _, det = _detector.detect(frame)
    if det is None:
        return []
    return [tuple(map(float, d[:4])) + (float(d[14]),) for d in det if d[14] >= min_score]


def letterbox(frames: np.ndarray, thr: float = 18) -> tuple[float, float]:
    """Top / bottom black bars common to all frames, as fractions of the height."""
    rows = frames.max(axis=0).mean(axis=(1, 2))          # brightest each row ever got
    h = len(rows)
    top = 0
    while top < h // 3 and rows[top] < thr:
        top += 1
    bot = h
    while bot > 2 * h // 3 and rows[bot - 1] < thr:
        bot -= 1
    return top / h, bot / h


def face_track(frames: np.ndarray) -> dict | None:
    """The stable face: cluster detections by position, keep the cluster seen in most frames."""
    dets = []
    for i, f in enumerate(frames):
        for (x, y, w, h, s) in faces(f):
            dets.append((i, x + w / 2, y + h / 2, w, h, s))
    if not dets:
        return None
    W = frames.shape[2]
    clusters: list[list] = []
    for d in sorted(dets, key=lambda d: -d[5]):
        for c in clusters:
            cx = np.median([e[1] for e in c]); cy = np.median([e[2] for e in c]); cw = np.median([e[3] for e in c])
            if abs(d[1] - cx) < max(0.6 * cw, 0.03 * W) and abs(d[2] - cy) < max(0.6 * cw, 0.03 * W) \
                    and 0.6 < d[3] / cw < 1.6:
                c.append(d)
                break
        else:
            clusters.append([d])
    n = len(frames)
    best = None
    for c in clusters:
        frames_seen = len({e[0] for e in c})
        if frames_seen < max(2, 0.35 * n):
            continue
        spread = np.std([e[1] for e in c]) + np.std([e[2] for e in c])
        score = frames_seen / n - spread / W
        if best is None or score > best[0]:
            best = (score, c, frames_seen)
    if best is None:
        return None
    c = best[1]
    return {"cx": float(np.median([e[1] for e in c])), "cy": float(np.median([e[2] for e in c])),
            "w": float(np.median([e[3] for e in c])), "h": float(np.median([e[4] for e in c])),
            "seen": best[2] / n, "spread": float(np.std([e[1] for e in c]) / W)}


def still_edges(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median over frames of horizontal / vertical edge strength: only edges that never move survive."""
    gx, gy = [], []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx.append(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)))
        gy.append(np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)))
    return np.median(np.stack(gx), axis=0), np.median(np.stack(gy), axis=0)


def _best_line(profile: np.ndarray, lo: int, hi: int, edge_at: int) -> tuple[int, float]:
    """Strongest line position in [lo, hi); the frame border itself counts as a line."""
    lo, hi = max(0, lo), min(len(profile), hi)
    if hi <= lo:
        return edge_at, 0.0
    seg = profile[lo:hi]
    i = int(np.argmax(seg))
    return lo + i, float(seg[i])


def cam_box(frames: np.ndarray, face: dict, bars: tuple[float, float] = (0.0, 1.0)) -> tuple[list[float], str]:
    """Webcam rectangle [x0, y0, x1, y1] (pixels of the analysis frames) around the face."""
    H, W = frames.shape[1:3]
    ex, ey = still_edges(frames)
    fw = face["w"]
    cx, cy = face["cx"], face["cy"]
    # search ranges: a webcam is ~2-6 face widths wide, face roughly centred in it
    xs0, xs1 = int(cx - 1.0 * fw), int(cx + 1.0 * fw)
    ys0, ys1 = int(cy - 0.8 * fw), int(cy + 0.8 * fw)
    top_prof = ey[:, max(0, xs0):xs1].mean(axis=1).copy()
    # the letterbox edges run across the whole frame: they are not the webcam's border
    for r in (int(round(bars[0] * H)), int(round(bars[1] * H))):
        if 0 < r < H:
            top_prof[max(0, r - 3):r + 4] = 0
    bot_prof = top_prof
    left_prof = ex[max(0, ys0):ys1, :].mean(axis=0)
    right_prof = left_prof
    base = float(np.median(ey)) + float(np.median(ex)) + 1.0
    t, ts = _best_line(top_prof, int(cy - 3.0 * fw), int(cy - 0.9 * fw), 0)
    b, bs = _best_line(bot_prof, int(cy + 1.0 * fw), int(cy + 3.5 * fw), H)
    l, ls = _best_line(left_prof, int(cx - 4.0 * fw), int(cx - 1.0 * fw), 0)
    r, rs = _best_line(right_prof, int(cx + 1.0 * fw), int(cx + 4.0 * fw), W)
    # a side touching the frame edge has no line: snap when the box would reach (almost) the edge
    edges_ok = []
    box = [float(l), float(t), float(r), float(b)]
    for k, (val, strength, lim) in enumerate(((l, ls, 0), (t, ts, 0), (r, rs, W), (b, bs, H))):
        ok = strength > 6 * base / 2
        if not ok:
            # typical cam proportions around the face
            default = (cx - 2.2 * fw, cy - 1.6 * fw, cx + 2.2 * fw, cy + 1.9 * fw)[k]
            near_edge = abs(default - lim) < 0.6 * fw
            box[k] = float(lim) if near_edge else default
        edges_ok.append(ok)
    box = [max(0.0, box[0]), max(0.0, box[1]), min(float(W), box[2]), min(float(H), box[3])]
    how = "found overlay borders" if sum(edges_ok) >= 3 else (
        "partly found borders" if sum(edges_ok) >= 1 else "estimated from face")
    return box, how


def detect(video: str, seek: float, dur: float) -> dict:
    """Layout for one clip. All boxes are fractions [x0, y0, x1, y1] of the source frame."""
    frames = sample_frames(video, seek, dur)
    if len(frames) == 0:
        return {"kind": "game", "reason": "no frames"}
    H, W = frames.shape[1:3]
    top, bot = letterbox(frames)
    face = face_track(frames)
    out = {"letterbox": [round(top, 4), round(bot, 4)], "game": [0.0, round(top, 4), 1.0, round(bot, 4)]}
    if face is None:
        return {**out, "kind": "game", "reason": "no steady face: gameplay only"}
    rel_w = face["w"] / W
    out["face"] = [round(face["cx"] / W, 4), round(face["cy"] / H, 4), round(rel_w, 4)]
    if rel_w >= 0.09:
        return {**out, "kind": "face", "reason": f"large face ({rel_w:.0%} of width): just chatting / full cam"}
    box, how = cam_box(frames, face, (top, bot))
    cam = [round(box[0] / W, 4), round(box[1] / H, 4), round(box[2] / W, 4), round(box[3] / H, 4)]
    area = (cam[2] - cam[0]) * (cam[3] - cam[1])
    if area > 0.45:
        return {**out, "kind": "face", "cam": cam, "reason": "webcam covers most of the frame"}
    return {**out, "kind": "split", "cam": cam, "reason": f"webcam overlay ({how})"}


def debug_image(video: str, seek: float, dur: float, res: dict, path: Path) -> None:
    """Middle frame with the detected boxes drawn on it (for the UI / checking)."""
    f = sample_frames(video, seek + dur / 2, 1.0, n=1)[0].copy()
    H, W = f.shape[:2]

    def rect(b, col):
        cv2.rectangle(f, (int(b[0] * W), int(b[1] * H)), (int(b[2] * W), int(b[3] * H)), col, 3)
    if res.get("game"):
        rect(res["game"], (0, 200, 0))
    if res.get("cam"):
        rect(res["cam"], (0, 140, 255))
    if res.get("face"):
        cx, cy, fw = res["face"]
        cv2.circle(f, (int(cx * W), int(cy * H)), int(fw * W / 2), (255, 0, 255), 2)
    cv2.putText(f, res["kind"], (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.imwrite(str(path), f)


def face_path(video: str, seek: float, dur: float, fps: float = 2.0, dead_zone: float = 0.06,
              ease: float = 0.35) -> list[list[float]]:
    """Horizontal face position over time for the "face" layout, as [[t, x_fraction], ...] at 10 Hz.
    Virtual camera: it stays put while the face moves inside a dead zone, then glides (no jitter)."""
    n = max(2, int(dur * fps))
    frames = sample_frames(video, seek, dur, n=n, w=640, h=360)
    if len(frames) == 0:
        return []
    W = frames.shape[2]
    track = face_track(frames)
    ref = track["cx"] / W if track else 0.5
    xs = []
    for f in frames:
        dets = [((x + w / 2) / W, w) for (x, y, w, h, s) in faces(f, 0.6)]
        if dets:   # the face closest to where the streamer usually is (ignores other people briefly in frame)
            fx, _ = min(dets, key=lambda d: abs(d[0] - ref) - 0.2 * d[1] / W)
            xs.append(fx if abs(fx - ref) < 0.35 else None)
        else:
            xs.append(None)
    known = [i for i, v in enumerate(xs) if v is not None]
    if not known:
        return [[0.0, ref]]
    filled = np.interp(np.arange(len(xs)), known, [xs[i] for i in known])
    t_s = (np.arange(len(xs)) + 0.5) * dur / len(xs)
    out = []
    cam = float(filled[0])
    step = 0.1
    for t in np.arange(0, dur, step):
        target = float(np.interp(t, t_s, filled))
        if abs(target - cam) > dead_zone:
            cam += (target - cam) * ease * (step / 0.1) * 0.5
        out.append([round(float(t), 2), round(cam, 4)])
    # drop points where the camera didn't move (smaller command file)
    slim = [out[0]] + [p for a, p in zip(out, out[1:]) if abs(p[1] - a[1]) > 0.0005]
    return slim


def save_frame(video: str, seek: float, path: Path, width: int = 960) -> None:
    """A clean source frame (no drawings) for the crop editor."""
    f = sample_frames(video, seek, 1.0, n=1, w=width, h=int(width * 9 / 16))[0]
    cv2.imwrite(str(path), f, [cv2.IMWRITE_JPEG_QUALITY, 85])
