"""Safety scan: find nudity in the downloaded clip window and blur exactly those regions, on the source
picture (before the layout), so the blur follows the content into any layout.

Detector: NudeNet (local ONNX model, no network). It is weak on game/CGI genitals (scores ~0.3) but reliable
on bare torsos, so besides direct hits we treat an exposed belly as "maybe nude below" and blur the pelvis
area under it. Face and legs stay visible.

Known limit (tested 2026-11-23): in dark CGI scenes (a shower, a night forest) NudeNet finds nothing at all,
even with the 640 px model and brightening. So we also run NudeNet's frame classifier (safe/unsafe for the
whole picture). It is too noisy to blur by (clean clips score 0.8+ now and then), so it only produces
"suspects": stretches the user should check in the hand-blur editor. Review before posting.
"""
from __future__ import annotations

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from tools import FFMPEG, MODELS

CLASSIFIER = MODELS / "nudenet_classifier_lite.onnx"   # NudeNet v0 release asset, sha256 in README
SUSPECT_MIN = 0.6        # smoothed "unsafe" score that makes a stretch worth checking
SUSPECT_MIN_LEN = 1.0    # seconds

# Always blurred (exposed private parts), at a low threshold because CGI scores low.
DIRECT_LABELS = {"BUTTOCKS_EXPOSED", "FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED",
                 "ANUS_EXPOSED", "MALE_GENITALIA_EXPOSED"}
DIRECT_MIN = 0.22
BELLY_MIN = 0.5          # bare belly => blur from the belly down to below the hips
SCAN_FPS = 2
SCAN_W = 960
WORKERS = 6
MAX_BOXES = 80
MAX_AREA = 0.5           # a "body part" bigger than half the frame is detector noise

_det = None


def _detector():
    global _det
    if _det is None:
        import onnxruntime as ort
        from nudenet import NudeDetector
        d = NudeDetector()
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, (os.cpu_count() or 4) // WORKERS)
        so.inter_op_num_threads = 1
        model = os.path.join(os.path.dirname(__import__("nudenet").__file__), "320n.onnx")
        d.onnx_session = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
        _det = d
    return _det


_cls = None


def _classifier():
    """NudeNet frame classifier (256x256 RGB, 0..1, CHW) -> [unsafe, safe]. None if the model isn't there."""
    global _cls
    if _cls is None:
        if not CLASSIFIER.exists():
            _cls = False
        else:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, (os.cpu_count() or 4) // WORKERS)
            so.inter_op_num_threads = 1
            _cls = ort.InferenceSession(str(CLASSIFIER), so, providers=["CPUExecutionProvider"])
    return _cls or None


def _unsafe(frame: np.ndarray) -> float | None:
    s = _classifier()
    if s is None:
        return None
    import cv2
    x = cv2.resize(frame[:, :, :3], (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return float(s.run(None, {s.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0][0])


def suspects(scores: list[tuple[float, float]]) -> list[dict]:
    """(t, unsafe) samples -> stretches to check by hand: 3-sample median above SUSPECT_MIN for >= 1 s."""
    if not scores:
        return []
    scores = sorted(scores)
    vals = [v for _, v in scores]
    med = [float(np.median(vals[max(0, i - 1): i + 2])) for i in range(len(vals))]
    step = 1.0 / SCAN_FPS
    out, cur = [], None
    for (t, _), m in zip(scores, med):
        if m >= SUSPECT_MIN:
            if cur and t - cur["t1"] <= step * 1.5:
                cur["t1"], cur["peak"] = t, max(cur["peak"], m)
            else:
                cur = {"t0": t, "t1": t, "peak": m}
                out.append(cur)
    return [{"t0": round(max(0.0, c["t0"] - 0.5), 1), "t1": round(c["t1"] + step + 0.5, 1), "score": round(c["peak"], 2)}
            for c in out if c["t1"] + step - c["t0"] >= SUSPECT_MIN_LEN]


def _frames(video: str, t0: float, dur: float, sw: int, sh: int):
    """Yield (t_rel, RGBA frame) at SCAN_FPS, scaled to at most SCAN_W wide. NudeNet takes RGBA arrays
    (it converts RGBA->BGR and then swaps to RGB); feeding BGRA swaps red/blue and hurts skin detection."""
    w = min(SCAN_W, sw) // 2 * 2
    h = int(round(sh * w / sw / 2) * 2)
    p = subprocess.Popen([str(FFMPEG), "-hide_banner", "-loglevel", "error", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
                          "-i", video, "-vf", f"fps={SCAN_FPS},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgba", "-"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n, size = 0, w * h * 4
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield n / SCAN_FPS, np.frombuffer(buf, np.uint8).reshape(h, w, 4).copy()
            n += 1
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


GENITAL_LABELS = {"MALE_GENITALIA_EXPOSED", "FEMALE_GENITALIA_EXPOSED", "ANUS_EXPOSED"}
SUPPORT_LABELS = {"BELLY_EXPOSED", "BUTTOCKS_EXPOSED", "FEMALE_BREAST_EXPOSED", "MALE_BREAST_EXPOSED",
                  "FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED"}
ALONE_MIN = 0.35         # a private-part hit with no other bare skin around must be at least this sure


def _under_face(box, faces) -> bool:
    """Is this 'genital' hit right at/under a face? On a clothed person that's a microphone, a hand or a
    beard (seen: a preacher's stick mic scored 0.54 as MALE_GENITALIA_EXPOSED). With bare skin around it,
    it can be an oral scene, so the caller still blurs it (face included) in that case."""
    x, y, w, h = box
    cx = x + w / 2
    for fx, fy, fw, fh in faces:
        if fx - 0.25 * fw <= cx <= fx + 1.25 * fw and y < fy + fh + 0.8 * fh:
            return True
    return False


def boxes_from_detections(dets, x_off: float = 0.0, y_off: float = 0.0) -> list[tuple]:
    """NudeNet detections -> boxes to blur (x0,y0,x1,y1 px), with context checks against false hits."""
    faces = [d["box"] for d in dets if d["class"].startswith("FACE_") and d["score"] >= 0.4]
    out = []
    for d in dets:
        c, s = d["class"], d["score"]
        x, y, bw, bh = d["box"]
        if c in DIRECT_LABELS and s >= DIRECT_MIN:
            supported = any(o is not d and o["class"] in SUPPORT_LABELS and o["score"] >= 0.3 for o in dets)
            near_face = c in GENITAL_LABELS and _under_face(d["box"], faces)
            if near_face and not supported:
                continue          # clothed person + a mic/hand/beard under the face
            if not supported and s < ALONE_MIN:
                continue
            x0, y0, x1, y1 = x + x_off, y + y_off, x + x_off + bw, y + y_off + bh
            if near_face:         # bare body around AND genitals at a face (oral scene): hide both together
                for fx, fy, fw, fh in faces:
                    if fx - 0.25 * fw <= x + bw / 2 <= fx + 1.25 * fw:
                        x0, y0 = min(x0, fx + x_off), min(y0, fy + y_off)
                        x1, y1 = max(x1, fx + fw + x_off), max(y1, fy + fh + y_off)
            out.append((x0, y0, x1, y1))
            continue
        x, y = x + x_off, y + y_off
        if c == "BELLY_EXPOSED" and s >= BELLY_MIN:
            out.append((x - 0.35 * bw, y, x + 1.35 * bw, y + 2.3 * bh))   # belly + hips/groin under it
    return out


def _hits(det, frame: np.ndarray) -> list[tuple]:
    """Full frame plus left/right halves (the model squeezes input to 320 px, so halves see more detail)."""
    h, w = frame.shape[:2]
    out = []
    for x_off, part in ((0, frame), (0, frame[:, : w // 2 + w // 8]), (w // 2 - w // 8, frame[:, w // 2 - w // 8:])):
        out += boxes_from_detections(det.detect(np.ascontiguousarray(part)), x_off)
        # Same picture with red/blue swapped: on game/CGI skin the model's scores swing a lot with colour
        # (GTA nude torso: 0.39 true colour, 0.75 swapped), so both views are checked and their hits combined.
        out += boxes_from_detections(det.detect(np.ascontiguousarray(part[:, :, [2, 1, 0, 3]])), x_off)
    return [b for b in out if (b[2] - b[0]) * (b[3] - b[1]) <= MAX_AREA * w * h]


def _frame_job(det, frame):
    return _hits(det, frame), _unsafe(frame)


def scan(video: str, t0: float, dur: float, sw: int, sh: int) -> dict:
    """Returns {"events": [{"t0","t1","box":[x,y,w,h] fractions of the source frame}],
    "suspects": [{"t0","t1","score"}] (check by hand), "frames": n, "seconds"}."""
    import time
    started = time.time()
    det = _detector()
    w = min(SCAN_W, sw) // 2 * 2
    h = int(round(sh * w / sw / 2) * 2)
    with ThreadPoolExecutor(WORKERS) as pool:         # onnxruntime releases the GIL: frames run in parallel
        futs = [(t, pool.submit(_frame_job, det, f)) for t, f in _frames(video, t0, dur, sw, sh)]
        res = [(t, fu.result()) for t, fu in futs]
    boxes = [(t, *b) for t, (bs, _) in res for b in bs]
    scores = [(t, u) for t, (_, u) in res if u is not None]
    return {"events": merge(boxes, w, h), "suspects": suspects(scores), "frames": len(res),
            "seconds": round(time.time() - started, 1)}


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def merge(boxes, w: int, h: int, gap: float = 1.1, max_len: float = 3.0, pad: float = 0.15,
          tpad: float = 0.6) -> list[dict]:
    """Link per-frame boxes into events (same place, close in time; gaps up to `gap` s are bridged so one
    missed frame doesn't flash the content), pad them, return fractions."""
    ev = []          # [t_first, t_last, box]
    for t, *b in sorted(boxes):
        b = tuple(b)
        best = None
        for e in ev:
            if t - e[1] > gap or t - e[0] > max_len:
                continue
            u = _union(e[2], b)
            if _area(u) <= 2.2 * max(_area(e[2]), _area(b)):     # same object (moved a little), not a 2nd one
                best = e
                break
        if best:
            best[1], best[2] = t, _union(best[2], b)
        else:
            ev.append([t, t, b])
    out = []
    for t_a, t_b, (x0, y0, x1, y1) in ev:
        bw, bh = x1 - x0, y1 - y0
        x0, x1 = max(0.0, x0 - bw * pad), min(float(w), x1 + bw * pad)
        y0, y1 = max(0.0, y0 - bh * pad), min(float(h), y1 + bh * pad)
        out.append({"t0": round(max(0.0, t_a - tpad), 2), "t1": round(t_b + 1.0 / SCAN_FPS + tpad, 2),
                    "box": [round(x0 / w, 4), round(y0 / h, 4), round((x1 - x0) / w, 4), round((y1 - y0) / h, 4)]})
    out.sort(key=lambda e: e["t0"])
    while len(out) > MAX_BOXES:          # very busy clip: merge the two events closest in time
        i = min(range(len(out) - 1), key=lambda k: out[k + 1]["t0"] - out[k]["t1"])
        a, b = out[i], out[i + 1]
        ua = _union((a["box"][0], a["box"][1], a["box"][0] + a["box"][2], a["box"][1] + a["box"][3]),
                    (b["box"][0], b["box"][1], b["box"][0] + b["box"][2], b["box"][1] + b["box"][3]))
        out[i:i + 2] = [{"t0": a["t0"], "t1": max(a["t1"], b["t1"]),
                         "box": [ua[0], ua[1], round(ua[2] - ua[0], 4), round(ua[3] - ua[1], 4)]}]
    return out


def clip_to_regions(events: list[dict], regions: list, drop_cam: bool = True) -> list[dict]:
    """Keep each blur box inside the screen region (webcam / game, [x0,y0,x1,y1] fractions) that holds its
    centre, so a blur on the game never spills over the streamer's webcam. The smallest region (the webcam,
    usually inside the game picture) is the cam; boxes centred on it are dropped unless drop_cam=False."""
    regions = sorted([r for r in regions if r and len(r) == 4 and r[2] > r[0] and r[3] > r[1]],
                     key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
    cam = regions[0] if regions else None
    out = []
    for e in events:
        x, y, w, h = e["box"]
        cx, cy = x + w / 2, y + h / 2
        x0, y0, x1, y1 = x, y, x + w, y + h
        home = next((r for r in regions if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]), None)
        if drop_cam and home is cam and cam is not None and len(regions) > 1:
            continue          # hits on the streamer's webcam are hands/faces/shirts, not game nudity
        if home is not None:
            x0, y0, x1, y1 = max(x0, home[0]), max(y0, home[1]), min(x1, home[2]), min(y1, home[3])
            if home is not cam and cam is not None and len(regions) > 1:
                # game box: also cut away the part that overlaps the webcam rectangle
                if x0 < cam[2] and x1 > cam[0] and y0 < cam[3] and y1 > cam[1]:
                    # keep the larger remaining side
                    options = [(x0, y0, min(x1, cam[0]), y1), (max(x0, cam[2]), y0, x1, y1),
                               (x0, y0, x1, min(y1, cam[1])), (x0, max(y0, cam[3]), x1, y1)]
                    x0, y0, x1, y1 = max(options, key=_area)
        if x1 - x0 > 0.005 and y1 - y0 > 0.005:
            out.append({**e, "box": [round(x0, 4), round(y0, 4), round(x1 - x0, 4), round(y1 - y0, 4)]})
    return out


def blur_chain(events: list[dict], W: int, H: int, src: str = "0:v", n_out: int = 1,
               fps: float = 30, prefix: str = "s", strength: int = 28) -> tuple[str, list[str]]:
    """ffmpeg filter_complex prefix: one heavily blurred copy of the frame, a black/white mask with a box per
    event (switched on only during its time window) used as its alpha, overlaid on the original. Cost is
    ~constant however many boxes there are. Exposes the result as n_out identical labels. Returns (graph_text, [labels]).
    `prefix` keeps labels unique when two chains share one graph (auto blur on the source, manual on the Short)."""
    p = prefix
    labels = [f"{p}v{i}" for i in range(n_out)]
    if not events:
        return "", []
    draws = []
    for e in events:
        x = max(0, int(e["box"][0] * W)) // 2 * 2
        y = max(0, int(e["box"][1] * H)) // 2 * 2
        w = min(W - x, max(16, int(e["box"][2] * W))) // 2 * 2
        h = min(H - y, max(16, int(e["box"][3] * H))) // 2 * 2
        draws.append(f"drawbox=x={x}:y={y}:w={w}:h={h}:color=white:t=fill:"
                     f"enable='between(t,{e['t0']},{e['t1']})'")
    fps = max(1, round(float(fps or 30)))
    parts = [f"[{src}]format=yuv420p,split=2[{p}o][{p}b]",
             f"[{p}b]scale={max(8, W // strength) // 2 * 2}:{max(8, H // strength) // 2 * 2}:flags=area,"
             f"scale={W}:{H}:flags=bilinear[{p}bl]",
             f"color=c=black:s={W}x{H}:r={fps},format=gray," + ",".join(draws) + f"[{p}mask]",
             f"[{p}bl][{p}mask]alphamerge[{p}ba]",
             f"[{p}o][{p}ba]overlay=shortest=1:format=yuv420:enable='"
             + "+".join(f"between(t,{e['t0']},{e['t1']})" for e in events) + f"'[{p}m]"]
    parts.append(f"[{p}m]split={n_out}" + "".join(f"[{l}]" for l in labels) if n_out > 1
                 else f"[{p}m]null[{labels[0]}]")
    return ";".join(parts), labels
