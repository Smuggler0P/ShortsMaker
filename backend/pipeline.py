"""Turn selected StreamClipper clips into finished Shorts.

Per clip:  download window -> layout -> captions -> render -> cover + texts -> delete download
  * The next clip downloads while the current one renders (download-ahead of 1).
  * Detected layout + transcript are kept in the clip's meta.json, so a re-render after an edit
    (hook text, layout, crop, trim) skips captioning / detection; only the window is fetched again.
  * Per-channel layout (data/layouts/<channel_id>.json, saved from the crop editor) is used
    instead of detection when present.
Output: output/<video_id>/<clip_key>/{short.mp4, cover.jpg, frame.jpg, meta.json, youtube.txt, instagram.txt}
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import captions
import layout as layout_mod
import meta as meta_mod
import render as render_mod
import writer
from fetch import fetch_clip
from tools import DATA, OUTPUT, WORK

LAYOUT_DIR = DATA / "layouts"
_SAFE = re.compile(r"^[A-Za-z0-9_-]{3,64}$")


def clip_key(clip: dict) -> str:
    r = clip.get("rank")
    s = int(clip["start"])
    return f"{('r%02d_' % r) if r else ''}{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s"


def out_dir(video_id: str, key: str) -> Path:
    if not _SAFE.match(video_id) or not re.match(r"^[A-Za-z0-9_]+$", key):
        raise ValueError("bad id")
    return OUTPUT / video_id / key


def channel_layout(channel_id: str | None) -> dict | None:
    if not channel_id or not _SAFE.match(channel_id):
        return None
    p = LAYOUT_DIR / f"{channel_id}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_channel_layout(channel_id: str, det: dict, layout: str) -> None:
    if not _SAFE.match(channel_id or ""):
        raise ValueError("bad channel id")
    LAYOUT_DIR.mkdir(parents=True, exist_ok=True)
    keep = {k: det[k] for k in ("kind", "cam", "game", "letterbox") if det.get(k) is not None}
    (LAYOUT_DIR / f"{channel_id}.json").write_text(json.dumps({**keep, "layout": layout, "saved": int(time.time())},
                                                              indent=1), encoding="utf-8")


def load_meta(video_id: str, key: str) -> dict | None:
    p = out_dir(video_id, key) / "meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _write_texts(d: Path, m: dict) -> None:
    t = m["texts"]
    (d / "youtube.txt").write_text(f"{t['yt_title']}\n\n{t['yt_description']}\n", encoding="utf-8")
    (d / "instagram.txt").write_text(t["ig_caption"] + "\n", encoding="utf-8")
    (d / "meta.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")


def make_short(video: dict, clip: dict, opts: dict, log, prefetched: Future | None = None) -> dict:
    """video: {id, title, channel, channel_id?, webpage_url}; clip: StreamClipper clip (+ overrides)."""
    vid = video["id"]
    key = clip.get("key") or clip_key(clip)
    d = out_dir(vid, key)
    d.mkdir(parents=True, exist_ok=True)
    prev = load_meta(vid, key) or {}
    s, e = float(clip["start"]), float(clip["end"])
    work = WORK / f"{vid}_{key}"
    t_all = time.time()
    timings = {}
    try:
        # 1. download the window
        t = time.time()
        src = prefetched.result() if prefetched else fetch_clip(video["url"], s, e, work, log=log)
        timings["download"] = round(time.time() - t, 1)
        info = src.get("info") or {}
        channel_id = video.get("channel_id") or info.get("channel_id")
        seek = s - src["video_t0"]
        scan_f = None
        if opts.get("safety", True):       # runs in the background while layout/captions are worked out
            scan_f = _SCAN.submit(_safety_scan, os.path.abspath(src["video"]), seek, e - s,
                                  int(src["width"]), int(src["height"]))

        # 2. layout: manual (this clip) > saved for the channel > detected
        t = time.time()
        det = None
        how = "detected"
        if clip.get("det"):
            det, how = clip["det"], "edited"
        elif prev.get("det") and abs(prev.get("start", -1) - s) < 0.01 and abs(prev.get("end", -1) - e) < 0.01:
            det, how = prev["det"], prev.get("layout_source", "detected")
        elif opts.get("use_channel_layout", True) and channel_layout(channel_id):
            det, how = dict(channel_layout(channel_id)), "saved for channel"
        if det is None:
            log("Finding the webcam and game...")
            det = layout_mod.detect(src["video"], seek, e - s)
        lay = clip.get("layout") or (opts.get("layout") if opts.get("layout") not in (None, "auto") else None) \
            or (det.get("layout") if how == "saved for channel" else None) or render_mod.default_layout(det)
        if lay == "face" and not det.get("face_path"):
            det["face_path"] = layout_mod.face_path(src["video"], seek, e - s)
        if not det.get("frame_saved"):
            layout_mod.save_frame(src["video"], seek + (e - s) / 2, d / "frame.jpg")
        timings["layout"] = round(time.time() - t, 1)

        # 3. captions (cached per clip window + caption mode)
        t = time.time()
        mode = opts.get("caption_mode", "auto")
        tr = prev.get("transcript")
        same_window = abs(prev.get("start", -1) - s) < 0.01 and abs(prev.get("end", -1) - e) < 0.01
        if not (tr and same_window and prev.get("caption_mode") == mode):
            if opts.get("captions", True) or opts.get("hook", True):
                log("Writing captions...")
                audio_path = src.get("audio") or src["video"]
                pcm = captions.load_audio(audio_path, s - src["audio_t0"], e - s)
                tr = captions.transcribe(pcm, mode, hint_lang=info.get("language") or video.get("language"))
            else:
                tr = {"words": [], "segments": [], "mode": mode, "lang": None, "text": ""}
        if clip.get("captions_edit") is not None:     # lines fixed by hand in the UI
            segs = [{"s": float(x["s"]), "e": float(x["e"]), "text": str(x.get("text", ""))[:300]}
                    for x in clip["captions_edit"] if float(x["e"]) > float(x["s"])]
            tr = {**tr, "segments": segs, "words": captions.words_from_segments(segs), "edited": True,
                  "text": " ".join(x["text"] for x in segs)}
        timings["captions"] = round(time.time() - t, 1)

        # 4. texts: built from the moment (comments, chat, speech), unlike hooks/titles already used on the channel
        hist_key = channel_id or video.get("channel")
        clip_ref = f"{video['id']}/{key}"
        spicy = bool(opts.get("spicy"))
        used = meta_mod.history(hist_key, exclude=clip_ref)
        prev_writer = str((prev.get("texts") or {}).get("writer", ""))
        if prev.get("texts") and same_window and prev_writer.startswith("gemini") \
                and bool((prev.get("texts") or {}).get("spicy")) == spicy:
            # re-render of a Short Gemini already wrote: keep its texts (no new call, the hook stays put)
            texts = {**prev["texts"], "hook_options": prev.get("hook_options") or [prev.get("hook")],
                     "hook": prev.get("hook") or (prev.get("hook_options") or [""])[0]}
        else:
            texts = meta_mod.build(clip, video, tr, spicy=spicy, used=used)
            ai = writer.write(clip, video, tr, spicy, used) if opts.get("ai", True) else None
            if ai:
                log(f"Texts written by Gemini ({ai['model']})")
                texts = writer.merge(texts, ai, video, clip)
            else:
                texts["writer"] = "templates"
        if prev.get("texts") and same_window:          # keep the user's edits
            texts.update({k: v for k, v in prev["texts"].items() if k in ("yt_title", "yt_description", "ig_caption")})
        if prev.get("hook_pending") and same_window:   # options picked with "New hooks" stay as they were
            texts["hook_options"] = prev.get("hook_options") or texts["hook_options"]
        # a hook the user typed is kept; an automatic one is regenerated (templates improve)
        hook = clip.get("hook")
        hook_edited = bool(prev.get("hook_edited"))
        if hook is None:
            hook = prev["hook"] if hook_edited and prev.get("hook") is not None else texts["hook"]
        elif hook != prev.get("hook"):
            hook_edited = True
        elif not hook_edited and hook != prev.get("hook_pending"):
            hook = texts["hook"]
        if not opts.get("hook", True):
            hook = ""

        # 5. render
        t = time.time()
        pos = render_mod.text_positions(lay, det, int(src["width"]), int(src["height"]), opts)
        hook_png = None
        if hook and captions.has_emoji(hook):   # libass can't place emoji: draw this hook as an image
            (work / "render").mkdir(parents=True, exist_ok=True)
            hp = work / "render" / "hook.png"
            hw, hh = captions.render_hook_png(hook, hp, captions.EMOTION_COLORS.get(clip.get("dominant"), "FFE600"))
            hs = float(opts.get("hook_secs", 3.5))
            hook_png = {"path": str(hp), "w": hw, "h": hh, "y": int(pos["hook_y"]),
                        "secs": (e - s) if hs <= 0 else min(hs, e - s)}
        ass = captions.build_ass(tr["words"] if opts.get("captions", True) else [], e - s, {
            "caption_y": pos["caption_y"], "hook_y": pos["hook_y"], "hook": "" if hook_png else hook,
            "hook_secs": float(opts.get("hook_secs", 3.5)), "emotion": clip.get("dominant"),
            "font_size": int(opts.get("caption_size", 112)), "max_words": int(opts.get("max_words", 3))})
        short = d / "short.mp4"
        safety_info = {"enabled": False}
        ropts = dict(opts)
        if hook_png:
            ropts["_hook_png"] = hook_png
        # boxes the user drew on the Short (stream seconds, so a trim keeps them on the same moment)
        manual = clip.get("manual_blur")
        if manual is None:
            manual = prev.get("manual_blur") or []
        rel = [{"t0": round(max(0.0, b["t0"] - s), 2), "t1": round(min(e, b["t1"]) - s, 2), "box": b["box"]}
               for b in manual if b["t1"] > s and b["t0"] < e]
        if rel:
            ropts["_manual_blur"] = rel
        if scan_f is not None:
            try:
                log("Waiting for the safety scan (nudity)...")
                ts = time.time()
                sc = scan_f.result()
                import safety
                events = sc["events"]
                if det.get("kind") == "split":         # never let a game blur spill onto the webcam (or back)
                    events = safety.clip_to_regions(events, [det.get("cam"), det.get("game")])
                ropts["_blur"] = events
                timings["safety_wait"] = round(time.time() - ts, 1)
                safety_info = {"enabled": True, "frames": sc["frames"], "blurred": events,
                               "suspects": sc.get("suspects") or [], "seconds": sc.get("seconds")}
                log(f"Safety scan: {len(events)} spot(s) blurred" if events else "Safety scan: clean")
            except Exception as ex:      # never block a Short because the scanner failed, but say so
                safety_info = {"enabled": True, "error": str(ex)[:200]}
                log(f"Safety scan failed ({ex}); rendered WITHOUT blur - review before posting")
        r = render_mod.render(src, s, e, lay, det, ass, short, work / "render", ropts, log=log)
        render_mod.cover(short, min(1.2, (e - s) / 2), d / "cover.jpg")
        timings["render"] = round(time.time() - t, 1)
        timings["total"] = round(time.time() - t_all, 1)

        m = {"video": {k: video.get(k) for k in ("id", "title", "channel", "url")}, "channel_id": channel_id,
             "key": key, "rank": clip.get("rank"), "start": s, "end": e, "duration": round(e - s, 2),
             "orig_start": clip.get("orig_start", prev.get("orig_start", s)),
             "orig_end": clip.get("orig_end", prev.get("orig_end", e)),
             "emotion": clip.get("dominant"), "score": clip.get("score"), "cause": clip.get("cause"),
             "layout": r["layout"], "layout_source": how, "det": {**det, "frame_saved": True},
             "hook": hook, "hook_edited": hook_edited, "hook_options": texts.get("hook_options"), "texts": texts,
             "hook_pending": hook if hook and hook == prev.get("hook_pending") else None,
             "caption_mode": mode, "captions_used": tr.get("mode"), "transcript": tr, "encoder": r["encoder"],
             "source": {k: src.get(k) for k in ("width", "height", "fps", "method", "seconds", "bytes")},
             "safety": safety_info, "manual_blur": manual, "timings": timings, "rendered": int(time.time()), "opts": opts, "posts": prev.get("posts") or {},
             "size_mb": round(short.stat().st_size / 1e6, 1)}
        _write_texts(d, m)
        meta_mod.remember(hist_key, clip_ref, hook, texts.get("yt_title"))   # later Shorts avoid repeating these
        return m
    finally:
        shutil.rmtree(work, ignore_errors=True)     # the downloaded video never stays on disk


# --------------------------------------------------------------------------- #
# jobs (one at a time: rendering + Whisper already use the whole machine)
# --------------------------------------------------------------------------- #
JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()
_QUEUE_LOCK = threading.Lock()
_DL = ThreadPoolExecutor(1)
_SCAN = ThreadPoolExecutor(1)


def _safety_scan(video, seek, dur, w, h):
    import safety
    return safety.scan(video, seek, dur, w, h)


def _set(jid: str, **kw):
    with _LOCK:
        JOBS[jid].update(kw)


def _clip_state(jid: str, i: int, **kw):
    with _LOCK:
        JOBS[jid]["clips"][i].update(kw)


def start_job(video: dict, clips: list[dict], opts: dict) -> str:
    jid = f"{video['id']}_{int(time.time() * 1000) % 10_000_000}"
    with _LOCK:
        JOBS[jid] = {"id": jid, "video": video, "status": "queued", "started": time.time(), "opts": opts,
                     "clips": [{"key": c.get("key") or clip_key(c), "rank": c.get("rank"), "start": c["start"],
                                "end": c["end"], "status": "waiting", "message": ""} for c in clips]}
    threading.Thread(target=_run, args=(jid, video, clips, opts), daemon=True).start()
    return jid


def _run(jid: str, video: dict, clips: list[dict], opts: dict):
    with _QUEUE_LOCK:                                # jobs run one after another
        _set(jid, status="running")
        futures: dict[int, Future] = {}

        def prefetch(i):
            if i < len(clips) and i not in futures:
                c = clips[i]
                key = c.get("key") or clip_key(c)
                futures[i] = _DL.submit(fetch_clip, video["url"], float(c["start"]), float(c["end"]),
                                        WORK / f"{video['id']}_{key}")
        prefetch(0)
        posted = 0                                    # Shorts of this batch already given a posting slot
        for i, c in enumerate(clips):
            prefetch(i + 1)
            _clip_state(jid, i, status="working", message="Downloading...")

            def log(msg, i=i):
                _clip_state(jid, i, message=msg)
            try:
                m = make_short(video, c, opts, log, prefetched=futures[i])
                _clip_state(jid, i, status="done", message=f"Done in {m['timings']['total']}s", meta=m)
                ap = opts.get("auto_post") or {}
                at_batch = None
                if ap.get("youtube") or ap.get("instagram"):
                    at_batch = post_time(ap, m["key"], posted)
                    posted += 1
                for platform in ("youtube", "instagram"):
                    if ap.get(platform):
                        try:
                            import publish
                            at = at_batch if at_batch is not None else \
                                publish.next_slots(1, float(ap.get("every_hours", 0)), platform=platform)[0]
                            publish.enqueue(video["id"], m["key"], platform, at,
                                            {"privacy": ap.get("privacy", "public"), "category": ap.get("category", "gaming")})
                            record_post(video["id"], m["key"], platform, {"status": "queued", "at_planned": int(at)})
                        except Exception as exc:
                            _clip_state(jid, i, message=f"Done; auto-post to {platform} skipped: {exc}")
            except Exception as exc:
                traceback.print_exc()
                _clip_state(jid, i, status="error", message=str(exc)[:400])
        _set(jid, status="done", finished=time.time())


def post_time(ap: dict, key: str, n: int) -> float | None:
    """When this batch's n-th Short (0-based) is posted. A custom time for this Short wins; then
    start + n x every (start in the past -> now). None = no start given: after what's already queued."""
    custom = (ap.get("times") or {}).get(key)
    if custom:
        return max(time.time(), float(custom))
    if ap.get("start"):
        return max(time.time(), float(ap["start"]) + n * float(ap.get("every_hours") or 0) * 3600)
    return None


def list_outputs(video_id: str) -> list[dict]:
    base = OUTPUT / video_id
    if not _SAFE.match(video_id) or not base.exists():
        return []
    out = []
    for d in sorted(base.iterdir()):
        p = d / "meta.json"
        if p.exists() and (d / "short.mp4").exists():
            m = json.loads(p.read_text(encoding="utf-8"))
            tr = m.pop("transcript", None) or {}
            m["captions"] = {"segments": tr.get("segments") or [], "edited": bool(tr.get("edited"))}
            out.append(m)
    out.sort(key=lambda m: (m.get("rank") or 999, m["start"]))
    return out


_meta_lock = threading.Lock()


def record_post(video_id: str, key: str, platform: str, info: dict) -> None:
    """Remember where a Short was posted (meta.json "posts"), shown on its card."""
    with _meta_lock:
        m = load_meta(video_id, key)
        if not m:
            return
        m.setdefault("posts", {})[platform] = info
        _write_texts(out_dir(video_id, key), m)


def rewrite_texts(video: dict, clip: dict, video_id: str, key: str, spicy: bool, fresh: bool) -> dict:
    """New hook options + titles for a finished Short (no re-render). fresh=True avoids the current ones too.
    The hook burned into the video changes only after a re-render; a hook the user typed is not replaced."""
    with _meta_lock:
        m = load_meta(video_id, key)
        if not m:
            raise FileNotFoundError
        hist_key = m.get("channel_id") or video.get("channel")
        clip_ref = f"{video_id}/{key}"
        used = meta_mod.history(hist_key, exclude=clip_ref)
        if fresh:
            used += [m.get("hook") or ""] + list(m.get("hook_options") or []) + [(m.get("texts") or {}).get("yt_title", "")]
        seed = int(time.time() * 1000) % 1_000_000 if fresh else None
        clip = {**clip, "start": m["start"], "end": m["end"]}
        texts = meta_mod.build(clip, video, m.get("transcript"), seed=seed, spicy=spicy, used=used)
        ai = writer.write(clip, video, m.get("transcript"), spicy, used, fresh=fresh) if (m.get("opts") or {}).get("ai", True) else None
        texts = writer.merge(texts, ai, video, clip) if ai else {**texts, "writer": "templates"}
        m["texts"] = {**(m.get("texts") or {}), **{k: texts[k] for k in
                      ("yt_title", "yt_description", "ig_caption", "hashtags", "language", "spicy", "context", "writer")
                      if k in texts}}
        m["hook_options"] = texts["hook_options"]
        if not m.get("hook_edited"):
            m["hook"] = texts["hook"]
        m["opts"] = {**(m.get("opts") or {}), "spicy": bool(spicy)}
        m["hook_pending"] = m["hook"]            # shown on the card until the Short is re-rendered
        _write_texts(out_dir(video_id, key), m)
        meta_mod.remember(hist_key, clip_ref, m["hook"], m["texts"]["yt_title"])
        return m


def update_texts(video_id: str, key: str, texts: dict) -> dict:
    m = load_meta(video_id, key)
    if not m:
        raise FileNotFoundError
    for k in ("yt_title", "yt_description", "ig_caption"):
        if isinstance(texts.get(k), str):
            m["texts"][k] = texts[k][:5000]
    _write_texts(out_dir(video_id, key), m)
    return m


def delete_output(video_id: str, key: str) -> None:
    shutil.rmtree(out_dir(video_id, key), ignore_errors=True)
