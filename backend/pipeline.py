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

import bumpers
import captions
import layout as layout_mod
import meta as meta_mod
import opening
import render as render_mod
import style as style_mod
import writer
from fetch import fetch_clip
from tools import DATA, OUTPUT, WORK

LAYOUT_DIR = DATA / "layouts"
_SAFE = re.compile(r"^[A-Za-z0-9_-]{3,64}$")
TEXT_FIELDS = ("yt_title", "yt_description", "ig_caption")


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


def new_texts(video: dict, clip: dict, transcript: dict | None, spicy: bool, used: list[str], *, use_ai: bool = True,
              channel_id: str | None = None, note: str = "", frames=None, fresh: bool = False, force: bool = False,
              seed: int | None = None, log=lambda m: None) -> dict:
    """Texts for one clip in the channel's style: Gemini, else templates. Records who wrote them ("writer",
    "sources", "hook_sources") and, for templates, why ("writer_note"; "writer_failed" = Gemini was wanted).
    frames: called only if the channel's style allows sending pictures to Gemini."""
    st = style_mod.load(video.get("channel"))
    texts = meta_mod.build(clip, video, transcript, seed=seed, spicy=spicy, used=used)
    ai, report = None, {"failed": False, "reason": "Gemini was not used for this Short"}
    if use_ai:
        found = images = None
        if writer.expected():
            if st["learn"]:
                found = style_mod.research(video.get("channel"), video.get("url"), channel_id, log=log)
            if st["frames"] and frames:
                try:
                    images = frames()
                except Exception as exc:
                    log(f"No frames for Gemini ({str(exc)[:100]})")
            log("Gemini is writing the texts...")
        ai = writer.write(clip, video, transcript, spicy, used, fresh=fresh, style=st, research=found, note=note,
                          images=images, force=force, report=report)
    if ai:
        reason = report.get("reason") or ""
        texts = writer.merge(texts, ai, video, clip, st)
        log(f"Texts written by Gemini ({ai['model']})")
    else:
        texts = {**style_mod.apply_rules(texts, st), "writer": "templates"}
        if report.get("failed"):
            log(f"Gemini failed ({report['reason']}); texts written from templates")
        reason = report.get("reason") or ""
        if use_ai and (style_mod.wants_words(st) or note):
            report["reason"] += ". Your style box and note were not applied (templates can't follow them)"
    texts["writer_failed"] = bool(report.get("failed"))
    texts["writer_reason"] = reason
    texts["writer_note"] = report.get("reason") or ""
    texts["sources"] = {k: texts["writer"] for k in TEXT_FIELDS}
    texts["weak"] = meta_mod.weak_title(texts.get("yt_title", ""), used)
    return texts


def _frames(video_path: str, seek: float, duration: float, cause: float | None, w: int = 640, h: int = 360) -> list[bytes]:
    """Up to 3 small stills around the key moment (cause: seconds into the clip), as JPEG bytes."""
    import cv2
    at = cause if cause is not None else duration / 2
    out = []
    for t in sorted({round(max(0.0, min(duration - 1.0, x)), 1) for x in (at - 3, at + 0.5, at + 5)}):
        frame = layout_mod.sample_frames(video_path, seek + t, 1.0, n=1, w=w, h=h)[0]
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            out.append(jpg.tobytes())
    return out


def make_short(video: dict, clip: dict, opts: dict, log, prefetched: Future | None = None) -> dict:
    """video: {id, title, channel, channel_id?, webpage_url}; clip: StreamClipper clip (+ overrides)."""
    vid = video["id"]
    key = clip.get("key") or clip_key(clip)
    d = out_dir(vid, key)
    d.mkdir(parents=True, exist_ok=True)
    prev = load_meta(vid, key) or {}
    s, e = float(clip["start"]), float(clip["end"])
    # a new Short starts close to the key moment; a re-render keeps the times it was given
    if not clip.get("key") and opts.get("tight_start", True) and clip.get("cause") is not None:
        full_s, full_e = s, e
        s, e = opening.tight_window(s, e, float(clip["cause"]), float(opts.get("max_len", 30)))
        clip = {**clip, "start": s, "end": e, "orig_start": full_s, "orig_end": full_e}
    work = WORK / f"{vid}_{key}"
    t_all = time.time()
    timings = {}
    try:
        # 1. download the window
        t = time.time()
        src = prefetched.result() if prefetched else fetch_clip(video["url"], s, e, work, log=log)
        timings["download"] = round(time.time() - t, 1)
        # optional intro / outro, each on its own (checked before the slow steps)
        intro, outro = bumpers.path_of(opts.get("intro")), bumpers.path_of(opts.get("outro"))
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
        note = str(clip.get("note", prev.get("note", "")) or "")
        used = meta_mod.history(hist_key, exclude=clip_ref)
        old = prev.get("texts") or {}
        if old and same_window and bool(old.get("spicy")) == spicy:
            # re-render of the same moment: keep its texts (no new Gemini call, the hook stays put)
            texts = {**old, "hook_options": prev.get("hook_options") or [prev.get("hook")],
                     "hook": prev.get("hook") or (prev.get("hook_options") or [""])[0]}
        else:
            def frames():
                blurs = clip.get("manual_blur") or prev.get("manual_blur")
                if scan_f is not None:             # never send a picture that needs blurring
                    blurs = blurs or scan_f.result()["events"]
                if scan_f is None or blurs:
                    log("Frames not sent to Gemini (only sent when the safety scan finds nothing to blur)")
                    return None
                cause = float(clip["cause"]) - s if clip.get("cause") is not None else None
                return _frames(src["video"], seek, e - s, cause)
            texts = new_texts(video, clip, tr, spicy, used, use_ai=opts.get("ai", True), channel_id=channel_id,
                              note=note, frames=frames, log=log)
            if old and same_window:          # keep the user's edits
                had = old.get("sources")
                for k in TEXT_FIELDS:
                    if k in old and (had is None or had.get(k) == "you"):
                        texts[k] = old[k]
                        texts["sources"][k] = (had or {}).get(k) or old.get("writer", "templates")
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
            hook_png = {"path": str(hp), "w": hw, "h": hh, "y": int(pos["hook_y"])}
        cause = float(clip["cause"]) - s if clip.get("cause") is not None else None
        teaser = opening.teaser_window(cause, e - s, tr.get("words")) if opts.get("teaser", True) else None
        lead = teaser[1] - teaser[0] if teaser else 0.0       # the clip starts this late in the finished Short
        out_len = e - s + lead
        hs = float(opts.get("hook_secs", 3.5))
        if hs > 0:
            hs += lead                                        # the hook stays up through the teaser and after
        if hook_png:
            hook_png["secs"] = out_len if hs <= 0 else min(hs, out_len)
        words = opening.shift_words(tr["words"], teaser) if opts.get("captions", True) else []
        ass = captions.build_ass(words, out_len, {
            "caption_y": pos["caption_y"], "hook_y": pos["hook_y"], "hook": "" if hook_png else hook,
            "hook_secs": hs, "emotion": clip.get("dominant"),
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
        if teaser:
            ropts["_teaser"] = teaser
        body = short
        if intro or outro:      # render the Short aside first; it is encoded once more when joined, so start sharper
            body = work / "render" / "body.mp4"
            ropts["quality"] = min(int(opts.get("quality", 21)), 18)
        r = render_mod.render(src, s, e, lay, det, ass, body, work / "render", ropts, log=log)
        render_mod.cover(body, min(1.2, out_len / 2), d / "cover.jpg")    # the cover is from the Short itself
        ends = {"intro_secs": 0.0, "outro_secs": 0.0}
        if intro or outro:
            log("Adding intro / outro...")
            ends = bumpers.join(body, out_len, intro, outro, short, fps=int(opts.get("fps", 30)),
                                quality=int(opts.get("quality", 21)), log=log)
        timings["render"] = round(time.time() - t, 1)
        timings["total"] = round(time.time() - t_all, 1)

        m = {"video": {k: video.get(k) for k in ("id", "title", "channel", "url")}, "channel_id": channel_id,
             "ig_audio": opts.get("ig_audio"),                      # a new Short: the song chosen for the batch
             "key": key, "rank": clip.get("rank"), "start": s, "end": e,
             "duration": round(out_len + ends["intro_secs"] + ends["outro_secs"], 2), **ends,
             "lead": round(lead, 2), "teaser_at": teaser[0] if teaser else None,
             "orig_start": clip.get("orig_start", prev.get("orig_start", s)),
             "orig_end": clip.get("orig_end", prev.get("orig_end", e)),
             "emotion": clip.get("dominant"), "score": clip.get("score"), "cause": clip.get("cause"),
             "layout": r["layout"], "layout_source": how, "det": {**det, "frame_saved": True},
             "hook": hook, "hook_edited": hook_edited, "hook_options": texts.get("hook_options"), "texts": texts,
             "hook_pending": hook if hook and hook == prev.get("hook_pending") else None,
             "caption_mode": mode, "captions_used": tr.get("mode"), "transcript": tr, "encoder": r["encoder"],
             "source": {k: src.get(k) for k in ("width", "height", "fps", "method", "seconds", "bytes")},
             "safety": safety_info, "manual_blur": manual, "note": note, "held": prev.get("held"), "timings": timings, "rendered": int(time.time()), "opts": opts, "posts": prev.get("posts") or {},
             "size_mb": round(short.stat().st_size / 1e6, 1)}
        with _meta_lock:
            if clip.get("key"):          # a re-render keeps the Short's own song, even one changed while rendering
                m["ig_audio"] = (load_meta(vid, key) or {}).get("ig_audio")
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
                platforms = [p for p in ("youtube", "instagram") if ap.get(p)]
                if platforms:
                    plan = {"platforms": platforms, "at": at_batch, "every_hours": float(ap.get("every_hours", 0)),
                            "privacy": ap.get("privacy", "public"), "category": ap.get("category", "gaming")}
                    why = hold_reason(m["texts"])
                    if why:                                    # the user decides: post these texts or not
                        hold_post(video["id"], m["key"], {**plan, "reason": why})
                        _clip_state(jid, i, message=f"Done; waits for your Yes / No before posting. {why}")
                    else:
                        errors = queue_posts(video["id"], m["key"], plan)
                        if errors:
                            _clip_state(jid, i, message="Done; auto-post skipped: " + "; ".join(errors))
            except Exception as exc:
                traceback.print_exc()
                _clip_state(jid, i, status="error", message=str(exc)[:400])
        _set(jid, status="done", finished=time.time())


def hold_reason(texts: dict) -> str:
    """Why an auto-post must wait for the user ("" = it may go)."""
    if texts.get("writer_failed"):
        return "Gemini failed: " + (texts.get("writer_note") or "no answer")
    return texts.get("weak") or ""


def queue_posts(video_id: str, key: str, plan: dict) -> list[str]:
    """Put one Short in the posting queue for every platform of the plan. Returns what couldn't be queued."""
    import publish
    errors = []
    for platform in plan["platforms"]:
        try:
            at = plan.get("at")
            if at is None:
                at = publish.next_slots(1, float(plan.get("every_hours", 0)), platform=platform)[0]
            it = publish.enqueue(video_id, key, platform, at,
                                 {"privacy": plan.get("privacy", "public"), "category": plan.get("category", "gaming")})
            record_post(video_id, key, platform, {"status": "queued", "at_planned": int(it["at"])})
        except Exception as exc:
            errors.append(f"{platform}: {exc}")
    return errors


def hold_post(video_id: str, key: str, plan: dict) -> None:
    """Don't post yet: keep the plan on the Short until the user answers."""
    with _meta_lock:
        m = load_meta(video_id, key)
        if not m:
            return
        m["held"] = plan
        for platform in plan["platforms"]:
            m.setdefault("posts", {})[platform] = {"status": "held"}
        _write_texts(out_dir(video_id, key), m)


def release_hold(video_id: str, key: str, platforms: list[str] | None = None) -> dict | None:
    """Take the waiting plan (or some of its platforms) off a Short. Returns what was taken, or None."""
    with _meta_lock:
        m = load_meta(video_id, key)
        plan = (m or {}).get("held")
        if not plan:
            return None
        taken = [p for p in plan["platforms"] if platforms is None or p in platforms]
        left = [p for p in plan["platforms"] if p not in taken]
        m["held"] = {**plan, "platforms": left} if left else None
        for p in taken:
            if (m.get("posts") or {}).get(p, {}).get("status") == "held":
                m["posts"][p] = {"status": "not posted"}
        _write_texts(out_dir(video_id, key), m)
        return {**plan, "platforms": taken} if taken else None


def answer_hold(video_id: str, key: str, post: bool) -> list[str]:
    """The user's Yes / No for a held Short. A planned time that has passed becomes the next free slot."""
    plan = release_hold(video_id, key)
    if not plan:
        raise FileNotFoundError
    if not post:
        return []
    if plan.get("at") and plan["at"] < time.time():
        plan["at"] = None
    return queue_posts(video_id, key, plan)


def held_outputs() -> list[dict]:
    out = []
    for p in sorted(OUTPUT.glob("*/*/meta.json")):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if m.get("held") and (p.parent / "short.mp4").exists():
            out.append({"video_id": p.parent.parent.name, "key": p.parent.name, "held": m["held"],
                        "channel": (m.get("video") or {}).get("channel"), "hook": m.get("hook"),
                        "yt_title": (m.get("texts") or {}).get("yt_title"), "rendered": m.get("rendered")})
    return out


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


def rewrite_texts(video: dict, clip: dict, video_id: str, key: str, spicy: bool, fresh: bool,
                  note: str | None = None, force: bool = False) -> dict:
    """New hook options + titles for a finished Short (no re-render). fresh=True avoids the current ones too.
    The hook burned into the video changes only after a re-render; a hook the user typed is not replaced.
    If Gemini fails, texts it wrote earlier are kept (result["kept"] says why), not replaced by templates."""
    m = load_meta(video_id, key)
    if not m:
        raise FileNotFoundError
    d = out_dir(video_id, key)
    note = (m.get("note") or "") if note is None else note.strip()[:300]
    hist_key = m.get("channel_id") or video.get("channel")
    clip_ref = f"{video_id}/{key}"
    used = meta_mod.history(hist_key, exclude=clip_ref)
    if fresh:
        used += [m.get("hook") or ""] + list(m.get("hook_options") or []) + [(m.get("texts") or {}).get("yt_title", "")]
    seed = int(time.time() * 1000) % 1_000_000 if fresh else None
    clip = {**clip, "start": m["start"], "end": m["end"]}
    video = {**video, "url": video.get("url") or (m.get("video") or {}).get("url")}

    def frames():                     # from the finished Short: already blurred where the scan found something
        safe = m.get("safety") or {}
        if not safe.get("enabled") or safe.get("error"):
            return None
        cause = float(m["cause"]) - m["start"] if m.get("cause") is not None else None
        begins = float(m.get("intro_secs") or 0) + float(m.get("lead") or 0)     # where the clip starts in the file
        return _frames(str(d / "short.mp4"), begins, m["end"] - m["start"], cause, w=360, h=640)
    # outside the lock: Gemini can take a while, and posting must be able to update meta.json meanwhile
    texts = new_texts(video, clip, m.get("transcript"), spicy, used, use_ai=(m.get("opts") or {}).get("ai", True),
                      channel_id=m.get("channel_id"), note=note, frames=frames, fresh=fresh, force=force, seed=seed)
    with _meta_lock:
        m = load_meta(video_id, key)
        if not m:
            raise FileNotFoundError
        old = m.get("texts") or {}
        m["note"] = note
        if texts["writer_failed"] and str(old.get("writer", "")).startswith("gemini") and bool(old.get("spicy")) == spicy:
            _write_texts(d, m)
            return {**m, "kept": texts["writer_reason"]}
        current = m.get("hook")
        known = (old.get("hook_sources") or {}).get(current)
        sources = dict(texts.get("hook_sources") or {})
        if m.get("hook_edited") and known:
            sources.setdefault(current, known)
        m["texts"] = {**old, **{k: texts[k] for k in
                      ("yt_title", "yt_description", "ig_caption", "hashtags", "language", "spicy", "context", "writer", "weak",
                       "writer_note", "writer_failed", "sources") if k in texts},
                      "hook_sources": sources, "ai_summary": texts.get("ai_summary", "")}
        m["hook_options"] = texts["hook_options"]
        if not m.get("hook_edited"):
            m["hook"] = texts["hook"]
        m["opts"] = {**(m.get("opts") or {}), "spicy": bool(spicy)}
        m["hook_pending"] = m["hook"]            # shown on the card until the Short is re-rendered
        if m.get("held"):
            m["held"] = {**m["held"], "reason": texts["writer_note"] if texts["writer_failed"] else
                         "Gemini has now written new texts. Re-render first to put the new hook on the video"}
        _write_texts(d, m)
    meta_mod.remember(hist_key, clip_ref, m["hook"], m["texts"]["yt_title"])
    return m


def update_texts(video_id: str, key: str, texts: dict) -> dict:
    with _meta_lock:
        m = load_meta(video_id, key)
        if not m:
            raise FileNotFoundError
        for k in TEXT_FIELDS:
            if isinstance(texts.get(k), str):
                new = texts[k][:5000]
                # browsers send textareas with \n only: compare that way, so an untouched text isn't "edited"
                if new.replace("\r\n", "\n") != str(m["texts"].get(k, "")).replace("\r\n", "\n"):
                    m["texts"][k] = new
                    m["texts"].setdefault("sources", {})[k] = "you"
        _write_texts(out_dir(video_id, key), m)
        return m


def set_audio(video_id: str, key: str, song: dict | None) -> dict:
    """The Instagram song of one Short (None = no song). Used when it is posted: no re-render needed."""
    with _meta_lock:
        m = load_meta(video_id, key)
        if not m:
            raise FileNotFoundError
        m["ig_audio"] = song
        _write_texts(out_dir(video_id, key), m)
        return m


def set_audio_all(video_id: str, song: dict | None) -> list[str]:
    """The same song (or none) for every finished Short of a stream. Returns their keys."""
    keys = [m["key"] for m in list_outputs(video_id)]
    for key in keys:
        set_audio(video_id, key, song)
    return keys


def delete_output(video_id: str, key: str) -> None:
    shutil.rmtree(out_dir(video_id, key), ignore_errors=True)
