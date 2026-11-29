"""ShortsMaker API + UI.  Run: run.bat (after setup.bat)  ->  http://127.0.0.1:18410

Input: StreamClipper results (read directly from its data folder, or an exported JSON you import).
Output: output/<video_id>/<clip>/short.mp4 + cover + texts. Posting happens only when the user asks.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

import tools  # noqa: F401  (ffmpeg/deno on PATH)
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import bumpers
import pipeline
import publish
import requests
import style
import writer
from render import LAYOUT_LABELS, LAYOUTS, encoder
from tools import DATA, OUTPUT, ROOT

FRONTEND = ROOT / "frontend"
# StreamClipper's results: by default the StreamClipper folder next to this one (…\StreamClipper\data)
STREAMCLIPPER_DATA = Path(os.environ.get("STREAMCLIPPER_DATA", str(ROOT.parent / "StreamClipper" / "data")))
IMPORTS = DATA / "imports"
_VID = re.compile(r"^[A-Za-z0-9_-]{11}$")
ALLOWED_HOSTS = {"127.0.0.1:18410", "localhost:18410", "127.0.0.1", "localhost", "testserver"}

@asynccontextmanager
async def lifespan(_app):
    # the posting worker: sends queued posts when their time comes
    publish.start_worker(OUTPUT, pipeline.record_post)
    yield


app = FastAPI(title="ShortsMaker", lifespan=lifespan)


@app.middleware("http")
async def local_only(request: Request, call_next):
    """Only this computer's own page may call the API (blocks other websites / DNS rebinding)."""
    if (request.headers.get("host") or "") not in ALLOWED_HOSTS:
        return JSONResponse({"detail": "bad host"}, status_code=403)
    # JSON only (the intro / outro upload: raw bytes). Another website can't send either without a CORS preflight.
    wanted = "application/octet-stream" if request.url.path == "/api/bumpers" else "application/json"
    if request.method in ("POST", "DELETE") and wanted not in (request.headers.get("content-type") or ""):
        return JSONResponse({"detail": "json only" if wanted == "application/json" else "file upload only"},
                            status_code=415)
    return await call_next(request)


# --------------------------------------------------------------------------- #
# sources: StreamClipper results
# --------------------------------------------------------------------------- #
def _load_result(video_id: str) -> dict | None:
    if not _VID.match(video_id):
        return None
    imp = IMPORTS / f"{video_id}.json"
    if imp.exists():
        return json.loads(imp.read_text(encoding="utf-8"))
    d = STREAMCLIPPER_DATA / video_id
    gz, plain = d / "result.json.gz", d / "result.json"
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    if plain.exists():
        return json.loads(plain.read_text(encoding="utf-8"))
    return None


def _video(res: dict) -> dict:
    v = res.get("video") or {}
    vid = v.get("id")
    return {"id": vid, "title": v.get("title"), "channel": v.get("channel"), "channel_id": v.get("channel_id"),
            "url": v.get("webpage_url") or f"https://www.youtube.com/watch?v={vid}", "duration": v.get("duration"),
            "thumbnail": v.get("thumbnail")}


CLIP_KEYS = ("rank", "start", "end", "cause", "start_fmt", "end_fmt", "score", "dominant", "dominant_label",
             "emotions", "sources", "top_chat", "signals")


@app.get("/api/sources")
def sources():
    seen, out = set(), []
    cands = []
    if IMPORTS.exists():
        cands += [(p.stem, "imported", p.stat().st_mtime) for p in IMPORTS.glob("*.json")]
    if STREAMCLIPPER_DATA.exists():
        for d in STREAMCLIPPER_DATA.iterdir():
            for name in ("result.json.gz", "result.json"):
                if (d / name).exists():
                    cands.append((d.name, "StreamClipper", (d / name).stat().st_mtime))
                    break
    for vid, kind, mt in sorted(cands, key=lambda c: -c[2]):
        if vid in seen or not _VID.match(vid):
            continue
        res = _load_result(vid)
        if not res or not res.get("clips"):
            continue
        seen.add(vid)
        out.append({**_video(res), "clips": len(res["clips"]), "from": kind,
                    "made": len(pipeline.list_outputs(vid))})
    return out


@app.get("/api/sources/{video_id}")
def source(video_id: str):
    res = _load_result(video_id)
    if not res:
        raise HTTPException(404, "No StreamClipper result for this video")
    clips = [{k: c.get(k) for k in CLIP_KEYS} | {"key": pipeline.clip_key(c)} for c in res.get("clips") or []]
    return {"video": _video(res), "clips": clips, "outputs": pipeline.list_outputs(video_id)}


class ImportBody(BaseModel):
    result: dict


@app.post("/api/import")
def import_result(body: ImportBody):
    """Import a StreamClipper result JSON (its 'Download JSON' button)."""
    res = body.result
    vid = (res.get("video") or {}).get("id") or ""
    if not _VID.match(vid) or not isinstance(res.get("clips"), list):
        raise HTTPException(400, "That isn't a StreamClipper result (needs video.id and clips)")
    IMPORTS.mkdir(parents=True, exist_ok=True)
    (IMPORTS / f"{vid}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return {"id": vid, "clips": len(res["clips"])}


# --------------------------------------------------------------------------- #
# making Shorts
# --------------------------------------------------------------------------- #
class Options(BaseModel):
    layout: str = "auto"
    captions: bool = True
    caption_mode: str = "auto"         # auto | en | hinglish | native
    caption_size: int = 112
    max_words: int = 3
    hook: bool = True
    hook_secs: float = 3.5             # 0 = whole clip
    fps: int = 30
    use_channel_layout: bool = True
    safety: bool = True                # blur exposed nudity (Instagram/YouTube community guidelines)
    spicy: bool = False                # bolder hooks/titles with spicy emojis (per Short toggle)
    tight_start: bool = True           # new Shorts start close to the key moment
    max_len: float = 30.0              # longest new Short in seconds (with tight_start); 0 = no limit
    teaser: bool = True                # play ~1.5 s of the key moment first
    intro: str = ""                    # file name from data/bumpers shown before the Short; "" = none
    outro: str = ""                    # same, after the Short
    ig_audio: dict | None = None       # Instagram song for new Shorts (publish.clean_audio); None = no song
    # {"youtube": bool, "instagram": bool, "every_hours": float (0.5 = 30 min), "start": unix|None (first post),
    #  "times": {clip_key: unix} (custom time per Short), "privacy": ..., "category": ...}
    auto_post: dict | None = None

    def clean(self) -> dict:
        d = self.model_dump()
        ap = d.get("auto_post") or {}
        now = time.time()

        def when(v):
            try:
                v = float(v)
            except (TypeError, ValueError):
                return None
            return v if now - 300 < v < now + 180 * 86400 else None   # past or > 6 months ahead: ignored

        times = {}
        for k, v in (ap.get("times") or {}).items():
            if isinstance(k, str) and re.fullmatch(r"[A-Za-z0-9_]{1,40}", k) and when(v):
                times[k] = when(v)
        d["auto_post"] = {"youtube": bool(ap.get("youtube")), "instagram": bool(ap.get("instagram")),
                          "every_hours": max(0.0, min(72.0, float(ap.get("every_hours") or 0))),
                          "start": when(ap.get("start")), "times": times,
                          "privacy": ap.get("privacy") if ap.get("privacy") in ("public", "unlisted", "private") else "public",
                          "category": ap.get("category") if ap.get("category") in publish.YT_CATEGORIES else "gaming"} \
            if (ap.get("youtube") or ap.get("instagram")) else None
        d["layout"] = d["layout"] if d["layout"] in LAYOUTS else "auto"
        d["caption_mode"] = d["caption_mode"] if d["caption_mode"] in ("auto", "en", "hinglish", "native") else "auto"
        d["fps"] = 60 if d["fps"] == 60 else 30
        d["caption_size"] = max(60, min(180, d["caption_size"]))
        d["max_words"] = max(1, min(6, d["max_words"]))
        d["hook_secs"] = max(0.0, min(60.0, d["hook_secs"]))
        d["max_len"] = max(0.0, min(180.0, d["max_len"]))
        d["intro"], d["outro"] = bumpers.valid_name(d["intro"]), bumpers.valid_name(d["outro"])
        d["ig_audio"] = publish.clean_audio(d["ig_audio"])
        return d


def _check_bumpers(opts: dict) -> dict:
    """Say at once if a chosen intro / outro file is gone, instead of failing every Short later."""
    try:
        for k in ("intro", "outro"):
            bumpers.path_of(opts.get(k))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return opts


@app.get("/api/bumpers")
def list_bumpers():
    return {"files": bumpers.listing(), "folder": str(bumpers.DIR), "max_secs": bumpers.MAX_SECS,
            "image_secs": bumpers.IMAGE_SECS}


@app.post("/api/bumpers")
async def add_bumper(name: str, request: Request):
    """Upload an intro / outro file (the request body is the file itself)."""
    try:
        return await bumpers.save(name, request.stream())
    except ValueError as exc:
        raise HTTPException(400, str(exc))


class MakeBody(BaseModel):
    video_id: str
    keys: list[str]                    # clip keys from /api/sources/{id}
    options: Options = Options()


@app.post("/api/make")
def make(body: MakeBody):
    res = _load_result(body.video_id)
    if not res:
        raise HTTPException(404, "Unknown stream")
    by_key = {pipeline.clip_key(c): c for c in res.get("clips") or []}
    clips = [by_key[k] for k in body.keys if k in by_key]
    if not clips:
        raise HTTPException(400, "Select at least one clip")
    return {"job_id": pipeline.start_job(_video(res), clips, _check_bumpers(body.options.clean()))}


class Rerender(BaseModel):
    video_id: str
    key: str
    layout: str | None = None
    hook: str | None = None
    start: float | None = None
    end: float | None = None
    cam: list[float] | None = None     # fractions [x0, y0, x1, y1]
    game: list[float] | None = None
    captions: list[dict] | None = None # hand-edited caption lines [{s, e, text}] (clip-relative seconds)
    no_cam: bool = False               # the crop editor says: this stream has no webcam
    note: str | None = None            # the user's note for Gemini on this Short
    remember_layout: bool = False      # save cam/game boxes + layout for this channel
    manual_blur: list[dict] | None = None  # boxes drawn on the Short: [{t0, t1 (stream seconds), box: [x,y,w,h] fractions}]
    options: Options | None = None


def _box(b):
    if b is None:
        return None
    if len(b) != 4 or not all(isinstance(x, (int, float)) for x in b):
        raise HTTPException(400, "bad box")
    x0, y0, x1, y1 = (max(0.0, min(1.0, float(x))) for x in b)
    if x1 - x0 < 0.03 or y1 - y0 < 0.03:
        raise HTTPException(400, "box too small")
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


def _manual_blur(items: list) -> list[dict]:
    out = []
    for it in items[:60]:
        try:
            t0, t1 = float(it["t0"]), float(it["t1"])
            x, y, w, h = (max(0.0, min(1.0, float(v))) for v in it["box"])
        except (KeyError, TypeError, ValueError):
            raise HTTPException(400, "bad blur box")
        w, h = min(w, 1 - x), min(h, 1 - y)
        if t1 <= t0 or t0 < 0 or w < 0.01 or h < 0.01:
            raise HTTPException(400, "blur box needs a size and an end after its start")
        out.append({"t0": round(t0, 2), "t1": round(t1, 2), "box": [round(x, 4), round(y, 4), round(w, 4), round(h, 4)]})
    return out


@app.post("/api/rerender")
def rerender(body: Rerender):
    m = pipeline.load_meta(body.video_id, body.key) if _VID.match(body.video_id) else None
    if not m:
        raise HTTPException(404, "Make this Short first")
    res = _load_result(body.video_id)
    if not res:
        raise HTTPException(404, "Unknown stream")
    orig = next((c for c in res["clips"] if pipeline.clip_key(c) == body.key), None) or {}
    clip = {**orig, "key": body.key, "rank": m.get("rank"), "start": m["start"], "end": m["end"],
            "dominant": m.get("emotion"), "cause": m.get("cause"),
            "orig_start": m.get("orig_start"), "orig_end": m.get("orig_end")}
    if body.start is not None and body.end is not None:
        if not (0 <= body.start < body.end and body.end - body.start <= 180):
            raise HTTPException(400, "Clip must be 1-180 s")
        clip["start"], clip["end"] = round(body.start, 2), round(body.end, 2)
    if body.layout:
        if body.layout not in LAYOUTS:
            raise HTTPException(400, "unknown layout")
        clip["layout"] = body.layout
    else:
        clip["layout"] = m.get("layout")
    det = dict(m.get("det") or {})
    cam, game = _box(body.cam), _box(body.game)
    if body.no_cam:
        det.pop("cam", None)
        det["kind"] = "game"
    if cam or game or body.no_cam:
        if cam:
            det["cam"] = cam
            det["kind"] = "split"
        if game:
            det["game"] = game
        det.pop("face_path", None)
    if clip["start"] == m["start"] and clip["end"] == m["end"] or cam or game or body.no_cam:
        clip["det"] = det
    if body.hook is not None:
        clip["hook"] = body.hook[:120]
    if body.note is not None:
        clip["note"] = body.note.strip()[:300]
    if body.captions is not None:
        if clip["start"] != m["start"]:   # trimmed: keep the edited lines at the same moments
            shift = m["start"] - clip["start"]
            body.captions = [{**c, "s": float(c["s"]) + shift, "e": float(c["e"]) + shift} for c in body.captions]
        clip["captions_edit"] = body.captions[:400]
    if body.manual_blur is not None:
        clip["manual_blur"] = _manual_blur(body.manual_blur)
    if body.remember_layout and m.get("channel_id"):
        pipeline.save_channel_layout(m["channel_id"], det, clip["layout"])
    opts = body.options.clean() if body.options else (m.get("opts") or Options().clean())
    opts = _check_bumpers({**opts, "auto_post": None})          # a re-render never posts by itself
    return {"job_id": pipeline.start_job(_video(res), [clip], opts)}


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    j = pipeline.JOBS.get(job_id)
    if not j:
        raise HTTPException(404, "Unknown job")
    return j


@app.get("/api/outputs/{video_id}")
def outputs(video_id: str):
    return pipeline.list_outputs(video_id)


class Texts(BaseModel):
    yt_title: str | None = None
    yt_description: str | None = None
    ig_caption: str | None = None


@app.post("/api/outputs/{video_id}/{key}/texts")
def save_texts(video_id: str, key: str, body: Texts):
    try:
        m = pipeline.update_texts(video_id, key, body.model_dump())
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Unknown Short")
    return m["texts"]


class Rewrite(BaseModel):
    spicy: bool = False
    fresh: bool = True          # True: avoid the current hook/titles too ("New hooks")
    note: str | None = None     # the user's note for this Short ("focus on the goal")
    retry: bool = False         # "Retry with Gemini": also try models resting after a limit


@app.post("/api/outputs/{video_id}/{key}/rewrite")
def rewrite(video_id: str, key: str, body: Rewrite):
    """New hook options + YouTube/Instagram texts from the moment's comments, chat and speech (no re-render)."""
    if not _VID.match(video_id) or not pipeline.load_meta(video_id, key):
        raise HTTPException(404, "Unknown Short")
    res = _load_result(video_id)
    orig = next((c for c in (res or {}).get("clips", []) if pipeline.clip_key(c) == key), None) or {}
    m = pipeline.load_meta(video_id, key)
    clip = {**orig, "dominant": m.get("emotion") or orig.get("dominant"), "cause": m.get("cause", orig.get("cause"))}
    video = _video(res) if res else {**(m.get("video") or {}), "id": video_id}
    m = pipeline.rewrite_texts(video, clip, video_id, key, body.spicy, body.fresh, note=body.note, force=body.retry)
    return {"hook": m["hook"], "hook_options": m["hook_options"], "hook_edited": bool(m.get("hook_edited")),
            "texts": m["texts"], "opts": m["opts"], "note": m.get("note", ""), "held": m.get("held"),
            "kept": m.get("kept")}


# --------------------------------------------------------------------------- #
# Instagram songs: trending / search, and the choice on finished Shorts
# --------------------------------------------------------------------------- #
@app.get("/api/ig/audio")
def ig_songs(kind: str = "music", q: str = "", after: str = ""):
    try:
        return publish.instagram_audio(kind, q, after)
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)[:300])


@app.get("/api/ig/audio/{audio_id}")
def ig_song(audio_id: str):
    try:
        return publish.instagram_audio_track(audio_id)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)[:300])


@app.get("/api/ig/audio/{audio_id}/preview")
def ig_song_preview(audio_id: str):
    """The sound file itself, for the page's player."""
    try:
        data = publish.instagram_audio_preview(audio_id)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)[:300])
    return Response(data, media_type="audio/mp4")


@app.get("/api/ig/audio/{audio_id}/reels")
def ig_song_reels(audio_id: str):
    """How many Reels use the song (from its public Instagram page)."""
    try:
        return publish.instagram_reel_count(audio_id)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)[:300])


class SongBody(BaseModel):
    ig_audio: dict | None              # None = no song


def _song(body: SongBody) -> dict | None:
    song = publish.clean_audio(body.ig_audio)
    if body.ig_audio is not None and not song:
        raise HTTPException(400, "That isn't an Instagram song")
    return song


@app.post("/api/outputs/{video_id}/audio")
def save_song_all(video_id: str, body: SongBody):
    if not _VID.match(video_id):
        raise HTTPException(404, "Unknown stream")
    song = _song(body)
    return {"keys": pipeline.set_audio_all(video_id, song), "ig_audio": song}


@app.post("/api/outputs/{video_id}/{key}/audio")
def save_song(video_id: str, key: str, body: SongBody):
    song = _song(body)
    try:
        pipeline.set_audio(video_id, key, song)
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Unknown Short")
    return {"ig_audio": song}


# --------------------------------------------------------------------------- #
# writing style per channel
# --------------------------------------------------------------------------- #
class StyleBody(BaseModel):
    types: list[str] = []
    instructions: str = ""
    examples: list[str] = []
    yt_tags: list[str] = []
    ig_tags: list[str] = []
    never_tags: list[str] = []
    banned: list[str] = []
    max_words: int = 6
    learn: bool = True
    refs: list[str] = []
    frames: bool = False


def _channel_of(video_id: str) -> dict:
    res = _load_result(video_id)
    if not res:
        raise HTTPException(404, "Unknown stream")
    return _video(res)


@app.get("/api/styles/{video_id}")
def get_style(video_id: str):
    channel = _channel_of(video_id)["channel"]
    return {"channel": channel, "style": style.load(channel), "types": style.HOOK_TYPES,
            "research": style.cached(channel)}


@app.post("/api/styles/{video_id}")
def save_style(video_id: str, body: StyleBody):
    try:
        return style.save(_channel_of(video_id)["channel"], body.model_dump())
    except ValueError as exc:
        raise HTTPException(400, str(exc))


class Empty(BaseModel):
    pass


@app.post("/api/styles/{video_id}/study")
def study_channel(video_id: str, _: Empty):
    """Read the channel's past titles, views and tags now."""
    v = _channel_of(video_id)
    started, notes = int(time.time()), []
    found = style.research(v["channel"], v["url"], v.get("channel_id"), force=True, log=notes.append)
    if not found or found.get("fetched", 0) < started:
        raise HTTPException(502, notes[-1] if notes else "Couldn't read the channel")
    return found


# --------------------------------------------------------------------------- #
# auto-posts waiting for a Yes / No (Gemini failed)
# --------------------------------------------------------------------------- #
@app.get("/api/held")
def held():
    return pipeline.held_outputs()


class HeldAnswer(BaseModel):
    post: bool


@app.post("/api/outputs/{video_id}/{key}/held")
def answer_held(video_id: str, key: str, body: HeldAnswer):
    try:
        errors = pipeline.answer_hold(video_id, key, body.post)
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Nothing is waiting for this Short")
    return {"errors": errors}


@app.delete("/api/outputs/{video_id}/{key}")
def delete(video_id: str, key: str):
    try:
        pipeline.delete_output(video_id, key)
    except ValueError:
        raise HTTPException(400, "bad id")
    return {"ok": True}


# --------------------------------------------------------------------------- #
# posting to YouTube / Instagram
# --------------------------------------------------------------------------- #
@app.get("/api/publish/status")
def publish_status():
    ig = publish.instagram_status()
    if ig["connected"]:
        ig["limit"] = publish.instagram_limit()
    return {"youtube": publish.youtube_status(), "instagram": ig, "categories": list(publish.YT_CATEGORIES),
            "writer": writer.status()}


@app.post("/api/publish/youtube/connect")
def yt_connect(_: Empty):
    try:
        publish.youtube_connect_async()
    except RuntimeError as exc:
        raise HTTPException(400, str(exc))
    return {"ok": True}


@app.post("/api/publish/youtube/disconnect")
def yt_disconnect(_: Empty):
    publish.youtube_disconnect()
    return {"ok": True}


class IgConnect(BaseModel):
    app_id: str
    app_secret: str
    user_token: str


@app.post("/api/publish/instagram/connect")
def ig_connect(body: IgConnect):
    try:
        return publish.instagram_connect(body.app_id, body.app_secret, body.user_token)
    except Exception as exc:
        raise HTTPException(400, str(exc)[:400])


@app.post("/api/publish/instagram/disconnect")
def ig_disconnect(_: Empty):
    publish.instagram_disconnect()
    return {"ok": True}


class WriterConnect(BaseModel):
    api_key: str
    model: str | None = None


class WriterOptions(BaseModel):
    enabled: bool | None = None
    model: str | None = None


@app.post("/api/writer/connect")
def writer_connect(body: WriterConnect):
    """Store a Gemini API key (secrets/gemini.json) after checking which models it can use."""
    try:
        return writer.connect(body.api_key, body.model)
    except (ValueError, RuntimeError, requests.RequestException) as exc:
        raise HTTPException(400, str(exc)[:300])


@app.post("/api/writer/options")
def writer_options(body: WriterOptions):
    try:
        return writer.set_options(body.enabled, body.model)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/writer/disconnect")
def writer_disconnect(_: Empty):
    writer.disconnect()
    return {"ok": True}


class PostBody(BaseModel):
    video_id: str
    key: str
    platforms: list[str]
    at: float | None = None            # unix time; None = now
    privacy: str = "public"            # YouTube
    category: str = "gaming"           # YouTube
    force: bool = False                # post again even though it was posted before


@app.post("/api/post")
def post(body: PostBody):
    if not _VID.match(body.video_id) or not pipeline.load_meta(body.video_id, body.key):
        raise HTTPException(404, "Make this Short first")
    privacy = body.privacy if body.privacy in ("public", "unlisted", "private") else "public"
    out, errors = [], []
    for platform in body.platforms:
        if platform == "youtube" and not publish.youtube_status()["connected"]:
            errors.append("YouTube is not connected"); continue
        if platform == "instagram" and not publish.instagram_status()["connected"]:
            errors.append("Instagram is not connected"); continue
        try:
            it = publish.enqueue(body.video_id, body.key, platform, body.at,
                                 {"privacy": privacy, "category": body.category}, force=body.force)
            pipeline.release_hold(body.video_id, body.key, [platform])      # posted by hand: nothing left to ask
            pipeline.record_post(body.video_id, body.key, platform, {"status": "queued", "at_planned": int(it["at"])})
            out.append(it)
        except ValueError as exc:
            errors.append(str(exc))
    if not out and errors:
        raise HTTPException(400, " · ".join(errors))
    return {"queued": out, "errors": errors}


class Limits(BaseModel):
    per_day: int
    gap_hours: float


@app.get("/api/publish/limits")
def get_limits():
    return publish.limits()


@app.post("/api/publish/limits")
def save_limits(body: Limits):
    return publish.set_limits(body.per_day, body.gap_hours)


@app.get("/api/queue")
def get_queue():
    q = publish.queue()
    return sorted(q, key=lambda it: -it["created"])[:200]


class CancelBody(BaseModel):
    id: str


@app.post("/api/queue/cancel")
def cancel(body: CancelBody):
    it = next((x for x in publish.queue() if x["id"] == body.id), None)
    if not it or not publish.cancel(body.id):
        raise HTTPException(400, "Only waiting posts can be cancelled")
    pipeline.record_post(it["video_id"], it["key"], it["platform"], {"status": "cancelled"})
    return {"ok": True}


@app.get("/api/config")
def config():
    return {"layouts": [{"id": k, "label": LAYOUT_LABELS[k]} for k in LAYOUTS], "encoder": encoder(),
            "streamclipper_data": str(STREAMCLIPPER_DATA), "output_dir": str(OUTPUT),
            "client_secret_path": str(publish.SECRETS / "client_secret.json")}


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html", headers={"Cache-Control": "no-store"})


app.mount("/files", StaticFiles(directory=OUTPUT), name="files")
