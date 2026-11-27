"""Post finished Shorts to YouTube and Instagram: connections, uploaders and a posting queue.

Secrets live in ShortsMaker's secrets\ folder (git-ignored; never shown in the UI, never logged):
  client_secret.json   Google OAuth "Desktop app" client (downloaded by the user)
  youtube_token.json   created by "Connect YouTube" (browser sign-in)
  instagram.json       created by "Connect Instagram" (Page token + IG user id)

YouTube  (YouTube Data API v3): resumable upload, then the cover as the Short's thumbnail. Scheduling
         uses YouTube's own publishAt, so it works even when this PC is off.
Instagram (Instagram API with Facebook Login): local files can be uploaded only this way
         ("resumable upload": graph.facebook.com container -> rupload.facebook.com bytes -> poll ->
         media_publish). The Instagram-Login variant needs a public video URL, which we don't have.
         Instagram has no scheduling in the API, so scheduled Reels wait in our queue and are posted
         by this app at their time (the app must be running then).
Nothing is posted unless the user presses Post or switched on auto-posting for a batch.
"""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests

from tools import DATA, ROOT

SECRETS = ROOT / "secrets"
QUEUE_FILE = DATA / "post_queue.json"
GRAPH_VERSION = os.environ.get("GRAPH_API_VERSION", "v27.0")
GRAPH = "https://graph.facebook.com"
RUPLOAD = "https://rupload.facebook.com/ig-api-upload"
YT_SCOPES = ["https://www.googleapis.com/auth/youtube.upload",
             "https://www.googleapis.com/auth/youtube.readonly"]
YT_CATEGORIES = {"gaming": "20", "entertainment": "24", "sports": "17", "people": "22", "comedy": "23"}

_lock = threading.RLock()


def _read(name: str) -> dict | None:
    p = SECRETS / name
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except Exception:
        return None


def _write(name: str, data: dict) -> None:
    SECRETS.mkdir(parents=True, exist_ok=True)
    tmp = SECRETS / (name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(SECRETS / name)


# =========================================================================== #
# YouTube
# =========================================================================== #
_yt_connect = {"state": "idle", "error": None}


def youtube_status() -> dict:
    tok = _read("youtube_token.json")
    has_client = (SECRETS / "client_secret.json").exists()
    out = {"client_secret": has_client, "connected": bool(tok), "connecting": _yt_connect["state"] == "running",
           "error": _yt_connect["error"]}
    if tok:
        out["channel"] = tok.get("_channel")
    hold = yt_hold_until()
    if hold > time.time():
        out["paused_until"] = int(hold)       # daily upload limit hit: uploads wait until then
    return out


def _yt_creds():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    tok = _read("youtube_token.json")
    if not tok:
        raise RuntimeError("YouTube is not connected")
    creds = Credentials.from_authorized_user_info({k: v for k, v in tok.items() if not k.startswith("_")}, YT_SCOPES)
    if not creds.valid:
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
            _write("youtube_token.json", {**json.loads(creds.to_json()), "_channel": tok.get("_channel")})
        else:
            raise RuntimeError("YouTube sign-in expired: press Connect YouTube again")
    return creds


def _yt_service():
    from googleapiclient.discovery import build
    return build("youtube", "v3", credentials=_yt_creds(), cache_discovery=False)


def youtube_connect_async() -> None:
    """Opens the Google sign-in page in the browser (local redirect); stores the token."""
    if _yt_connect["state"] == "running":
        return
    if not (SECRETS / "client_secret.json").exists():
        raise RuntimeError(f"Put your Google OAuth client file at {SECRETS / 'client_secret.json'} first")

    def run():
        _yt_connect.update(state="running", error=None)
        try:
            from google_auth_oauthlib.flow import InstalledAppFlow
            flow = InstalledAppFlow.from_client_secrets_file(str(SECRETS / "client_secret.json"), YT_SCOPES)
            creds = flow.run_local_server(port=0, open_browser=True, timeout_seconds=300,
                                          authorization_prompt_message="", success_message=
                                          "ShortsMaker is connected to YouTube. You can close this tab.")
            data = json.loads(creds.to_json())
            _write("youtube_token.json", data)
            try:
                from googleapiclient.discovery import build
                yt = build("youtube", "v3", credentials=creds, cache_discovery=False)
                ch = yt.channels().list(part="snippet", mine=True).execute().get("items") or []
                data["_channel"] = ch[0]["snippet"]["title"] if ch else None
                _write("youtube_token.json", data)
            except Exception:
                pass
            _yt_connect.update(state="idle", error=None)
        except Exception as exc:
            _yt_connect.update(state="idle", error=str(exc)[:300])
    threading.Thread(target=run, daemon=True).start()


def youtube_disconnect() -> None:
    (SECRETS / "youtube_token.json").unlink(missing_ok=True)


def _yt_clean(text: str, limit: int) -> str:
    return (text or "").replace("<", "").replace(">", "")[:limit]


def youtube_upload(short: Path, cover: Path | None, title: str, description: str, tags: list[str],
                   privacy: str = "public", publish_at: float | None = None, category: str = "gaming",
                   log=lambda m: None) -> dict:
    from googleapiclient.http import MediaFileUpload
    yt = _yt_service()
    status = {"privacyStatus": privacy, "selfDeclaredMadeForKids": False, "containsSyntheticMedia": False}
    if publish_at and publish_at > time.time() + 120:
        # YouTube publishes it at that time by itself (must be uploaded as private)
        status["privacyStatus"] = "private"
        status["publishAt"] = datetime.fromtimestamp(publish_at, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    body = {"snippet": {"title": _yt_clean(title, 100), "description": _yt_clean(description, 5000),
                        "tags": [t.lstrip("#") for t in tags][:15],
                        "categoryId": YT_CATEGORIES.get(category, "20")},
            "status": status}
    media = MediaFileUpload(str(short), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media, notifySubscribers=True)
    resp = None
    while resp is None:
        st, resp = req.next_chunk(num_retries=3)
        if st:
            log(f"YouTube: uploading {int(st.progress() * 100)}%")
    vid = resp["id"]
    out = {"id": vid, "url": f"https://youtube.com/shorts/{vid}",
           "privacy": status["privacyStatus"], "publish_at": status.get("publishAt")}
    if cover and cover.exists():
        # Shorts thumbnails can be set once processing is done: try a few times, never fail the post
        for attempt in range(6):
            try:
                yt.thumbnails().set(videoId=vid, media_body=MediaFileUpload(str(cover), mimetype="image/jpeg")).execute()
                out["thumbnail"] = "set"
                break
            except Exception as exc:
                out["thumbnail"] = f"not set: {str(exc)[:120]}"
                time.sleep(20)
    return out


# =========================================================================== #
# Instagram (Facebook Login)
# =========================================================================== #
def instagram_status() -> dict:
    c = _read("instagram.json")
    return {"connected": bool(c), "username": (c or {}).get("username"), "page": (c or {}).get("page_name")}


def _graph(method: str, path: str, **kw) -> dict:
    r = requests.request(method, f"{GRAPH}/{GRAPH_VERSION}/{path.lstrip('/')}", timeout=60, **kw)
    try:
        data = r.json()
    except Exception:
        data = {"error": {"message": r.text[:300]}}
    if r.status_code >= 400 or "error" in data:
        err = data.get("error") or {}
        raise RuntimeError(f"Instagram/Facebook API: {err.get('message') or r.status_code}")
    return data


def instagram_connect(app_id: str, app_secret: str, user_token: str) -> dict:
    """Short-lived user token (from Graph API Explorer) -> long-lived -> Page token + IG account.
    A Page token made from a long-lived user token doesn't expire."""
    ll = _graph("GET", "oauth/access_token", params={
        "grant_type": "fb_exchange_token", "client_id": app_id.strip(), "client_secret": app_secret.strip(),
        "fb_exchange_token": user_token.strip()})["access_token"]
    pages = _graph("GET", "me/accounts", params={
        "fields": "id,name,access_token,instagram_business_account{id,username}", "access_token": ll}).get("data") or []
    linked = [p for p in pages if p.get("instagram_business_account")]
    if not linked:
        raise RuntimeError("No Facebook Page with a linked Instagram Business/Creator account was found for this login. "
                           "Link your Instagram to a Facebook Page (Instagram app → Settings → Account type / "
                           "Accounts Center) and give the token the pages_show_list permission.")
    p = linked[0]
    ig = p["instagram_business_account"]
    conf = {"ig_user_id": ig["id"], "username": ig.get("username"), "page_id": p["id"], "page_name": p.get("name"),
            "page_token": p["access_token"], "connected": int(time.time())}
    _write("instagram.json", conf)
    return {"username": conf["username"], "page": conf["page_name"], "other_accounts": len(linked) - 1}


def instagram_disconnect() -> None:
    (SECRETS / "instagram.json").unlink(missing_ok=True)


def instagram_limit() -> dict | None:
    c = _read("instagram.json")
    if not c:
        return None
    try:
        d = _graph("GET", f"{c['ig_user_id']}/content_publishing_limit",
                   params={"fields": "quota_usage,config", "access_token": c["page_token"]}).get("data") or []
        return d[0] if d else None
    except Exception:
        return None


def instagram_upload(short: Path, caption: str, thumb_offset_ms: int | None = None, log=lambda m: None,
                     poll_every: float = 15.0, max_wait: float = 900.0, retry_wait: float = 20.0) -> dict:
    c = _read("instagram.json")
    if not c:
        raise RuntimeError("Instagram is not connected")
    tok, ig = c["page_token"], c["ig_user_id"]
    params = {"media_type": "REELS", "upload_type": "resumable", "caption": caption[:2200], "access_token": tok}
    if thumb_offset_ms is not None:
        params["thumb_offset"] = str(int(thumb_offset_ms))
    size = short.stat().st_size

    def send(container):
        with open(short, "rb") as fh:
            return requests.post(f"{RUPLOAD}/{GRAPH_VERSION}/{container}", data=fh, timeout=600, headers={
                "Authorization": f"OAuth {tok}", "offset": "0", "file_size": str(size)})

    # rupload.facebook.com sometimes answers "ProcessingFailedError" for a perfectly good file. Retry: same
    # container once, then a fresh container (a failed container can stay broken).
    container, r = None, None
    for attempt in range(3):
        if attempt != 1:
            container = _graph("POST", f"{ig}/media", params=params)["id"]
        log("Instagram: uploading video..." if attempt == 0 else f"Instagram: upload retry {attempt}...")
        r = send(container)
        if r.status_code < 400:
            break
        if attempt < 2:
            time.sleep(retry_wait)
    if r.status_code >= 400:
        raise RuntimeError(f"Instagram upload failed after 3 tries: {r.text[:300]}. The file itself is fine. "
                           "If Instagram removed this clip before, it may refuse it again; try another Short.")
    t0 = time.time()
    while True:
        st = _graph("GET", container, params={"fields": "status_code,status", "access_token": tok})
        code = st.get("status_code")
        if code == "FINISHED":
            break
        if code in ("ERROR", "EXPIRED"):
            raise RuntimeError(f"Instagram could not process the video: {st.get('status') or code}")
        if time.time() - t0 > max_wait:
            raise RuntimeError("Instagram is still processing after 15 min; try again later")
        log(f"Instagram: processing ({int(time.time() - t0)} s)...")
        time.sleep(poll_every)
    media_id = _graph("POST", f"{ig}/media_publish", params={"creation_id": container, "access_token": tok})["id"]
    link = None
    try:
        link = _graph("GET", media_id, params={"fields": "permalink", "access_token": tok}).get("permalink")
    except Exception:
        pass
    return {"id": media_id, "url": link}


# =========================================================================== #
# queue: one worker posts due items one at a time
# =========================================================================== #
def _load_q() -> list[dict]:
    try:
        return json.loads(QUEUE_FILE.read_text(encoding="utf-8")) if QUEUE_FILE.exists() else []
    except Exception:
        return []


def _save_q(q: list[dict]) -> None:
    QUEUE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = QUEUE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(q, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(QUEUE_FILE)


def queue() -> list[dict]:
    with _lock:
        return _load_q()


def _update(item_id: str, **kw) -> dict | None:
    with _lock:
        q = _load_q()
        for it in q:
            if it["id"] == item_id:
                it.update(kw)
                _save_q(q)
                return it
    return None


# --------------------------------------------------------------------------- #
# posting limits: a few posts a day, spread out. Many posts in a short time look like spam, and posts that
# were missed while the app was closed must not all go out together when it opens.
# --------------------------------------------------------------------------- #
DEFAULT_LIMITS = {"per_day": 2, "gap_hours": 4.0}      # per platform; 0 = no limit
LATE_SLACK = 900          # posting takes minutes: this much less than the gap is still fine at posting time


def _limits_file() -> Path:
    return QUEUE_FILE.with_name("posting.json")


def limits() -> dict:
    try:
        saved = json.loads(_limits_file().read_text(encoding="utf-8"))
    except Exception:
        saved = {}
    return {**DEFAULT_LIMITS, **{k: saved[k] for k in DEFAULT_LIMITS if k in saved}}


def set_limits(per_day: int, gap_hours: float) -> dict:
    new = {"per_day": max(0, min(50, int(per_day))), "gap_hours": max(0.0, min(72.0, float(gap_hours)))}
    _limits_file().parent.mkdir(parents=True, exist_ok=True)
    _limits_file().write_text(json.dumps(new), encoding="utf-8")
    return new


def _post_times(q: list[dict], platform: str, now: float, waiting: bool, skip: str | None = None) -> list[float]:
    """When this platform's posts went out or will go out. waiting=False: only what really happened (or is
    already scheduled on YouTube), not what is still in our queue."""
    out = []
    for it in q:
        if it["platform"] != platform or it["id"] == skip:
            continue
        if it["status"] == "done":
            out.append(it.get("finished") or it["at"])
        elif it["status"] == "scheduled":
            out.append(it["at"])
        elif it["status"] == "posting":
            out.append(now)
        elif it["status"] == "queued" and waiting and it["at"] > now - 120:     # "post now" a moment ago counts
            out.append(it["at"])
    return out


def _day(t: float) -> tuple:
    return time.localtime(t)[:3]


def free_slot(wanted: float, taken: list[float], per_day: int, gap_hours: float, slack: float = 0.0) -> float:
    """The first time at or after `wanted` that keeps the gap to every other post and the daily limit."""
    gap = max(0.0, gap_hours * 3600 - slack)
    t = wanted
    for _ in range(1000):
        if per_day and sum(_day(x) == _day(t) for x in taken) >= per_day:
            y, m, d = _day(t)          # full day: same clock time the next day
            lt = time.localtime(t)
            t = time.mktime((y, m, d + 1, lt.tm_hour, lt.tm_min, lt.tm_sec, 0, 0, -1))
            continue
        near = [x for x in taken if abs(x - t) < gap - 1]
        if not near:
            return t
        t = max(near) + gap
    return t


def enqueue(video_id: str, key: str, platform: str, at: float | None, settings: dict, force: bool = False) -> dict:
    """Add one post. Refuses a second post of the same Short to the same platform unless force."""
    if platform not in ("youtube", "instagram"):
        raise ValueError("platform must be youtube or instagram")
    with _lock:
        q = _load_q()
        if not force:
            for it in q:
                if it["video_id"] == video_id and it["key"] == key and it["platform"] == platform \
                        and it["status"] in ("queued", "posting", "done", "scheduled"):
                    raise ValueError(f"Already {it['status']} on {platform}" +
                                     (f": {it.get('result', {}).get('url')}" if it.get("result") else ""))
        now = time.time()
        wanted = max(float(at or now), now)
        lim = limits()
        slot = free_slot(wanted, _post_times(q, platform, now, waiting=True), **lim)
        moved = slot > wanted + 60
        item = {"id": uuid.uuid4().hex[:12], "video_id": video_id, "key": key, "platform": platform,
                "at": float(slot), "status": "queued", "settings": settings, "created": now,
                "message": "Moved to a later time by your posting limits" if moved else ""}
        q.append(item)
        _save_q(q)
    return item


def next_slots(n: int, every_hours: float, start: float | None = None, platform: str | None = None) -> list[float]:
    """n posting times `every_hours` apart, after anything already queued for that platform."""
    now = time.time()
    t = max(now, start or now)
    with _lock:
        later = [it["at"] for it in _load_q() if it["status"] in ("queued", "scheduled")
                 and (platform is None or it["platform"] == platform)]
    if later and every_hours > 0:
        t = max(t, max(later) + every_hours * 3600)
    return [t + i * every_hours * 3600 for i in range(n)]


def cancel(item_id: str) -> bool:
    with _lock:
        q = _load_q()
        for it in q:
            if it["id"] == item_id and it["status"] == "queued":
                it["status"] = "cancelled"
                _save_q(q)
                return True
    return False


def _post_one(it: dict, outputs: Path, on_done) -> None:
    d = outputs / it["video_id"] / it["key"]
    m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    texts, s = m.get("texts") or {}, it.get("settings") or {}

    def log(msg):
        _update(it["id"], message=msg)
    if it["platform"] == "youtube":
        title = texts.get("yt_title") or m.get("hook") or "Stream highlight"
        res = youtube_upload(d / "short.mp4", d / "cover.jpg", title, texts.get("yt_description") or "",
                             m.get("texts", {}).get("hashtags") or [], privacy=s.get("privacy", "public"),
                             publish_at=s.get("publish_at"), category=s.get("category", "gaming"), log=log)
        status = "scheduled" if res.get("publish_at") else "done"
    else:
        res = instagram_upload(d / "short.mp4", texts.get("ig_caption") or "", s.get("thumb_offset_ms", 1200), log=log)
        status = "done"
    _update(it["id"], status=status, result=res, message="Posted" if status == "done" else "Scheduled on YouTube",
            finished=time.time())
    on_done(it["video_id"], it["key"], it["platform"], {"status": status, **res, "at": int(time.time())})


_worker_started = False
YT_LIMIT_WAIT = 6 * 3600      # YouTube's per-channel daily upload cap: wait this long, then try again


def _yt_hold_file() -> Path:
    return QUEUE_FILE.with_name("youtube_hold.json")


def yt_hold_until() -> float:
    """Until when YouTube uploads are paused because the channel hit its daily upload limit (0 = not)."""
    try:
        return float(json.loads(_yt_hold_file().read_text(encoding="utf-8")).get("until", 0))
    except Exception:
        return 0.0


def _set_yt_hold(until: float) -> None:
    _yt_hold_file().parent.mkdir(parents=True, exist_ok=True)
    _yt_hold_file().write_text(json.dumps({"until": until}), encoding="utf-8")


def _is_upload_limit(exc: Exception) -> bool:
    s = str(exc)
    return "uploadLimitExceeded" in s or "exceeded the number of videos they may upload" in s


def start_worker(outputs: Path, on_done, interval: float = 20.0) -> None:
    """Background thread: posts every queued item whose time has come (YouTube scheduled posts are
    uploaded right away with publishAt, so YouTube publishes them even if this PC is off)."""
    global _worker_started
    if _worker_started:
        return
    _worker_started = True
    with _lock:   # anything left "posting" by a crash goes back to the queue
        q = _load_q()
        for it in q:
            if it["status"] == "posting":
                it["status"] = "queued"
        _save_q(q)

    def loop():
        while True:
            try:
                tick(outputs, on_done)
            except Exception:
                traceback.print_exc()
            time.sleep(interval)
    threading.Thread(target=loop, daemon=True).start()


def tick(outputs: Path, on_done) -> None:
    """One pass of the worker: post what is due."""
    now = time.time()
    yt_paused = now < yt_hold_until()
    due = [it for it in queue() if it["status"] == "queued" and
           not (it["platform"] == "youtube" and yt_paused) and
           (it["at"] <= now or (it["platform"] == "youtube" and it["at"] > now + 120))]
    for it in sorted(due, key=lambda x: x["at"]):
        if it["platform"] == "youtube" and time.time() < yt_hold_until():
            continue          # the limit was hit by an earlier item in this same round
        st = it.setdefault("settings", {})
        if it["platform"] == "youtube" and it["at"] > now + 120:
            st["publish_at"] = it["at"]
        else:
            st.pop("publish_at", None)   # planned time already passed (e.g. after a wait): publish now
        # missed while the app was closed (or waiting after a limit): never send several close together
        lim, current = limits(), time.time()
        if it["at"] <= current:
            q = queue()
            done = _post_times(q, it["platform"], current, waiting=False, skip=it["id"])
            if free_slot(current, done, slack=LATE_SLACK, **lim) > current + 1:
                slot = free_slot(current, _post_times(q, it["platform"], current, waiting=True, skip=it["id"]), **lim)
                msg = "Moved by your posting limits to " + time.strftime("%d %b %H:%M", time.localtime(slot))
                _update(it["id"], at=slot, message=msg)
                try:
                    on_done(it["video_id"], it["key"], it["platform"],
                            {"status": "queued", "note": msg, "at_planned": int(slot)})
                except Exception:
                    pass
                continue
        _update(it["id"], status="posting", message="Starting...", settings=st)
        try:
            _post_one(it, outputs, on_done)
        except Exception as exc:
            if it["platform"] == "youtube" and _is_upload_limit(exc):
                until = time.time() + YT_LIMIT_WAIT
                _set_yt_hold(until)
                msg = ("Waiting: the channel hit YouTube's daily upload limit. Retrying "
                       + time.strftime("%d %b %H:%M", time.localtime(until))
                       + " (ShortsMaker must be running).")
                _update(it["id"], status="queued", message=msg)
                try:
                    on_done(it["video_id"], it["key"], it["platform"],
                            {"status": "queued", "note": msg, "at_planned": int(it["at"])})
                except Exception:
                    pass
                continue
            traceback.print_exc()
            _update(it["id"], status="error", message=str(exc)[:400], finished=time.time())
            try:
                on_done(it["video_id"], it["key"], it["platform"],
                        {"status": "error", "error": str(exc)[:300], "at": int(time.time())})
            except Exception:
                pass
