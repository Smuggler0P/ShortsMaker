"""Post finished Shorts to YouTube and Instagram: connections, uploaders and a posting queue.

Secrets live in ShortsMaker's secrets\ folder (git-ignored; never shown in the UI, never logged):
  client_secret.json   Google OAuth "Desktop app" client (downloaded by the user)
  youtube_token.json   created by "Connect YouTube" (browser sign-in)
  instagram.json       created by "Connect Instagram" (Page token + IG user id)

YouTube  (YouTube Data API v3): resumable upload, then the cover as the Short's thumbnail. Scheduling
         uses YouTube's own publishAt, so it works even when this PC is off.
Instagram (Instagram API with Facebook Login): local files are uploaded this way
         ("resumable upload": graph.facebook.com container -> rupload.facebook.com bytes -> poll ->
         media_publish). The Instagram-Login variant needs a public video URL, which we don't have.
         Instagram has no scheduling in the API, so scheduled Reels wait in our queue and are posted
         by this app at their time (the app must be running then).
         A song picked from Instagram's trending list or search is attached to the Reel (Audio API).
         Instagram does that only for a video it downloads itself, so such a Reel goes by a temporary
         public link instead of an upload (tunnel.py).
Nothing is posted unless the user presses Post or switched on auto-posting for a batch.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests

import tunnel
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


# --------------------------------------------------------------------------- #
# Instagram songs (Meta's Audio API): trending list and search. A Short keeps the chosen song in meta.json
# ("ig_audio"); Instagram adds it when the Reel is posted, so the video file never changes. The API has no
# start time or trim, only the two volumes. YouTube has nothing like it.
# --------------------------------------------------------------------------- #
AUDIO_KINDS = ("music", "original_sound")
SONG_VOLUME = 20                                  # default: under the streamer's voice
_IG_PAGE = "https://www.instagram.com/"


def _audio_call(path: str, **params) -> dict:
    c = _read("instagram.json")
    if not c:
        raise RuntimeError("Instagram is not connected")
    try:
        return _graph("GET", path, params={**params, "user_id": c["ig_user_id"], "access_token": c["page_token"]})
    except requests.RequestException:
        # the original text holds the request address, and with it the token
        raise RuntimeError("Could not reach Instagram. Check the internet connection and try again.") from None


def _track(a: dict, kind: str) -> dict:
    link = str(a.get("on_platform_audio_preview_link") or "")

    def web(key):
        v = str(a.get(key) or "")
        return v if v.startswith("https://") else ""
    return {"id": str(a.get("audio_id") or ""), "title": str(a.get("title") or "Untitled")[:200],
            "artist": str(a.get("display_artist") or a.get("ig_username") or "")[:200],
            "kind": a.get("audio_type") if a.get("audio_type") in AUDIO_KINDS else kind,
            "secs": round(float(a.get("duration_in_ms") or 0) / 1000, 1),
            "link": link if link.startswith(_IG_PAGE) else "",
            "preview": web("download_url"),       # temporary address for listening only: never stored
            "cover": web("cover_artwork_thumbnail_uri")}


def instagram_audio(kind: str = "music", query: str = "", after: str = "") -> dict:
    """Trending (empty query) or searched songs: {"tracks": [...], "after": next page's cursor or ""}."""
    kind = kind if kind in AUDIO_KINDS else "music"
    params = {"audio_type": kind}
    if query.strip():
        params["search_query"] = query.strip()[:100]
    if after:
        params["after"] = after[:500]
    r = _audio_call("ig_audio", **params)
    tracks = [t for t in (_track(a, kind) for a in r.get("audio") or []) if t["id"].isdigit()]
    return {"tracks": tracks, "after": ((r.get("paging") or {}).get("cursors") or {}).get("after") or ""}


def instagram_audio_track(audio_id: str) -> dict:
    """One song, with a fresh preview address (they expire)."""
    if not re.fullmatch(r"[0-9]{1,30}", audio_id):       # it becomes part of the API address
        raise ValueError("bad song id")
    try:
        return _track(_audio_call(audio_id), "music")
    except RuntimeError as exc:
        if "Unsupported get request" not in str(exc):
            raise
        # a real song, but one Meta keeps to its own app
        raise RuntimeError("Instagram doesn't give this song to outside apps, so ShortsMaker can't add it. To use "
                           "it, post the Short from the Instagram app with this song.") from None


def instagram_audio_preview(audio_id: str) -> bytes:
    """A song's preview file, downloaded by us: Instagram's file server redirects some of them with
    Cross-Origin-Resource-Policy: same-origin, so a browser refuses to play them on our page."""
    url = instagram_audio_track(audio_id)["preview"]
    if not url:
        raise RuntimeError("Instagram gives no preview for this sound")
    try:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
    except requests.RequestException:
        raise RuntimeError("Could not download the preview from Instagram") from None
    return r.content


# How many Reels use a song. The API doesn't say; the song's public Instagram page does, in its description
# ("104K reels - Listen to ..."). Read without any login or token, only for songs on screen, two at a time,
# and kept for some hours. Pages of original sounds don't carry the number.
REELS_KEEP = 6 * 3600
REELS_PAUSE = 30 * 60            # Instagram turned a request away: ask nothing more for this long
_REELS_TEXT = re.compile(rb'property="og:description" content="([0-9][0-9.,]*)\s?([KMB]?) reels? ')
_reels: dict[str, tuple[float, dict]] = {}
_reels_gate = threading.Semaphore(2)
_reels_paused_until = 0.0


def instagram_reel_count(audio_id: str) -> dict:
    """{"reels": "104K", "count": 104000}, or "" and None when the page doesn't say."""
    global _reels_paused_until
    if not re.fullmatch(r"[0-9]{1,30}", audio_id):       # it becomes part of the page address
        raise ValueError("bad song id")
    kept = _reels.get(audio_id)
    if kept and time.time() - kept[0] < REELS_KEEP:
        return kept[1]
    with _reels_gate:
        refused = "Instagram isn't giving reel counts right now. Try again later."
        if time.time() < _reels_paused_until:
            raise RuntimeError(refused)
        head, found = b"", None
        try:
            with requests.get(f"{_IG_PAGE}reels/audio/{audio_id}/", headers={"Accept-Language": "en-US"},
                              timeout=20, stream=True) as r:
                if r.status_code in (401, 403, 429) or "/accounts/login" in r.url:
                    _reels_paused_until = time.time() + REELS_PAUSE
                    raise RuntimeError(refused)
                r.raise_for_status()
                for chunk in r.iter_content(16384):     # the number is near the top: no need for the rest
                    head += chunk
                    found = _REELS_TEXT.search(head)
                    if found or b"</head>" in head or len(head) > 400_000:
                        break
        except requests.RequestException:
            raise RuntimeError("Could not read the song's Instagram page") from None
    out = {"reels": "", "count": None}
    if found:
        number, unit = found.group(1).decode(), found.group(2).decode()
        try:
            count = round(float(number.replace(",", "")) * {"": 1, "K": 1e3, "M": 1e6, "B": 1e9}[unit])
            out = {"reels": number + unit, "count": count}
        except ValueError:
            pass
    _reels[audio_id] = (time.time(), out)
    return out


def clean_audio(a) -> dict | None:
    """The song choice as stored on a Short or sent with a batch; None = no (usable) song."""
    if not isinstance(a, dict) or not re.fullmatch(r"[0-9]{1,30}", str(a.get("id") or "")):
        return None

    def number(key, default, low, high):
        try:
            return max(low, min(high, float(a.get(key, default))))
        except (TypeError, ValueError):
            return default
    link = str(a.get("link") or "")
    return {"id": str(a["id"]), "title": str(a.get("title") or "Untitled")[:200],
            "artist": str(a.get("artist") or "")[:200],
            "kind": a.get("kind") if a.get("kind") in AUDIO_KINDS else "music",
            "secs": round(number("secs", 0, 0, 36000), 1), "link": link if link.startswith(_IG_PAGE) else "",
            "music_volume": int(round(number("music_volume", SONG_VOLUME, 1, 100))),
            "video_volume": int(round(number("video_volume", 100, 1, 100)))}


class _ProcessingFailed(RuntimeError):
    """Instagram gave up on a video it was preparing."""


def _wait_ready(container: str, tok: str, log, poll_every: float, max_wait: float, note: str) -> None:
    t0 = time.time()
    while True:
        st = _graph("GET", container, params={"fields": "status_code,status", "access_token": tok})
        code = st.get("status_code")
        if code == "FINISHED":
            return
        if code in ("ERROR", "EXPIRED"):
            raise _ProcessingFailed(f"Instagram could not process the video: {st.get('status') or code}{note}")
        if time.time() - t0 > max_wait:
            raise RuntimeError("Instagram is still processing after 15 min; try again later")
        log(f"Instagram: processing ({int(time.time() - t0)} s)...")
        time.sleep(poll_every)


def _upload_file(ig: str, params: dict, short: Path, tok: str, log, retry_wait: float) -> str:
    """Send the file itself to Instagram (no song). Returns the container."""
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
            container = _graph("POST", f"{ig}/media", params={**params, "upload_type": "resumable"})["id"]
        log("Instagram: uploading video..." if attempt == 0 else f"Instagram: upload retry {attempt}...")
        r = send(container)
        if r.status_code < 400:
            break
        if attempt < 2:
            time.sleep(retry_wait)
    if r.status_code >= 400:
        raise RuntimeError(f"Instagram upload failed after 3 tries: {r.text[:300]}. The file itself is fine. "
                           "If Instagram removed this clip before, it may refuse it again; try another Short.")
    return container


def _fetched_by_instagram(ig: str, params: dict, short: Path, tok: str, log, poll_every: float, max_wait: float,
                          retry_wait: float, note: str) -> str:
    """Let Instagram download the video through a temporary link (the only way a song gets attached).
    Returns the container, ready to publish."""
    for attempt in range(3):
        with tunnel.public_link(short, log) as link:
            log("Instagram: fetching the video..." if attempt == 0 else f"Instagram: fetch retry {attempt}...")
            try:
                container = _graph("POST", f"{ig}/media", params={**params, "video_url": link})["id"]
            except RuntimeError as exc:                      # e.g. the song is refused: no use trying again
                raise RuntimeError(f"{exc}{note}") from exc
            try:
                _wait_ready(container, tok, log, poll_every, max_wait, note)
                return container                             # Instagram has the video: the link can close
            except _ProcessingFailed:
                if attempt == 2:
                    raise
        time.sleep(retry_wait)


def _song_linked(media_id: str, tok: str, log, poll_every: float) -> bool | None:
    """Does the published Reel carry a song ("audio_id")? None = couldn't ask."""
    answered = False
    for attempt in range(4):
        if attempt:
            time.sleep(poll_every)
        log("Instagram: checking the song on the Reel...")
        try:
            r = _graph("GET", media_id, params={"fields": "audio_id", "access_token": tok})
        except Exception:
            continue
        if r.get("audio_id"):
            return True
        answered = True
    return False if answered else None


def instagram_upload(short: Path, caption: str, thumb_offset_ms: int | None = None, log=lambda m: None,
                     poll_every: float = 15.0, max_wait: float = 900.0, retry_wait: float = 20.0,
                     audio: dict | None = None) -> dict:
    """Without a song the file is uploaded. audio: a clean_audio() song to attach; Instagram then has to fetch
    the video itself (see tunnel.py). If Instagram refuses the song, the post fails (it is not sent without it).
    "song_linked" in the result says whether the published Reel really carries one."""
    c = _read("instagram.json")
    if not c:
        raise RuntimeError("Instagram is not connected")
    tok, ig = c["page_token"], c["ig_user_id"]
    if audio and audio.get("kind") == "original_sound":
        # seen live: such a Reel is published, but not linked to the sound; better not to post it at all
        raise RuntimeError(f'Instagram does not link a Reel to an original sound ("{audio["title"]}"). Nothing was '
                           "posted: choose a Music song (or paste its link) on the Short, then post again.")
    params = {"media_type": "REELS", "caption": caption[:2200], "access_token": tok}
    if thumb_offset_ms is not None:
        params["thumb_offset"] = str(int(thumb_offset_ms))
    if audio:
        params["audio_configuration"] = json.dumps({"audio_id": audio["id"], "audio_volume": audio["music_volume"],
                                                    "video_volume": audio["video_volume"]})
        note = f' (The song "{audio["title"]}" was attached. If this keeps failing, choose another song or None.)'
        container = _fetched_by_instagram(ig, params, short, tok, log, poll_every, max_wait, retry_wait, note)
    else:
        container = _upload_file(ig, params, short, tok, log, retry_wait)
        _wait_ready(container, tok, log, poll_every, max_wait, "")
    media_id = _graph("POST", f"{ig}/media_publish", params={"creation_id": container, "access_token": tok})["id"]
    link = None
    try:
        link = _graph("GET", media_id, params={"fields": "permalink", "access_token": tok}).get("permalink")
    except Exception:
        pass
    out = {"id": media_id, "url": link}
    if audio:
        out["song_linked"] = _song_linked(media_id, tok, log, poll_every)
    return out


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
    note = ""
    if it["platform"] == "youtube":
        title = texts.get("yt_title") or m.get("hook") or "Stream highlight"
        res = youtube_upload(d / "short.mp4", d / "cover.jpg", title, texts.get("yt_description") or "",
                             m.get("texts", {}).get("hashtags") or [], privacy=s.get("privacy", "public"),
                             publish_at=s.get("publish_at"), category=s.get("category", "gaming"), log=log)
        status = "scheduled" if res.get("publish_at") else "done"
    else:
        cover_ms = 1200 + int(round(float(m.get("intro_secs") or 0) * 1000))     # cover frame: after the intro
        song = clean_audio(m.get("ig_audio"))           # read now: the choice on the Short at posting time
        res = instagram_upload(d / "short.mp4", texts.get("ig_caption") or "", s.get("thumb_offset_ms", cover_ms),
                               log=log, **({"audio": song} if song else {}))
        status = "done"
        # written down, so "where is the song?" can be answered later
        if song:
            res = {**res, "song": song}
            name = f'“{song["title"]}”'
            note = {True: f" · song linked: {name} at volume {song['music_volume']}",
                    False: f" · ⚠ Instagram did not link the song {name}: check the Reel",
                    None: f" · sent with the song {name}, but the Reel could not be checked"}[res.get("song_linked")]
        else:
            note = " · no song was on this Short"
    _update(it["id"], status=status, result=res,
            message=("Posted" if status == "done" else "Scheduled on YouTube") + note, finished=time.time())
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
