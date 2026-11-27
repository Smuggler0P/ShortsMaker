# ShortsMaker

**Turn StreamClipper highlights into ready-to-post YouTube Shorts & Instagram Reels.**

ShortsMaker takes highlight timestamps from **[StreamClipper](https://github.com/Smuggler0P/StreamClipper)** and produces vertical `1080×1920` videos with smart webcam/gameplay layouts, word-by-word animated captions, AI or template hooks, cover images, and ready-to-paste titles, descriptions, and hashtags. It can also publish directly to YouTube and Instagram—only when you click **Post** or explicitly enable auto-posting.

> **Branch:** `Himanshu`

---

## Quick Start (Windows 10/11)

### 1. Prerequisites
- **Python 3.12** — download from [python.org](https://www.python.org/downloads/) (check **Add `python.exe` to PATH** during installation).
- **Git** (if cloning from GitHub).
- **Hardware note:** Video rendering uses Intel Quick Sync when available, and falls back to CPU automatically.

### 2. Get the Code
```bash
git clone -b Himanshu https://github.com/Smuggler0P/ShortsMaker.git
cd ShortsMaker
```

> **Tip:** Place this folder next to your StreamClipper folder (e.g., `D:\Tools\StreamClipper` and `D:\Tools\ShortsMaker`). ShortsMaker automatically reads results from `..\StreamClipper\data`, or you can set the `STREAMCLIPPER_DATA` environment variable to a custom path.

### 3. One-Time Setup
Double-click **`setup.bat`**.

This creates a local `.venv`, installs the exact dependencies from `requirements.txt`, and downloads the required models (~600 MB: `faster-whisper` *small* for captions, YuNet face detector, and NudeNet classifier).

### 4. Launch the App
Double-click **`run.bat`** and open:

```text
http://127.0.0.1:18410
```

If StreamClipper is running on port `18400`, its results page includes a **Make Shorts →** link that opens the same stream directly in ShortsMaker.

---

## Workflow

1. **Pick a stream:** Analyzed streams from StreamClipper appear automatically (or import a StreamClipper JSON export).
2. **Select clips:** Choose **Top 3**, **Top 5**, **Top 10**, or pick individual clips. Only selected clips are downloaded and rendered.
3. **Make Shorts & review:** Customize the hook text, layout, start/end trim, webcam/game crop boxes, caption words, and titles, then click **Re-render**.

Finished files are saved in `output/<video_id>/<clip>/`:
- `short.mp4` — rendered vertical video
- `cover.jpg` — cover thumbnail
- `youtube.txt` & `instagram.txt` — ready-to-paste titles, captions, credits, and hashtags
- `meta.json` & `frame.jpg` — clip metadata and reference frame for the crop editor

---

## How Each Short Is Built

| Step | What Happens | Typical Time |
|---|---|---|
| **1. Smart Download** | Fetches only the clip window (+3 s padding) at up to 1080p with original-language audio using `sidx` byte-range requests across 6 connections (falls back to `yt-dlp --download-sections`). | ~5–10 s |
| **2. Layout Detection** | Samples 16 frames to locate the stationary streamer webcam vs. moving game frames and strips black letterbox bars. Automatically picks `face`, `split` (`game_top`), or `game` (`blur_fit`). | ~2–4 s |
| **3. Word Captions** | Runs `faster-whisper` (`small`) for word-level timestamps—English for English streams, or Roman Hinglish for Indian languages—while collapsing repeated-word loops. | ~10–30 s |
| **4. Render** | Builds an `ffmpeg` filter graph with `libass` captions (Anton / Poppins fonts, active word highlighted by emotion color), Intel Quick Sync encoding, and `-14 LUFS` audio normalization. | ~5–13 s |
| **5. Safety Scan** | Scans 2 frames/s locally with NudeNet (no internet) and blurs detected exposed areas inside the game or webcam region. Uncheck **Blur nudity** to disable. | ~10–15 s |
| **6. Cleanup** | Deletes the temporary downloaded source video so only the finished Short remains. | — |

Re-rendering after an edit reuses the saved layout and transcript (~20 s).

### Layouts & Crop Editor
Available layouts: `game_top` (default with webcam), `cam_top`, `game_fit`, `face` (smooth 9:16 face-tracking), `blur_fit` (default without webcam), and `center`.

Click **Adjust webcam / game…** to drag crop boxes manually. Check **Remember for this channel** to save the layout in `data/layouts/<channel_id>.json` for future clips.

### Manual Blur Tool (Safety Net)
Automated nudity scans can miss dark or CGI scenes. On any Short, click **Blur…** to scrub to a moment, drag a blur box (or select *Whole top half* / *Whole frame*), set start/end times, and click **Re-render with these blurs**. The editor also surfaces *Check these moments* and *Auto-blurred* markers for quick review.

---

## AI Writer (Gemini, Optional) & Template Fallback

### Gemini API Integration
Add a free-tier Gemini API key under **Posting accounts → AI writer** (from [Google AI Studio](https://aistudio.google.com/apikey); stored locally in `secrets\gemini.json`).

Gemini analyzes the clip's transcript, top chat lines, viewer comments, channel history, and your style preferences to generate **5 hook options**, a **YouTube title**, a **description**, an **Instagram caption**, and **hashtags** (credit lines and stream links are always added by ShortsMaker).

- **Channel Hook Style:** Configure hook types (`curiosity`, `reaction`, `quote`, `chat`, `funny`, `shock`, `question`, `roast`), custom instructions, favorite hooks, banned words, longest hook, fixed hashtags for YouTube and (max 5) for Instagram, and hashtags never to use, per channel.
- **Learn from Channel History:** Reads public Shorts/videos and top tags via `yt-dlp` (cached for 7 days in `data/research/`), plus up to 3 reference channels.
- **Automatic Model Fallback:** If a Gemini model hits a quota limit, server error, timeout, or fails quality checks, ShortsMaker automatically falls back through other available models (within a 90 s budget per Short) before falling back to the built-in template writer.
- **Visual Context (Optional):** Enable **Let Gemini see 3 frames** to send 3 safe/blurred frames for extra context.

### Template Writer (Offline Backup)
When Gemini is off or unavailable, ShortsMaker builds hooks from timestamped viewer comments, shouted streamer quotes, chat spam patterns, and emotion-matched English/Hinglish templates—filtering slurs by default (with a per-Short **Spicy 🥵** toggle) and avoiding repeats via `data/text_history.json`.

---

## How a Short Starts
Most viewers swipe away in the first seconds, so by default (step 2, all can be switched off):
* **Start close to the key moment:** a new Short begins about 5 s before it and is at most 30 s long (at least
  15 s; 10 s after the moment are always kept). A re-render keeps the times you gave it.
* **Teaser:** 1.5 s of the moment play first, then the clip, with a short white flash between them.

---

## Titles and Hashtags
Gemini is asked for titles that say what happens. A generic title ("... Ka Reaction Dekho") or one almost like an
earlier one is **held** in an automatic batch, with a Yes / No question.

Each channel's style has **fixed hashtags for YouTube** and **for Instagram**. They are used exactly as typed; free
places (`#shorts` / `#reels` plus 4) get tags for the clip, without ones that fit every video (`viral`,
`trending`...). Instagram gets at most 5: with 5 fixed ones, `#reels` is left out. An older "always use" list is
copied into both fields. Saved tags apply to new Shorts and to **New hooks & titles**.

No hashtag appears twice on a post: a clip tag equal to a fixed one is skipped (its place goes to another tag), and
titles and caption lines carry none, so `#shorts` is only on the description's hashtag line.

---

## Posting to YouTube & Instagram

Nothing is ever uploaded without your action—either clicking **Post** on a Short or enabling **After rendering, post automatically** (with confirmation). If Gemini fails during an auto-post batch, the Short is held for your approval.

| Platform | What Is Sent | Scheduling & Limits |
|---|---|---|
| **YouTube Shorts** | MP4, title, description, tags, Gaming category, `cover.jpg` thumbnail | Native YouTube `publishAt` scheduling (works even when your PC is off). Up to 100 uploads/day. |
| **Instagram Reels** | MP4 and Instagram caption with hashtags | Uses ShortsMaker's local queue (**app must stay running** until scheduled time). Up to 100 posts/day. |

**Limits** (under *Posting queue*, per platform; default 2 a day, 4 h apart) apply to every post. A post that doesn't fit, or was missed while the app was closed, moves to the next free time.

### One-Time Account Setup
- **YouTube:** Create a project in [Google Cloud Console](https://console.cloud.google.com/), enable **YouTube Data API v3**, configure an External OAuth consent screen (publish the app so tokens don't expire every 7 days), download a **Desktop app** OAuth client JSON to `secrets\client_secret.json`, and connect via **Posting accounts → Connect YouTube**.
- **Instagram:** Ensure your account is **Business or Creator** linked to a **Facebook Page**. Create a Business app in [Meta for Developers](https://developers.facebook.com/apps/) with **Facebook Login for Business**, generate a User token in [Graph API Explorer](https://developers.facebook.com/tools/explorer/) (`instagram_basic`, `instagram_content_publish`, `pages_show_list`, `pages_read_engagement`, `business_management`), and paste your App ID, App Secret, and token into **Posting accounts → Connect Instagram**.

All credentials stay in `secrets\` (ignored by Git) and can be removed anytime with **Disconnect**.

---

## Running Tests

```bash
.venv\Scripts\python -m pytest tests
```

Runs 69 offline tests covering segment-index parsing, layout crop geometry, webcam detection, caption cleanup, hook/hashtag generation, API safety, nudity blur rules and `ffmpeg` rendering, channel style, Gemini model fallback, held auto-posts, and mock YouTube/Instagram uploads.

---

## Planned Features
- Dynamic zoom-in at peak moments
- Sound effects and background music support
- Live face tracking for split-layout webcams
- Analytics sync (views and likes) back into the app

---

## Credits
- Bundled fonts in `fonts/`: **Anton** and **Poppins** (Google Fonts, SIL Open Font License 1.1 — see `fonts/OFL-*.txt`).
