# ShortsMaker

Turns StreamClipper's highlight timestamps into vertical **YouTube Shorts / Instagram Reels**
(1080×1920) with a gameplay/webcam layout, word-by-word captions, a hook line, a cover image
and ready-to-paste titles, descriptions and hashtags. It can post to YouTube and Instagram, but only
when you press **Post** (or switch auto-posting on yourself).

## Setup (once, Windows)
1. Install **Python 3.12** from https://www.python.org/downloads/ (tick *Add python.exe to PATH*).
2. Put this folder next to your StreamClipper folder, e.g. `D:\Tools\StreamClipper` and
   `D:\Tools\ShortsMaker`. ShortsMaker reads StreamClipper's results from `..\StreamClipper\data`
   (or set the `STREAMCLIPPER_DATA` environment variable to another folder).
3. Double-click **`setup.bat`**. It creates `.venv` inside this folder, installs the exact package
   versions from `requirements.txt` and downloads the models (~600 MB: Whisper *small* for captions,
   the YuNet face detector, the NudeNet classifier). Takes a few minutes.
4. Optional, for posting: connect your own YouTube / Instagram accounts (see *Posting* below). The
   keys are stored only in `secrets\` on your PC, which is never committed.

Needs Windows 10/11. Rendering uses Intel Quick Sync if available, otherwise the CPU.

## Run
Double-click `run.bat`, which opens http://127.0.0.1:18410. StreamClipper runs on port 18400.
Its results page has a **Make Shorts →** link that opens the same stream here.

1. **Pick a stream.** Every stream analyzed in StreamClipper is listed automatically
   (from `..\StreamClipper\data`; change it with the `STREAMCLIPPER_DATA` env var). You can also
   import a StreamClipper JSON export.
2. **Choose clips.** Use Top 3 / Top 5 / Top 10, or tick any clips. Only the chosen clips are
   downloaded and rendered.
3. **Make Shorts**, then review each one. You can change the hook text, layout and start/end time,
   adjust the webcam and game boxes, fix caption words, and edit the titles. Press Re-render.

Output: `output/<video_id>/<clip>/` holds `short.mp4`, `cover.jpg`, `youtube.txt`,
`instagram.txt`, `meta.json` and `frame.jpg` (a still used by the crop editor).

## How a Short is made
| Step | What happens | Time (this laptop) |
|---|---|---|
| Download | Only the clip window plus 3 s of padding: up to 1080p video and original-language audio. The `sidx` segment index is read and the bytes are fetched over 6 connections. Falls back to `yt-dlp --download-sections`. | ~5–10 s |
| Layout | 16 frames. The streamer's face is the one that stays in place (game faces move). Big face means **face** (just chatting); small face means **split** (webcam overlay, box found from borders that never move); no face means **game**. Black letterbox bars are cut. | ~2–4 s |
| Captions | faster-whisper `small` with word timings. English streamer: English. Indian languages: **Roman Hinglish** (English mode with a Hinglish prompt, which reads far better than Devanagari or a translation). Temperature fallback is off (5× faster on screaming). Repeated-word loops are collapsed. | ~10–30 s |
| Render | ffmpeg filter graph, captions burned in with libass (Anton / Poppins fonts, active word in the emotion's colour), Intel Quick Sync encoding, audio normalized to −14 LUFS. | ~5–13 s |
| Safety scan | Runs alongside the steps above. 2 frames/s are checked by a local nudity detector (NudeNet, no internet). Exposed private parts are blurred. Because game/CGI genitals score low, a bare belly also blurs the hips/groin area under it. Blur boxes stay inside the game or the webcam, never both. A missed frame between two hits is bridged. Untick **Blur nudity** to switch it off. It's a safety net: still watch the Short before posting. | ~10–15 s, +5–10 s render when something is blurred |
| Clean up | The downloaded video is deleted. Only the finished Short stays. | |

### Blur by hand (the real safety net)
The auto scan **misses dark or CGI nudity** (tested: a dark shower scene and a torch-lit night scene got
no hits at all, even with NudeNet's 640 px model). On any Short, press **Blur…**: scrub to the moment,
drag a box on the video (or use *Whole top half* / *Whole frame*), set start and end, then **Add blur**.
Add as many as you need, then **Re-render with these blurs**. Boxes are drawn on the finished Short,
before the captions (so captions stay readable). Times are stored in stream seconds, so trimming keeps
them on the same moment. The editor also lists *Check these moments* (the frame classifier was unsure
for a second or more) and *Auto-blurred* spots, so you can jump straight to them.

Models: NudeNet `320n` (bundled with the `nudenet` package) for boxes, and
`models/nudenet_classifier_lite.onnx` (NudeNet v0 release asset, sha256 `cb4d9952…a2be`) for the
frame-level "check these moments" hints.

Re-rendering after an edit reuses the saved layout and transcript (~20 s).

### Layouts
`game_top` (default for webcam streams), `cam_top`, `game_fit` (whole 16:9 game on a blurred
background, webcam below), `face` (a 9:16 window that follows the face, with a dead zone and
easing so it doesn't jitter), `blur_fit` (default without a webcam), `center`.
**Adjust webcam / game…** lets you drag the boxes. With *Remember for this channel* ticked, every
clip from that channel uses them (`data/layouts/<channel_id>.json`).

### AI writer (Gemini, optional, free tier)
With a Gemini API key, Gemini first works out what happens in the clip, then writes 5 hook options, the
YouTube title, a description line, the Instagram line and hashtags. It uses the clip's transcript, the top
chat messages, the viewer comments, the channel's past titles and tags, your style, and the hooks already
used on the channel. The credit line and stream link are always added by ShortsMaker, never by the model.

**Hook & title style** (in step 2, saved per channel):
* Hook types (curiosity, reaction, quote, chat, funny, shock, question, roast), free instructions, hooks you
  like, fixed hashtags for YouTube and (max 5) for Instagram, hashtags never to use, banned words, longest hook.
* **Learn from past titles & tags:** the channel's public Shorts and videos with view counts, plus the tags of
  the most viewed ones, are read with yt-dlp and cached for 7 days (`data/research/`). Add up to 3 other
  channel links to learn from them too. **Study channel now** shows what was found.
* **Let Gemini see 3 frames** (off by default): sends pictures to Google, only when the safety scan found
  nothing to blur (or from the finished, blurred Short). Uses more quota.
* Each Short also has a **note** box for one-off wishes ("focus on the goal").

**When Gemini has problems,** the next model your key can use is tried:
| Problem | What happens |
|---|---|
| Usage limit | Next model. This one rests until its limit resets |
| Model not available | Next model, and the model list is reloaded |
| Google server error | One retry (if it failed quickly), then next model; it rests 5 min |
| No answer in time | Next model; it rests 5 min |
| Answer fails the checks (swearing, length, repeats, banned words) | One retry, then next model |
| API key refused or no internet | Templates at once |

All tries for one Short share a 90 s limit. If none works, the template writer below is used.

**Who wrote it:** every hook and text is labelled Gemini (with the model), Template, Viewer comment,
Streamer quote or You, and a template result says why. **Retry with Gemini** also tries resting models.
If a retry or **🔄 New hooks & titles** fails, earlier Gemini texts are kept. A re-render keeps the texts
(trimming the clip writes new ones).

Setup: [Google AI Studio → API keys](https://aistudio.google.com/apikey) → *Create API key* → in
ShortsMaker open **Posting accounts → AI writer** and paste it. The key is stored in
`secrets\gemini.json` only. The newest "Flash" model is used first (you can change it there). What is sent to
Google per Short: stream title, streamer name, the clip's transcript, top chat lines, viewer comments, past
titles and tags (public data) and your style notes; frames only if you switch them on. On the free tier
Google may use prompts to improve its products.

### Texts (template writer, the backup)
* **Hook options** come from what happened around the moment, best first: a timestamped viewer
  comment with likes ("DIHHH REVEAL ☠️"), a line the streamer shouted ("WHAT A GOAL!"), what chat
  spammed ("EVERYONE TYPED NIKO", 'CHAT SPAMMED "WTF"'), then a large template pool per emotion in
  English or Hinglish (with the streamer, the game and the chat subject). Each gets two emojis.
* **No repeats:** hooks and titles already used on the same channel (`data/text_history.json`) are
  pushed down, so a streamer's Shorts don't all say the same thing.
* **Clickbait YouTube title** ("Niko Made IShowSpeed Lose It 🚀"), a different first line for the
  **Instagram caption**, a credit line with a link to the moment, and hashtags from the stream title
  ("GTA VI" → #gta6, "REAL MADRID VS CELTA VIGO" → #realmadrid #celtavigo).
* **Clean by default:** swearing and slurs are filtered out. **Spicy 🥵** (per Short) switches to
  bolder lines and spicy emojis, and allows only mild words.
* On each Short: **🔄 New hooks & titles** writes a fresh set (avoiding the current one); the hook
  box ▾ lists 5 options; **Captions** turns the burned-in captions on/off. A new hook appears in the
  video after **Re-render**. Hooks you type yourself are always kept.

## How a Short starts
Most viewers swipe away in the first seconds, so by default (step 2, all can be switched off):
* **Start close to the key moment:** a new Short begins about 5 s before it and is at most 30 s long (at least
  15 s; 10 s after the moment are always kept). A re-render keeps the times you gave it.
* **Teaser:** 1.5 s of the moment play first, then the clip, with a short white flash between them.

## Titles and hashtags
Gemini is asked for titles that say what happens. A generic title ("... Ka Reaction Dekho") or one almost like an
earlier one is **held** in an automatic batch, with a Yes / No question.

Each channel's style has **fixed hashtags for YouTube** and **for Instagram**. They are used exactly as typed; free
places (`#shorts` / `#reels` plus 4) get tags for the clip, without ones that fit every video (`viral`,
`trending`...). Instagram gets at most 5: with 5 fixed ones, `#reels` is left out. An older "always use" list is
copied into both fields. Saved tags apply to new Shorts and to **New hooks & titles**.

No hashtag appears twice on a post: a clip tag equal to a fixed one is skipped (its place goes to another tag), and
titles and caption lines carry none, so `#shorts` is only on the description's hashtag line.

## Posting to YouTube & Instagram
**Limits** (under *Posting queue*, per platform; default 2 a day, 4 h apart) apply to every post. A post that
doesn't fit, or was missed while the app was closed, moves to the next free time.

Nothing is posted unless you press **Post** on a Short, or tick **After rendering, post
automatically** before making a batch. You confirm both. If Gemini is on but fails for a Short in an
automatic batch, that Short is **held**: a Yes / No box asks whether to post it with template text. A re-render
never posts by itself. Each Short remembers where it was posted
(with links), and posting the same Short twice needs an explicit "post again".

| | YouTube Shorts | Instagram Reels |
|---|---|---|
| What is sent | MP4, title, description, tags, Gaming category, "not made for kids", cover as thumbnail | MP4 and the Instagram caption (with hashtags) |
| How | YouTube Data API v3, resumable upload | Instagram API with **Facebook Login**: container → upload to `rupload.facebook.com` → wait until processed → publish |
| Scheduling | YouTube's own `publishAt`, so it goes public even when this PC is off | ShortsMaker's queue. **The app must be running** at the scheduled time. |
| Limits | 100 uploads/day | 100 posts/day (shown in the accounts panel) |

### One-time setup
**YouTube**
1. [Google Cloud Console](https://console.cloud.google.com/): create a project and enable **YouTube Data API v3**.
2. OAuth consent screen: External, add yourself as a test user, then **Publish app**. While the
   app is in "Testing", the sign-in expires every 7 days. Google shows an "unverified app" warning
   at sign-in. Click *Advanced → continue*; that's normal for a personal tool.
3. Credentials: OAuth client ID, type **Desktop app**. Download the JSON and save it as
   `secrets\client_secret.json`.
4. In ShortsMaker, open **Posting accounts → Connect YouTube** and sign in. The token is stored in
   `secrets\youtube_token.json`.

**Instagram**
1. The Instagram account must be **Business or Creator** and linked to a **Facebook Page**.
2. [Meta for Developers](https://developers.facebook.com/apps/): create an app (type Business) and
   add **Facebook Login for Business**. The app can stay in Development mode, since you're its admin.
3. [Graph API Explorer](https://developers.facebook.com/tools/explorer/): select your app and create a
   User token with `instagram_basic, instagram_content_publish, pages_show_list,
   pages_read_engagement, business_management`.
4. In ShortsMaker, open **Posting accounts → Connect Instagram** and paste the App ID, the App
   secret and that token. ShortsMaker swaps the token for a long-lived one, finds the Page and the
   Instagram account, and stores a Page token in `secrets\instagram.json`.

`secrets\` holds your login keys. Never share it, and don't commit it (it's in `.gitignore`).
"Disconnect" deletes the stored token.

## Not built yet (planned)
Zoom-in at the peak moment, sound effects and music,
live face tracking for the split layout's webcam, posting stats (views and likes) pulled back
into the app.

## Tests
`.venv\Scripts\python -m pytest tests` runs 69 offline tests: segment index parsing, crop geometry
for every layout, webcam-box search, caption clean-up, emoji hooks, hooks and hashtags, API safety,
the nudity blur (rules, region clipping, filter graphs, a real ffmpeg render), the channel style, Gemini model fallback, held auto-posts,
and posting against fake YouTube / Instagram servers (including the daily-upload-limit wait).

## Credits
Fonts in `fonts/`: Anton and Poppins (Google Fonts), SIL Open Font License 1.1, see the `OFL-*.txt`
files next to them.
