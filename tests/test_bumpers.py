"""Optional intro / outro: both, one or none; upload safety; where the clip sits in the finished file."""
import json
import shutil
import subprocess

import av
import pytest

import bumpers
import meta
import pipeline
import publish
import render
import style
from tools import FFMPEG


@pytest.fixture(autouse=True)
def tmp_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(bumpers, "DIR", tmp_path / "bumpers")
    monkeypatch.setattr(pipeline, "OUTPUT", tmp_path / "output")
    monkeypatch.setattr(pipeline, "WORK", tmp_path / "work")
    monkeypatch.setattr(style, "STYLE_DIR", tmp_path / "styles")
    monkeypatch.setattr(meta, "_HIST_FILE", tmp_path / "history.json")
    monkeypatch.setattr(publish, "SECRETS", tmp_path / "secrets")
    monkeypatch.setattr(publish, "QUEUE_FILE", tmp_path / "queue.json")
    (tmp_path / "bumpers").mkdir()


def ff(*args):
    subprocess.run([str(FFMPEG), "-loglevel", "error", "-y", *map(str, args)], check=True)


def video(path, secs, size="640x360", color=None, sound=True):
    src = f"color=c={color}:s={size}:r=30:d={secs}" if color else f"testsrc2=s={size}:r=30:d={secs}"
    audio = ["-f", "lavfi", "-i", f"sine=f=440:d={secs}", "-c:a", "aac"] if sound else []
    ff("-f", "lavfi", "-i", src, *audio, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", path)
    return path


def picture(path, color):
    ff("-f", "lavfi", "-i", f"color=c={color}:s=501x333", "-frames:v", "1", path)
    return path


def info(path):
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        return {"w": v.width, "h": v.height, "secs": c.duration / 1_000_000, "audio": bool(c.streams.audio)}


def centre(path, at):
    """(r, g, b) in the middle of the frame shown at `at` seconds."""
    with av.open(str(path)) as c:
        for frame in c.decode(video=0):
            if frame.time >= at:
                img = frame.to_ndarray(format="rgb24")
                return tuple(int(x) for x in img[img.shape[0] // 2, img.shape[1] // 2])
    raise AssertionError(f"no frame at {at}")


def is_red(p):
    return p[0] > 180 and p[1] < 80 and p[2] < 80


def is_blue(p):
    return p[2] > 180 and p[0] < 80 and p[1] < 80


def test_only_plain_file_names_are_accepted():
    for bad in ("", None, "../x.mp4", "a/b.mp4", "C:\\x.mp4", ".hidden.mp4", "x.exe", "x", "50%.png"):
        assert bumpers.valid_name(bad) == ""
    for good in ("my intro (1).MP4", "outro.png", "इंट्रो.jpg"):
        assert bumpers.valid_name(good) == good
    assert bumpers.path_of("") is None
    with pytest.raises(ValueError):
        bumpers.path_of("gone.mp4")


def test_join_intro_and_outro(tmp_path):
    body = video(tmp_path / "body.mp4", 2, "1080x1920", color="green")
    intro = video(tmp_path / "my intro (1).mp4", 1.5, color="red", sound=False)     # other shape, silent
    outro = picture(tmp_path / "end.png", "blue")                                   # a picture
    out = tmp_path / "out.mp4"
    assert bumpers.join(body, 2.0, intro, outro, out) == {"intro_secs": 1.5, "outro_secs": bumpers.IMAGE_SECS}
    i = info(out)
    assert (i["w"], i["h"], i["audio"]) == (1080, 1920, True)
    assert abs(i["secs"] - 5.5) < 0.15
    assert is_red(centre(out, 0.7))
    mid = centre(out, 2.5)
    assert mid[1] > 90 and mid[0] < 80
    assert is_blue(centre(out, 4.5))


@pytest.mark.parametrize("which", ["intro", "outro"])
def test_join_just_one(tmp_path, which):
    body = video(tmp_path / "body.mp4", 2, "1080x1920", color="green", sound=False)
    extra = video(tmp_path / "x.mp4", 1, color="red")
    out = tmp_path / "out.mp4"
    got = bumpers.join(body, 2.0, extra if which == "intro" else None, extra if which == "outro" else None, out)
    other = "outro" if which == "intro" else "intro"
    assert abs(got[f"{which}_secs"] - 1.0) < 0.1 and got[f"{other}_secs"] == 0
    assert abs(info(out)["secs"] - 3.0) < 0.15
    assert is_red(centre(out, 0.5 if which == "intro" else 2.5))
    assert not is_red(centre(out, 2.0 if which == "intro" else 0.5))


def test_long_video_is_cut(tmp_path, monkeypatch):
    monkeypatch.setattr(bumpers, "MAX_SECS", 1.0)
    body = video(tmp_path / "body.mp4", 1, "1080x1920")
    long = video(tmp_path / "long.mp4", 4, color="red")
    out = tmp_path / "out.mp4"
    assert bumpers.join(body, 1.0, long, None, out)["intro_secs"] == 1.0
    assert abs(info(out)["secs"] - 2.0) < 0.15


def test_upload_and_checks(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import app as appmod
    monkeypatch.setattr(appmod, "STREAMCLIPPER_DATA", tmp_path / "sc")
    monkeypatch.setattr(appmod, "IMPORTS", tmp_path / "imports")
    client = TestClient(appmod.app, base_url="http://127.0.0.1:18410")
    png = picture(tmp_path / "p.png", "blue").read_bytes()
    raw = {"Content-Type": "application/octet-stream"}

    def up(name, data, headers=raw):
        return client.post("/api/bumpers", params={"name": name}, content=data, headers=headers)
    assert up("logo.png", png).json()["name"] == "logo.png"
    assert up("logo.png", png).json()["name"] == "logo (2).png"              # never replaces a file
    assert up("..\\..\\evil.png", png).json()["name"] == "evil.png"          # stays in the folder
    assert up("fake.mp4", b"not a video").status_code == 400
    assert up("run.exe", png).status_code == 400
    assert up("empty.png", b"").status_code == 400
    assert up("x.png", png, {"Content-Type": "text/plain"}).status_code == 415
    assert client.post("/api/make", content=b"{}", headers=raw).status_code == 415   # only the upload takes bytes
    monkeypatch.setattr(bumpers, "MAX_BYTES", 10)
    assert up("big.png", png).status_code == 400
    assert [f["name"] for f in client.get("/api/bumpers").json()["files"]] == ["evil.png", "logo (2).png", "logo.png"]
    assert sorted(p.name for p in bumpers.DIR.iterdir()) == ["evil.png", "logo (2).png", "logo.png"]   # no leftovers

    res = {"video": {"id": "abcdefghijk", "title": "T", "channel": "C"}, "clips": [{"rank": 1, "start": 10, "end": 40}]}
    assert client.post("/api/import", json={"result": res}).status_code == 200
    r = client.post("/api/make", json={"video_id": "abcdefghijk", "keys": ["r01_0h00m10s"],
                                       "options": {"intro": "gone.mp4"}})
    assert r.status_code == 400 and "gone.mp4" in r.json()["detail"]
    assert appmod.Options(intro="../../x.mp4", outro="logo.png").clean()["intro"] == ""
    assert appmod.Options().clean()["outro"] == ""


def test_short_with_and_without_bumpers(tmp_path, monkeypatch):
    source = video(tmp_path / "source.mp4", 13, color="green")
    # render finds the fonts by a relative path: they must be on the same drive as the (temporary) work folder
    shutil.copytree(render.FONTS, tmp_path / "fonts")
    monkeypatch.setattr(render, "FONTS", tmp_path / "fonts")

    def fetched(url, s, e, work, log=None):
        return {"video": str(source), "video_t0": s, "audio": None, "audio_t0": s, "width": 640, "height": 360,
                "fps": 30, "method": "test", "seconds": 0, "bytes": 0, "info": {}}
    monkeypatch.setattr(pipeline, "fetch_clip", fetched)
    video(bumpers.DIR / "in.mp4", 1, color="red")
    picture(bumpers.DIR / "out.png", "blue")
    who = {"id": "abcdefghijk", "title": "T", "channel": "C", "url": "u"}
    clip = {"rank": 1, "start": 10.0, "end": 23.0, "cause": 18.0, "det": {"kind": "game", "game": [0, 0, 1, 1]}}
    opts = {"layout": "center", "captions": False, "hook": False, "safety": False, "ai": False, "tight_start": False,
            "teaser": True, "intro": "in.mp4", "outro": "out.png"}

    m = pipeline.make_short(who, clip, opts, lambda msg: None)
    short = pipeline.out_dir(who["id"], m["key"]) / "short.mp4"
    assert m["lead"] == 1.5 and abs(m["intro_secs"] - 1.0) < 0.1 and m["outro_secs"] == 2.0
    assert abs(m["duration"] - (13 + 1.5 + m["intro_secs"] + 2.0)) < 0.02
    assert abs(info(short)["secs"] - m["duration"]) < 0.2
    assert is_red(centre(short, 0.5)) and is_blue(centre(short, m["duration"] - 1.0))
    cover = av.open(str(short.with_name("cover.jpg")))
    pixel = next(cover.decode(video=0)).to_ndarray(format="rgb24")[960, 540]
    cover.close()
    assert pixel[1] > 90 and pixel[0] < 80            # the cover shows the Short, not the intro
    assert json.loads(short.with_name("meta.json").read_text(encoding="utf-8"))["opts"]["intro"] == "in.mp4"

    # a new Short gets the batch's Instagram song; the Short's own later choice survives a re-render
    assert m["ig_audio"] is None
    pipeline.set_audio(who["id"], m["key"], {"id": "7", "title": "own"})

    # re-render without them: both are gone again
    m = pipeline.make_short(who, {**clip, "key": m["key"]},
                            {**opts, "intro": "", "outro": "", "ig_audio": {"id": "1", "title": "batch"}},
                            lambda msg: None)
    assert m["ig_audio"]["title"] == "own"
    assert (m["intro_secs"], m["outro_secs"]) == (0, 0)
    assert abs(info(short)["secs"] - 14.5) < 0.2
    assert not is_red(centre(short, 0.5))
    assert not (tmp_path / "work" / f"{who['id']}_{m['key']}").exists()


def test_instagram_cover_frame_is_after_the_intro(tmp_path, monkeypatch):
    d = tmp_path / "output" / "v" / "k"
    d.mkdir(parents=True)
    got = []
    monkeypatch.setattr(publish, "instagram_upload",
                        lambda short, cap, off, log: got.append(off) or {"id": "M", "url": "u"})
    for meta_json in ({"texts": {}, "intro_secs": 2.0}, {"texts": {}}):      # new Short, and one made before
        (d / "meta.json").write_text(json.dumps(meta_json), encoding="utf-8")
        publish._post_one({"id": "1", "video_id": "v", "key": "k", "platform": "instagram"},
                          tmp_path / "output", lambda *a: None)
    assert got == [3200, 1200]
