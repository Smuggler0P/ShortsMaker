"""Safety scan: detection rules, event merging, webcam/game clipping, blur filter graph, and a real ffmpeg
render (colour checked, so the blur never tints the rest of the picture)."""
import subprocess

import numpy as np

import safety
from tools import FFMPEG


def test_merge_groups_and_pads():
    boxes = [(1.0, 100, 100, 200, 200), (1.5, 110, 100, 210, 200), (5.0, 400, 300, 500, 400)]
    ev = safety.merge(boxes, 960, 540)
    assert len(ev) == 2 and ev[0]["t0"] < 1.0 and ev[0]["t1"] > 1.5 and ev[1]["t0"] > 4
    x, y, w, h = ev[0]["box"]
    assert x < 100 / 960 and w > 110 / 960          # padded beyond the raw detection


def test_merge_bridges_a_missed_frame_but_not_a_long_gap():
    one = safety.merge([(1.0, 100, 100, 200, 200), (2.0, 100, 100, 200, 200)], 960, 540)
    assert len(one) == 1                              # frame at 1.5 s missed: blur must not flash off
    two = safety.merge([(1.0, 100, 100, 200, 200), (4.0, 100, 100, 200, 200)], 960, 540)
    assert len(two) == 2


def test_merge_keeps_separate_objects_separate():
    # a small box and a far-away one at the same time must not become one giant box over everything
    ev = safety.merge([(1.0, 10, 10, 60, 60), (1.0, 800, 400, 860, 460)], 960, 540)
    assert len(ev) == 2 and all(e["box"][2] < 0.2 for e in ev)


def test_merge_caps_box_count():
    boxes = [(i * 2.0, 10, 10, 50, 50) for i in range(200)]
    assert len(safety.merge(boxes, 960, 540)) <= safety.MAX_BOXES


def test_detection_rules():
    dets = [{"class": "MALE_GENITALIA_EXPOSED", "score": 0.31, "box": [100, 300, 40, 40]},   # CGI: low score
            {"class": "BELLY_EXPOSED", "score": 0.75, "box": [400, 200, 100, 80]},
            {"class": "BELLY_EXPOSED", "score": 0.3, "box": [700, 200, 100, 80]},            # too unsure
            {"class": "FACE_MALE", "score": 0.9, "box": [0, 0, 50, 50]},
            {"class": "FEMALE_BREAST_COVERED", "score": 0.9, "box": [0, 0, 50, 50]}]
    b = safety.boxes_from_detections(dets)
    assert len(b) == 2
    gx0, gy0, gx1, gy1 = b[1]
    assert gy0 == 200 and gy1 > 200 + 80 * 2      # belly box extended down over the hips/groin
    assert gx0 < 400 and gx1 > 500


def test_mic_under_a_face_is_not_genitals():
    # real case: a preacher's stick microphone right under his face, scored as MALE_GENITALIA_EXPOSED 0.54
    mic = [{"class": "FACE_FEMALE", "score": 0.77, "box": [340, 131, 194, 181]},
           {"class": "MALE_GENITALIA_EXPOSED", "score": 0.54, "box": [389, 269, 135, 207]}]
    assert safety.boxes_from_detections(mic) == []
    # a weak hit with no bare skin around it is ignored too
    assert safety.boxes_from_detections([{"class": "BUTTOCKS_EXPOSED", "score": 0.25, "box": [0, 0, 50, 50]}]) == []
    # GTA full-frontal: face on top, bare belly, genitals far below -> still blurred
    nude = [{"class": "FACE_MALE", "score": 0.6, "box": [400, 50, 80, 90]},
            {"class": "BELLY_EXPOSED", "score": 0.39, "box": [380, 230, 140, 110]},
            {"class": "MALE_GENITALIA_EXPOSED", "score": 0.31, "box": [420, 360, 60, 70]}]
    assert len(safety.boxes_from_detections(nude)) == 1
    # genitals at a face WITH bare skin around (oral scene): blurred, and the box covers the face too
    oral = [{"class": "FACE_FEMALE", "score": 0.8, "box": [300, 100, 120, 130]},
            {"class": "MALE_GENITALIA_EXPOSED", "score": 0.4, "box": [330, 200, 60, 60]},
            {"class": "BELLY_EXPOSED", "score": 0.6, "box": [300, 300, 200, 120]}]
    boxes = safety.boxes_from_detections(oral)
    g = [b for b in boxes if b[1] <= 100]                      # the genital box grown up over the face
    assert g and g[0][0] <= 300 and g[0][3] >= 260


def test_clip_to_regions_keeps_blur_off_the_webcam():
    cam, game = [0.75, 0.05, 0.98, 0.3], [0.0, 0.0, 1.0, 1.0]
    big = [{"t0": 1, "t1": 2, "box": [0.36, 0.08, 0.64, 0.92]}]      # game blur reaching into the webcam
    out = safety.clip_to_regions(big, [cam, game])
    x, y, w, h = out[0]["box"]
    assert x + w <= 0.75 + 1e-6 or y >= 0.3 - 1e-6                  # no overlap with the webcam any more
    hand = [{"t0": 1, "t1": 2, "box": [0.7, 0.1, 0.2, 0.3]}]          # a "hit" on the streamer's hand
    assert safety.clip_to_regions(hand, [cam, game]) == []            # dropped: the webcam is never auto-blurred
    kept = safety.clip_to_regions(hand, [cam, game], drop_cam=False)
    x, y, w, h = kept[0]["box"]
    assert x >= 0.75 and y + h <= 0.3 + 1e-6                          # if kept, it stays inside the webcam


def test_suspects_need_a_sustained_high_score():
    flick = [(i * 0.5, 0.9 if i == 4 else 0.1) for i in range(20)]     # one noisy frame: ignored
    assert safety.suspects(flick) == []
    scene = [(i * 0.5, 0.8 if 6 <= i <= 12 else 0.1) for i in range(20)]
    s = safety.suspects(scene)
    assert len(s) == 1 and s[0]["t0"] <= 3.0 and s[0]["t1"] >= 6.0 and s[0]["score"] >= 0.8


def test_blur_chain_labels():
    g, labels = safety.blur_chain([{"t0": 1, "t1": 2, "box": [0.1, 0.1, 0.2, 0.2]}], 1920, 1080, n_out=3)
    assert labels == ["sv0", "sv1", "sv2"] and "enable='between(t,1,2)'" in g and "split=3" in g
    assert safety.blur_chain([], 1920, 1080)[0] == ""


def test_auto_and_manual_chains_share_one_graph(tmp_path):
    ev = [{"t0": 0.5, "t1": 1.5, "box": [0.1, 0.1, 0.3, 0.3]}]
    a, la = safety.blur_chain(ev, 640, 360, "0:v", 1, fps=10)
    b, lb = safety.blur_chain(ev, 640, 360, la[0], 1, fps=10, prefix="m")
    out = tmp_path / "o.mp4"
    subprocess.run([str(FFMPEG), "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=10:duration=2",
                    "-filter_complex", f"{a};{b};[{lb[0]}]format=yuv420p[v]", "-map", "[v]", "-t", "2", str(out)], check=True)
    assert out.stat().st_size > 1000


def test_blur_applies_only_in_window_and_box(tmp_path):
    src = tmp_path / "in.mp4"
    subprocess.run([str(FFMPEG), "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=640x360:rate=10:duration=4", "-pix_fmt", "yuv420p", str(src)], check=True)
    ev = [{"t0": 1.0, "t1": 2.0, "box": [0.25, 0.25, 0.4, 0.4]}, {"t0": 3.0, "t1": 3.5, "box": [0.0, 0.0, 0.1, 0.1]}]
    g, labels = safety.blur_chain(ev, 640, 360, n_out=1, fps=10)
    out = tmp_path / "out.mp4"
    subprocess.run([str(FFMPEG), "-loglevel", "error", "-y", "-i", str(src), "-filter_complex",
                    g + f";[{labels[0]}]format=yuv420p[v]", "-map", "[v]", "-t", "4", str(out)], check=True)

    def frame(path, t):
        raw = subprocess.run([str(FFMPEG), "-loglevel", "error", "-ss", str(t), "-i", str(path), "-frames:v", "1",
                              "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(360, 640, 3).astype(float)
    box = (slice(100, 220), slice(170, 400))
    assert abs(frame(src, 0.5) - frame(out, 0.5)).mean() < 2.5             # untouched outside the window
    assert abs(frame(src, 1.5)[box] - frame(out, 1.5)[box]).mean() > 8     # blurred inside it
    assert abs(frame(src, 1.5)[:60] - frame(out, 1.5)[:60]).mean() < 2.5   # only inside the box (colour too)
    assert abs(frame(src, 1.5)[300:] - frame(out, 1.5)[300:]).mean() < 2.5
