import json
import shutil
import subprocess

import pytest

from app.render import build_captions, render_clip

WORDS = [{"start": 10.0 + k * 0.5, "end": 10.4 + k * 0.5, "text": t}
         for k, t in enumerate("hello there {friend} this is a test.".split())]


def test_captions_are_timed_relative_to_clip_start():
    ass = build_captions(WORDS, 10.0, 14.0)
    dialogue = [l for l in ass.splitlines() if l.startswith("Dialogue")]
    assert dialogue[0].startswith("Dialogue: 0,0:00:00.00,")
    assert "HELLO THERE (FRIEND)" in dialogue[0]          # braces escaped, upper case
    assert all("{" not in l for l in dialogue)


def test_captions_ignore_words_outside_clip():
    ass = build_captions(WORDS, 12.0, 14.0)
    assert "HELLO" not in ass


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_render_makes_vertical_video(tmp_path):
    src = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=25",
                    "-f", "lavfi", "-i", "sine=frequency=440", "-t", "16", "-c:v", "libx264",
                    "-c:a", "aac", "-shortest", str(src)], check=True)
    out = render_clip(src, 10.0, 14.0, WORDS, tmp_path / "out" / "clip_01.mp4")
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height:format=duration",
                            "-of", "json", str(out)], capture_output=True, text=True, check=True)
    info = json.loads(probe.stdout)
    video = next(s for s in info["streams"] if "width" in s)
    assert (video["width"], video["height"]) == (1080, 1920)
    assert abs(float(info["format"]["duration"]) - 4.0) < 0.3
