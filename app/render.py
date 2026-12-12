"""Cut a clip, crop it to vertical 9:16 and burn in word-by-word captions with ffmpeg."""
import shutil
import subprocess
from pathlib import Path

WIDTH, HEIGHT = 1080, 1920

ASS_HEADER = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {WIDTH}
PlayResY: {HEIGHT}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,76,&H00FFFFFF,&H000000FF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,6,0,2,70,70,460,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def find_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError("ffmpeg was not found. Install it and make sure it is on your PATH.")
    return path


def _ass_time(t: float) -> str:
    t = max(t, 0.0)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _escape(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")")


def build_captions(words: list, clip_start: float, clip_end: float,
                   words_per_line: int = 3) -> str:
    """ASS subtitle text with short 2-3 word captions, timed relative to the clip start."""
    inside = [w for w in words if w["start"] >= clip_start - 0.05 and w["end"] <= clip_end + 0.05]
    groups, current = [], []
    for w in inside:
        current.append(w)
        if len(current) >= words_per_line or w["text"].endswith((".", "!", "?", ",")):
            groups.append(current)
            current = []
    if current:
        groups.append(current)

    lines = []
    for k, group in enumerate(groups):
        start = group[0]["start"] - clip_start
        # hold each caption until the next one starts, so captions don't flicker
        end = groups[k + 1][0]["start"] - clip_start if k + 1 < len(groups) else group[-1]["end"] - clip_start + 0.3
        end = min(end, clip_end - clip_start)
        if end - start < 0.05:
            continue
        text = _escape(" ".join(w["text"] for w in group).upper())
        lines.append(f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Default,,0,0,0,,{text}")
    return ASS_HEADER + "\n".join(lines) + "\n"


def render_clip(video: Path, start: float, end: float, words: list, out_path: Path,
                captions: bool = True) -> Path:
    """Write a 1080x1920 MP4 for [start, end] of the source video."""
    out_path = Path(out_path)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fill the vertical frame (centre crop). Works for landscape and portrait sources.
    vf = f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,crop={WIDTH}:{HEIGHT}"
    if captions and words:
        ass_name = out_path.stem + ".ass"
        (out_dir / ass_name).write_text(build_captions(words, start, end), encoding="utf-8")
        # Relative file name + cwd=out_dir avoids Windows path escaping problems in ffmpeg filters.
        vf += f",subtitles={ass_name}"

    cmd = [find_ffmpeg(), "-y", "-loglevel", "error",
           "-ss", f"{start:.3f}", "-i", str(Path(video).resolve()), "-t", f"{end - start:.3f}",
           "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", out_path.name]
    result = subprocess.run(cmd, cwd=out_dir, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.strip()[-500:]}")
    return out_path
