"""The whole flow: transcribe -> pick moments -> render shorts. Also usable from the command line:

    python -m app.pipeline path/to/video.mp4
"""
import json
import sys
import time
from pathlib import Path
from typing import Callable

from . import config
from .picker import pick_clips
from .render import render_clip

Progress = Callable[[str, float], None]


def run_job(video: Path, job_dir: Path, progress: Progress = lambda stage, frac: None) -> dict:
    video, job_dir = Path(video), Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    # 1. Transcribe (cached, so re-runs and the evaluation script skip this slow step)
    transcript_path = job_dir / "transcript.json"
    if transcript_path.exists():
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    else:
        from .transcribe import transcribe
        progress("Transcribing speech", 0.0)
        transcript = transcribe(video, progress=lambda f: progress("Transcribing speech", f))
        transcript_path.write_text(json.dumps(transcript, ensure_ascii=False), encoding="utf-8")

    # 2. Pick the best moments
    progress("Finding the best moments", 0.0)
    clips, info = pick_clips(transcript, config.NUM_CLIPS, config.MIN_CLIP_SECONDS,
                             config.MAX_CLIP_SECONDS, config.GEMINI_API_KEY, config.GEMINI_MODEL)

    # 3. Render each short
    words = [w for seg in transcript["segments"] for w in seg["words"]]
    results = []
    for k, clip in enumerate(clips, 1):
        progress("Rendering shorts", (k - 1) / max(len(clips), 1))
        name = f"clip_{k:02d}.mp4"
        render_clip(video, clip.start, clip.end, words, job_dir / name)
        results.append({**clip.to_dict(), "file": name, "duration": round(clip.duration, 1)})

    summary = {"video": video.name, "language": transcript.get("language"),
               "method": info["method"], "note": info.get("note", ""),
               "clips": results, "seconds_taken": round(time.time() - started, 1)}
    (job_dir / "clips.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    progress("Done", 1.0)
    return summary


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python -m app.pipeline path/to/video.mp4")
        sys.exit(1)
    video = Path(sys.argv[1])
    job_dir = config.JOBS_DIR / f"{video.stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    summary = run_job(video, job_dir, lambda s, f: print(f"\r{s}: {f:4.0%}", end="", flush=True))
    print(f"\n\nMade {len(summary['clips'])} shorts with the {summary['method']} picker "
          f"in {summary['seconds_taken']}s -> {job_dir}")
    if summary["note"]:
        print("Note:", summary["note"])


if __name__ == "__main__":
    main()
