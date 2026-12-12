"""Compare three pickers against your own choices: random, heuristic, and Gemini.

1. Process a few videos in the app (each job folder gets a transcript.json).
2. Watch each video and write down the moments YOU would post, in eval/labels.json
   (copy eval/labels.example.json to start).
3. Run:  python -m eval.evaluate
Results print to the screen and are saved to eval/results.md for your README.
"""
import argparse
import json
import random
from pathlib import Path

from app import config
from app.picker import Clip, candidate_windows, pick_clips, pick_heuristic
from eval.metrics import score_picks

HERE = Path(__file__).parent


def pick_random(transcript: dict, n: int, min_len: float, max_len: float, seed: int) -> list:
    """Baseline: random non-overlapping windows. Any real picker should beat this."""
    segs, rng = transcript["segments"], random.Random(seed)
    windows = candidate_windows(segs, min_len, max_len)
    rng.shuffle(windows)
    chosen = []
    for i, j in windows:
        s, e = segs[i]["start"], segs[j]["end"]
        if not any(s < c.end and e > c.start for c in chosen):
            chosen.append(Clip(s, e, "", "", source="random"))
        if len(chosen) == n:
            break
    return chosen


def average(rows: list) -> dict:
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]} if rows else {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default=str(HERE / "labels.json"))
    parser.add_argument("--threshold", type=float, default=0.3, help="IoU needed to count as a match")
    args = parser.parse_args()

    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    n, lo, hi = config.NUM_CLIPS, config.MIN_CLIP_SECONDS, config.MAX_CLIP_SECONDS
    results = {"random": [], "heuristic": [], "gemini": []}

    for video in labels["videos"]:
        transcript = json.loads(Path(video["transcript"]).read_text(encoding="utf-8"))
        human = [tuple(x) for x in video["human_clips"]]
        as_ranges = lambda clips: [(c.start, c.end) for c in clips]

        rand_runs = [score_picks(as_ranges(pick_random(transcript, n, lo, hi, seed)), human, args.threshold)
                     for seed in range(20)]
        results["random"].append(average(rand_runs))
        results["heuristic"].append(score_picks(as_ranges(pick_heuristic(transcript, n, lo, hi)),
                                                human, args.threshold))
        if config.GEMINI_API_KEY:
            clips, info = pick_clips(transcript, n, lo, hi, config.GEMINI_API_KEY, config.GEMINI_MODEL)
            if info["method"] == "gemini":
                results["gemini"].append(score_picks(as_ranges(clips), human, args.threshold))
            else:
                print(f"Gemini skipped for {video['transcript']}: {info['note']}")

    lines = [f"Evaluated on {len(labels['videos'])} videos, {n} clips each, match = IoU >= {args.threshold}.", "",
             "| Picker | Precision | Recall | Mean IoU |", "|---|---|---|---|"]
    for name, rows in results.items():
        if rows:
            m = average(rows)
            lines.append(f"| {name} | {m['precision']:.0%} | {m['recall']:.0%} | {m['mean_iou']:.2f} |")
    report = "\n".join(lines)
    print(report)
    (HERE / "results.md").write_text(report + "\n", encoding="utf-8")
    print(f"\nSaved to {HERE / 'results.md'}")


if __name__ == "__main__":
    main()
