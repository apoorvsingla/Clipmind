"""Choose the best moments for shorts.

Two strategies:
  * Gemini (free tier) reads the transcript and picks moments like a human editor.
  * A heuristic scorer, used when there is no API key or the AI call fails.
Every AI answer is validated against the real transcript, so invented line numbers
or wrong lengths are thrown away instead of producing broken clips.
"""
import json
import re
from dataclasses import dataclass, asdict
from typing import Callable, Optional

import requests


@dataclass
class Clip:
    start: float
    end: float
    title: str
    reason: str
    score: float = 0.0
    source: str = "heuristic"

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        return asdict(self)


# ---------- heuristic strategy ----------

HOOK_WORDS = {
    "secret", "mistake", "never", "always", "truth", "why", "how", "best", "worst",
    "biggest", "important", "actually", "crazy", "insane", "shocking", "story",
    "nobody", "everyone", "problem", "lesson", "money", "free", "stop", "imagine",
}
FILLERS = {"um", "uh", "erm", "hmm", "like,", "you know"}
SENTENCE_END = re.compile(r"[.!?]['\")]?$")


def candidate_windows(segments: list, min_len: float, max_len: float) -> list:
    """All (i, j) runs of consecutive segments whose duration is within the limits."""
    windows = []
    for i in range(len(segments)):
        for j in range(i, len(segments)):
            dur = segments[j]["end"] - segments[i]["start"]
            if dur > max_len:
                break
            if dur >= min_len:
                windows.append((i, j))
    return windows


def score_window(segments: list, i: int, j: int) -> float:
    """Higher = more likely to make a good short. Each part is roughly 0..1."""
    text = " ".join(s["text"] for s in segments[i:j + 1])
    words = re.findall(r"[a-zA-Z']+", text.lower())
    dur = max(segments[j]["end"] - segments[i]["start"], 1e-6)
    if not words:
        return 0.0
    pace = min(len(words) / dur / 3.0, 1.0)                     # lively speech, ~3 words/s
    hooks = min(sum(w in HOOK_WORDS for w in words) / 4.0, 1.0)  # attention-grabbing words
    questions = min(text.count("?") / 2.0, 1.0)
    clean_end = 1.0 if SENTENCE_END.search(segments[j]["text"].strip()) else 0.0
    prev_ok = i == 0 or SENTENCE_END.search(segments[i - 1]["text"].strip())
    clean_start = 1.0 if prev_ok else 0.0                        # starts at a new thought
    fillers = sum(w in FILLERS for w in words) / len(words)
    return (0.30 * pace + 0.25 * hooks + 0.15 * questions
            + 0.15 * clean_end + 0.15 * clean_start - 1.5 * fillers)


def _short_title(text: str, max_words: int = 7) -> str:
    words = text.strip().split()
    title = " ".join(words[:max_words]).rstrip(",.;:")
    return title + ("…" if len(words) > max_words else "")


def _overlaps(start: float, end: float, chosen: list) -> bool:
    return any(start < c.end and end > c.start for c in chosen)


def pick_heuristic(transcript: dict, n: int, min_len: float, max_len: float,
                   already: Optional[list] = None) -> list:
    """Greedy: best-scoring windows first, skipping any that overlap a chosen clip."""
    segs = transcript["segments"]
    chosen = list(already or [])
    scored = sorted(((score_window(segs, i, j), i, j)
                     for i, j in candidate_windows(segs, min_len, max_len)), reverse=True)
    picked = []
    for score, i, j in scored:
        if len(chosen) >= n:
            break
        start, end = segs[i]["start"], segs[j]["end"]
        if _overlaps(start, end, chosen):
            continue
        clip = Clip(start, end, _short_title(segs[i]["text"]),
                    "Lively, self-contained section (heuristic pick)", round(score, 3))
        chosen.append(clip)
        picked.append(clip)
    return sorted(picked, key=lambda c: c.start)


# ---------- Gemini strategy ----------

PROMPT = """You are an experienced short-form video editor (YouTube Shorts, Reels, TikTok).
Below is a transcript split into numbered lines with timestamps in seconds.

Pick the {n} best moments to publish as vertical shorts. Rules:
- Each moment is a run of consecutive lines lasting {min_len:.0f} to {max_len:.0f} seconds.
- It must start at the beginning of a thought and end at a natural stopping point.
- It must make sense to someone who has not seen the rest of the video.
- Prefer strong hooks, surprising claims, emotion, humour, or clear practical advice.
- Moments must not overlap.

Return ONLY JSON in this shape:
{{"clips": [{{"first_line": 0, "last_line": 0, "title": "short catchy title", "reason": "one sentence"}}]}}

Transcript:
{lines}
"""


def build_prompt(segments: list, n: int, min_len: float, max_len: float) -> str:
    lines = "\n".join(f"[{k}] ({s['start']:.1f}-{s['end']:.1f}) {s['text']}"
                      for k, s in enumerate(segments))
    return PROMPT.format(n=n, min_len=min_len, max_len=max_len, lines=lines)


def call_gemini(prompt: str, api_key: str, model: str, timeout: int = 120) -> str:
    """One request to the Gemini REST API. Returns the model's raw text."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.4, "responseMimeType": "application/json"}}
    resp = requests.post(url, json=body, timeout=timeout,
                         headers={"x-goog-api-key": api_key})
    resp.raise_for_status()
    return resp.json()["candidates"][0]["content"]["parts"][0]["text"]


def parse_ai_clips(raw: str, segments: list, n: int, min_len: float, max_len: float) -> list:
    """Turn the model's JSON into Clips, dropping anything that doesn't match the transcript."""
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    data = json.loads(raw)
    items = data.get("clips", []) if isinstance(data, dict) else data
    clips = []
    for item in items:
        try:
            a, b = int(item["first_line"]), int(item["last_line"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= a <= b < len(segments)):
            continue                                   # invented line numbers
        start, end = segments[a]["start"], segments[b]["end"]
        if not (min_len * 0.75 <= end - start <= max_len * 1.25):
            continue                                   # far outside the requested length
        if _overlaps(start, end, clips):
            continue
        clips.append(Clip(start, end,
                          str(item.get("title") or _short_title(segments[a]["text"]))[:80],
                          str(item.get("reason", ""))[:200], 1.0, "gemini"))
        if len(clips) == n:
            break
    return clips


def pick_clips(transcript: dict, n: int, min_len: float, max_len: float,
               api_key: str = "", model: str = "gemini-2.5-flash",
               caller: Callable[[str, str, str], str] = call_gemini) -> tuple:
    """Return (clips, info). info["method"] says which strategy produced the clips."""
    segs = transcript["segments"]
    if not segs:
        return [], {"method": "none", "note": "No speech found in the video."}
    if api_key:
        try:
            raw = caller(build_prompt(segs, n, min_len, max_len), api_key, model)
            clips = parse_ai_clips(raw, segs, n, min_len, max_len)
            if clips:
                note = ""
                if len(clips) < n:   # top up with heuristic picks that don't overlap
                    clips += pick_heuristic(transcript, n, min_len, max_len, already=clips)
                    note = "Gemini returned fewer valid clips than asked; the rest are heuristic picks."
                return sorted(clips, key=lambda c: c.start), {"method": "gemini", "note": note}
            note = "Gemini returned no valid clips, so the heuristic was used."
        except Exception as exc:  # network, quota, bad JSON...
            note = f"Gemini call failed ({type(exc).__name__}), so the heuristic was used."
    else:
        note = "No GEMINI_API_KEY set, so the heuristic was used."
    return pick_heuristic(transcript, n, min_len, max_len), {"method": "heuristic", "note": note}
