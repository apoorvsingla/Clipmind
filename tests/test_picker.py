import json

import pytest

from app.picker import (candidate_windows, parse_ai_clips, pick_clips, pick_heuristic,
                        score_window)


def make_transcript(n=40, seg_len=5.0):
    segs = []
    for k in range(n):
        text = "This is a normal sentence about the topic."
        if 10 <= k <= 14:
            text = "Why is this the biggest mistake? The truth is nobody tells you the secret!"
        segs.append({"start": k * seg_len, "end": (k + 1) * seg_len, "text": text, "words": []})
    return {"segments": segs, "duration": n * seg_len}


def test_candidate_windows_respect_length_limits():
    segs = make_transcript()["segments"]
    for i, j in candidate_windows(segs, 20, 40):
        assert 20 <= segs[j]["end"] - segs[i]["start"] <= 40


def test_hook_section_scores_higher():
    segs = make_transcript()["segments"]
    assert score_window(segs, 10, 14) > score_window(segs, 25, 29)


def test_heuristic_returns_non_overlapping_clips_in_order():
    clips = pick_heuristic(make_transcript(), 3, 20, 40)
    assert len(clips) == 3
    assert [c.start for c in clips] == sorted(c.start for c in clips)
    for a, b in zip(clips, clips[1:]):
        assert a.end <= b.start
    best = max(clips, key=lambda c: c.score)
    assert 45 <= best.start and best.end <= 80          # top pick is inside the hook section


def test_parse_valid_ai_answer():
    segs = make_transcript()["segments"]
    raw = json.dumps({"clips": [{"first_line": 10, "last_line": 14, "title": "The secret", "reason": "hook"}]})
    clips = parse_ai_clips(raw, segs, 3, 20, 40)
    assert len(clips) == 1 and clips[0].start == 50 and clips[0].end == 75
    assert clips[0].source == "gemini"


def test_parse_drops_invented_and_bad_clips():
    segs = make_transcript()["segments"]
    raw = "```json\n" + json.dumps({"clips": [
        {"first_line": 38, "last_line": 99, "title": "invented line numbers"},
        {"first_line": 0, "last_line": 30, "title": "far too long"},
        {"first_line": "x", "last_line": 3},
        {"first_line": 2, "last_line": 6, "title": "good"},
        {"first_line": 4, "last_line": 8, "title": "overlaps the good one"},
    ]}) + "\n```"
    clips = parse_ai_clips(raw, segs, 5, 20, 40)
    assert [c.title for c in clips] == ["good"]


def test_falls_back_to_heuristic_when_ai_fails():
    def broken(*_):
        raise TimeoutError("network down")
    clips, info = pick_clips(make_transcript(), 3, 20, 40, api_key="k", caller=broken)
    assert info["method"] == "heuristic" and "TimeoutError" in info["note"]
    assert len(clips) == 3


def test_tops_up_when_ai_returns_too_few():
    one = json.dumps({"clips": [{"first_line": 10, "last_line": 14, "title": "t", "reason": "r"}]})
    clips, info = pick_clips(make_transcript(), 3, 20, 40, api_key="k", caller=lambda *_: one)
    assert info["method"] == "gemini" and len(clips) == 3
    assert sum(c.source == "gemini" for c in clips) == 1


def test_no_key_uses_heuristic():
    clips, info = pick_clips(make_transcript(), 2, 20, 40)
    assert info["method"] == "heuristic" and len(clips) == 2


def test_empty_transcript():
    clips, info = pick_clips({"segments": []}, 3, 20, 40)
    assert clips == [] and info["method"] == "none"
