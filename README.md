# ClipMind

Turn a long video (talk, podcast, vlog) into vertical shorts with captions, using AI to find the moments worth sharing. Runs on your own computer with free tools only.

> 🎬 **Demo:** _add a GIF or a link to your demo video here_

## What it does

1. **Transcribes** the video with [faster-whisper](https://github.com/SYSTRAN/faster-whisper), getting a timestamp for every word.
2. **Picks the best moments.** Gemini (free tier) reads the transcript and chooses self-contained 20–60 second moments with a strong hook. Without a key, a built-in scorer does it instead.
3. **Renders shorts** with ffmpeg: cut, centre-crop to 1080×1920, and burn in bold word-by-word captions.
4. **Shows them** in a small web page where you can preview and download each short.

```mermaid
flowchart LR
    A[Long video] --> B[faster-whisper<br>words + timestamps]
    B --> C{Gemini key?}
    C -- yes --> D[Gemini picks moments]
    D --> E[Validate against transcript]
    E -- invalid / failed --> F[Heuristic scorer]
    C -- no --> F
    E -- valid --> G[ffmpeg: cut, 9:16 crop, captions]
    F --> G
    G --> H[Shorts + clips.json]
```

## Design decisions

- **Never trust the model blindly.** Gemini answers with line numbers from the transcript. Every answer is checked: invented line numbers, clips far outside the requested length and overlapping clips are dropped (`parse_ai_clips` in `app/picker.py`). If too few valid clips remain, the heuristic tops them up.
- **Always produce a result.** No key, no internet, quota exceeded or malformed JSON all fall back to the heuristic scorer, and the UI says which picker was used.
- **Measure it.** `eval/` compares Gemini, the heuristic and a random baseline against moments chosen by a human (see below).
- **Cache the slow step.** The transcript is saved per job, so re-runs and evaluations don't transcribe again.
- **Safe with model output.** Titles from the model are inserted into the page as text, never as HTML.

## Evaluation

I watched each test video, wrote down the moments I would post, and measured how well each picker matched them. A pick counts as a match when its time range overlaps a human pick with IoU ≥ 0.3.

_Results go here after running `python -m eval.evaluate` (it writes `eval/results.md`)._

| Picker | Precision | Recall | Mean IoU |
|---|---|---|---|
| random | – | – | – |
| heuristic | – | – | – |
| gemini | – | – | – |

## Run it (Windows)

1. Install [Python 3.10+](https://www.python.org/downloads/) and tick **Add python.exe to PATH**.
2. Install ffmpeg: open Command Prompt and run `winget install Gyan.FFmpeg`, then open a new Command Prompt.
3. Optional: copy `.env.example` to `.env` and paste a free key from [Google AI Studio](https://aistudio.google.com/apikey).
4. Double-click `run.bat`. The first run installs everything; then the app opens at http://localhost:8000.

Command line instead of the web page: `python -m app.pipeline path\to\video.mp4`

The first transcription downloads the Whisper model (about 500 MB for `small`). On a typical laptop CPU, `small` takes roughly as long as the video itself; use `WHISPER_MODEL=base` for faster, slightly less accurate results.

## Tests

```
python -m pytest -q
```

15 tests cover the moment picker (including the AI-answer validation and fallbacks), caption timing, a real ffmpeg render to 1080×1920, the evaluation metrics and the API.

## Project layout

```
app/
  transcribe.py   speech to text with word timestamps
  picker.py       Gemini picker, validation, heuristic fallback
  render.py       ffmpeg cut, crop and captions
  pipeline.py     ties the steps together (also a CLI)
  server.py       FastAPI app: upload, progress, results
  static/         the web page
eval/             metrics and the evaluation script
tests/
```

## Limitations and next steps

- The crop is always centred; a face-tracking crop would keep speakers in frame.
- Jobs are kept in memory, so a running job is lost if the server restarts.
- The heuristic is tuned for English hook words.

## Credits

Inspired by open-source clipping tools such as PeakCut. Built with faster-whisper, ffmpeg, FastAPI and the Gemini API.
