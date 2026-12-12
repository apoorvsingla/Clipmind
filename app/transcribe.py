"""Speech to text with word-level timestamps, using faster-whisper (free, runs on CPU)."""
import subprocess
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import config
from .render import find_ffmpeg

SAMPLE_RATE = 16000


def load_audio(video_path: Path) -> np.ndarray:
    """Decode the soundtrack with ffmpeg into 16 kHz mono floats.
    We do this ourselves instead of letting faster-whisper use PyAV, which breaks between versions."""
    cmd = [find_ffmpeg(), "-nostdin", "-loglevel", "error", "-i", str(video_path),
           "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"Couldn't read the audio: {result.stderr.decode(errors='ignore')[-300:]}")
    return np.frombuffer(result.stdout, np.int16).astype(np.float32) / 32768.0


def transcribe(video_path: Path, model_size: str = config.WHISPER_MODEL,
               language: Optional[str] = config.LANGUAGE,
               progress: Optional[Callable[[float], None]] = None) -> dict:
    """Return {"language", "duration", "segments": [{start, end, text, words: [...]}]}."""
    # Imported here so the rest of the app (and the tests) work without the model installed.
    from faster_whisper import WhisperModel

    audio = load_audio(video_path)
    duration = len(audio) / SAMPLE_RATE
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(audio, word_timestamps=True,
                                      vad_filter=True, language=language)
    out = []
    for seg in segments:  # a generator: transcription happens as we iterate
        words = [{"start": round(w.start, 2), "end": round(w.end, 2), "text": w.word.strip()}
                 for w in (seg.words or []) if w.word.strip()]
        out.append({"start": round(seg.start, 2), "end": round(seg.end, 2),
                    "text": seg.text.strip(), "words": words})
        if progress and duration:
            progress(min(seg.end / duration, 1.0))
    return {"language": info.language, "duration": round(duration, 2), "segments": out}
