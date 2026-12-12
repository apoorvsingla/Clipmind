"""Settings, read from environment variables or a .env file in the project root."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_env_file(path: Path) -> None:
    """Tiny .env reader so we don't need an extra dependency."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file(ROOT / ".env")

DATA_DIR = Path(os.getenv("CLIPMIND_DATA", ROOT / "data"))
JOBS_DIR = DATA_DIR / "jobs"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")   # tiny / base / small / medium
LANGUAGE = os.getenv("LANGUAGE") or None              # e.g. "en" or "hi"; empty = auto-detect

NUM_CLIPS = int(os.getenv("NUM_CLIPS", "4"))
MIN_CLIP_SECONDS = float(os.getenv("MIN_CLIP_SECONDS", "20"))
MAX_CLIP_SECONDS = float(os.getenv("MAX_CLIP_SECONDS", "60"))
