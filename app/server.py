"""Small web app: upload a video, watch progress, preview and download the shorts.

Run with:  python -m uvicorn app.server:app --port 8000
"""
import shutil
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .pipeline import run_job

ALLOWED = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
STATIC = Path(__file__).parent / "static"

config.JOBS_DIR.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="ClipMind")
app.mount("/files", StaticFiles(directory=config.JOBS_DIR), name="files")

JOBS: dict = {}                      # job id -> status dict (in memory, fine for a local app)
_one_at_a_time = threading.Semaphore(1)  # video work is heavy; run jobs one after another


def _worker(job_id: str, video: Path, job_dir: Path) -> None:
    job = JOBS[job_id]
    with _one_at_a_time:
        def progress(stage: str, frac: float) -> None:
            job.update(status="running", stage=stage, progress=round(frac, 3))
        try:
            job["result"] = run_job(video, job_dir, progress)
            job.update(status="done", stage="Done", progress=1.0)
        except Exception as exc:
            job.update(status="error", error=str(exc))


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.post("/api/jobs")
def create_job(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, f"Unsupported file type. Use one of: {', '.join(sorted(ALLOWED))}")
    job_id = uuid.uuid4().hex[:10]
    job_dir = config.JOBS_DIR / job_id
    job_dir.mkdir(parents=True)
    video = job_dir / f"source{suffix}"
    with video.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    JOBS[job_id] = {"id": job_id, "status": "queued", "stage": "Waiting to start",
                    "progress": 0.0, "filename": file.filename}
    threading.Thread(target=_worker, args=(job_id, video, job_dir), daemon=True).start()
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "No job with that id. It may have been lost when the server restarted.")
    return JOBS[job_id]
