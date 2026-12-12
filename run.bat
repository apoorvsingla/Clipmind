@echo off
REM Starts ClipMind and opens it in your browser. Close this window to stop it.
cd /d "%~dp0"
if not exist .venv (
  echo First run: setting up, this takes a few minutes...
  python -m venv .venv
  call .venv\Scripts\activate
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate
)
start "" http://localhost:8010
python -m uvicorn app.server:app --port 8010
