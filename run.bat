@echo off
cd /d "%~dp0"
rem project-local tools (ffmpeg, deno, yt-dlp) live in .venv\Scripts - nothing system-wide
if not exist ".venv\Scripts\python.exe" (
  echo ShortsMaker is not set up yet. Run setup.bat first.
  pause
  exit /b 1
)
set "PATH=%~dp0.venv\Scripts;%PATH%"
echo Starting ShortsMaker at http://127.0.0.1:18410
start "" http://127.0.0.1:18410
".venv\Scripts\python.exe" -m uvicorn app:app --app-dir backend --host 127.0.0.1 --port 18410
