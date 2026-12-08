@echo off
rem Double-click to start JPEN Scribe. You can also drag a file onto this .bat.
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
  echo uv is not installed. Install it with:  winget install astral-sh.uv
  echo then close this window and try again.
  pause
  exit /b 1
)
uv run jpen-scribe %*
if errorlevel 1 pause
