@echo off
rem Windows: installs what is missing, then opens Football Vision in your browser.
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
  echo Installing uv, which sets up Python for this project...
  powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
)
echo Getting ready. The first time takes a few minutes.
uv sync --frozen --no-dev
if errorlevel 1 goto failed
echo Opening in your browser. Keep this window open while you use it.
uv run --frozen --no-dev python -m fv app
if errorlevel 1 goto failed
exit /b 0
:failed
echo Something went wrong. The message above says what.
pause
