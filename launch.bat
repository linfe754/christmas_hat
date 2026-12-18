@echo off
cd /d "%~dp0"
set GRADIO_ANALYTICS_ENABLED=False
set HF_HUB_OFFLINE=1
uv run --locked python -m christmas_hats.ui
if errorlevel 1 pause
