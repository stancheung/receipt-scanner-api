@echo off
rem Wrapper for the receipt OCR API server (uv run; PYTHONPATH is cleared
rem because this machine's points at another virtualenv).
cd /d "%~dp0"
set PYTHONPATH=
uv run --no-sync python -m receipt_extractor.api %*
