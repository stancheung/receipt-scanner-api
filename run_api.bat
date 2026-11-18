@echo off
rem Wrapper for the receipt OCR API server (clears PYTHONPATH like run_api.sh).
cd /d "%~dp0"
set PYTHONPATH=
.venv\Scripts\python.exe -m receipt_extractor.api %*
