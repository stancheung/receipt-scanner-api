#!/usr/bin/env bash
# Wrapper for the receipt OCR API server (clears PYTHONPATH like run_api.sh in
# the sibling projects: this machine has a PYTHONPATH pointing at another
# virtualenv, and it would poison this venv's imports).
set -euo pipefail
cd "$(dirname "$0")"
exec env -u PYTHONPATH .venv/Scripts/python.exe -m receipt_extractor.api "$@"
