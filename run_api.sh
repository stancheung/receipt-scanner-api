#!/usr/bin/env bash
# Wrapper for the receipt OCR API server.
#
# uv run executes in the project's .venv (created/aligned by `uv sync` from
# uv.lock).  PYTHONPATH is cleared because this machine's points at another
# virtualenv and would poison the imports.
set -euo pipefail
cd "$(dirname "$0")"
exec env -u PYTHONPATH uv run --no-sync python -m receipt_extractor.api "$@"
