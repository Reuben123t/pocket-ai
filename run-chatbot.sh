#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
if [[ ! -x .venv/bin/python ]]; then echo "Missing .venv. See README.md for setup." >&2; exit 1; fi
if ! .venv/bin/python -c "import gradio, transformers, diffusers, accelerate" >/dev/null 2>&1; then
  echo "Installing chatbot and image-generation libraries..."
  UV_HTTP_TIMEOUT=300 uv pip install --python .venv/bin/python -r chatbot-requirements.txt
fi
export POCKET_AI_HOST="${POCKET_AI_HOST:-0.0.0.0}"
exec .venv/bin/python chatbot.py
