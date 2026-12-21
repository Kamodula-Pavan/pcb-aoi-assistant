#!/usr/bin/env bash
# Linux / macOS / WSL setup. Needs Python 3.11+, git and Ollama.
set -e
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
[ -d data_deeppcb ] || git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git data_deeppcb
.venv/bin/python scripts/seed_log.py
ollama pull qwen3-vl:8b-instruct-q4_K_M
echo "Ready. Start the app with: .venv/bin/python -m copilot serve  then open http://127.0.0.1:8765"
