# Windows setup: run from the project folder in PowerShell.
#   .\setup.ps1
# Needs Python 3.11+, Git and Ollama (https://ollama.com/download).
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
if (-not (Test-Path data_deeppcb)) { git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git data_deeppcb }
.\.venv\Scripts\python.exe scripts\seed_log.py
ollama pull qwen3-vl:8b-instruct-q4_K_M
Write-Host "Ready. Start the app with:  .\.venv\Scripts\python.exe -m copilot serve   then open http://127.0.0.1:8765"
