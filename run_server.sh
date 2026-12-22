#!/usr/bin/env bash
# Full GPU run on a Linux server, without sudo. Everything stays inside this folder.
#   bash run_server.sh            (takes about 1-2 hours on an RTX-class GPU)
set -u
cd "$(dirname "$0")"
ROOT=$(pwd)
export PYTHONPATH="$ROOT"
export OLLAMA_MODELS="$ROOT/.ollama/models" OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NUM_PARALLEL=4
export COPILOT_BASE_URL=http://127.0.0.1:11435
log() { echo; echo "== $* ==  ($(date +%H:%M))"; }

log "Python environment"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q -r requirements-dev.txt

log "DeepPCB data"
[ -d data_deeppcb/PCBData ] || git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git data_deeppcb
.venv/bin/python scripts/seed_log.py >/dev/null && .venv/bin/python -m pytest -q

log "Ollama (private copy in ./.ollama, port 11435)"
if [ ! -x .ollama/bin/ollama ]; then
  mkdir -p .ollama && curl -fsSL https://ollama.com/download/ollama-linux-amd64.tgz | tar -xz -C .ollama
fi
OLL="$ROOT/.ollama/bin/ollama"
"$OLL" serve > .ollama/serve.log 2>&1 &
OPID=$!
trap 'kill $OPID 2>/dev/null; echo "Ollama stopped, GPU released."' EXIT
sleep 5
for m in qwen3-vl:8b-instruct-q4_K_M qwen3-vl:8b-instruct-q8_0 qwen3-vl:4b-instruct; do "$OLL" pull "$m"; done

PY=.venv/bin/python
log "Detector check";           $PY eval/score_detector.py
log "Prompt study, 8B 4-bit";   $PY eval/score_reports.py --model qwen3-vl:8b-instruct-q4_K_M --per-class 25
log "Assistant, 8B 4-bit";      $PY eval/score_assistant.py --model qwen3-vl:8b-instruct-q4_K_M
for m in qwen3-vl:8b-instruct-q4_K_M qwen3-vl:8b-instruct-q8_0 qwen3-vl:4b-instruct; do
  log "Speed, $m";              $PY eval/bench_llm.py --model "$m" --n 20 --concurrency 4
done
log "Best prompt, 8B 8-bit";    $PY eval/score_reports.py --model qwen3-vl:8b-instruct-q8_0 --per-class 25 --variants v4_reference_detector
log "Best prompt, 4B";          $PY eval/score_reports.py --model qwen3-vl:4b-instruct --per-class 25 --variants v4_reference_detector
log "Assistant, 4B";            $PY eval/score_assistant.py --model qwen3-vl:4b-instruct
$PY - <<'PY'
import json, platform, subprocess
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
json.dump({"gpu": gpu, "cpu": cpu, "ollama": subprocess.run([".ollama/bin/ollama", "--version"], capture_output=True, text=True).stdout.strip()},
          open("eval/results/hardware.json", "w"), indent=2)
PY
tar -czf pcb-aoi-assistant-results.tgz eval/results
log "Done. Results in eval/results and pcb-aoi-assistant-results.tgz"
