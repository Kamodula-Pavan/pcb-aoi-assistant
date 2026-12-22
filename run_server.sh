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
OLL="$ROOT/.ollama/bin/ollama"
if [ ! -x "$OLL" ]; then
  mkdir -p .ollama
  # newer releases ship .tar.zst, older ones .tgz; try ollama.com, then GitHub releases
  for base in https://ollama.com/download https://github.com/ollama/ollama/releases/latest/download; do
    [ -x "$OLL" ] && break
    if curl -fsSL -o .ollama/pkg.tar.zst "$base/ollama-linux-amd64.tar.zst"; then
      if tar --help 2>/dev/null | grep -q -- --zstd; then tar --zstd -xf .ollama/pkg.tar.zst -C .ollama
      elif command -v zstd >/dev/null; then zstd -dc .ollama/pkg.tar.zst | tar -x -C .ollama
      else .venv/bin/pip install -q zstandard && .venv/bin/python -c "import zstandard,tarfile;tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(open('.ollama/pkg.tar.zst','rb')),mode='r|').extractall('.ollama')"; fi
    elif curl -fsSL -o .ollama/pkg.tgz "$base/ollama-linux-amd64.tgz"; then
      tar -xzf .ollama/pkg.tgz -C .ollama
    fi
    rm -f .ollama/pkg.tgz
  done
  rm -f .ollama/pkg.tar.zst
fi
if [ ! -x "$OLL" ]; then
  if command -v ollama >/dev/null; then OLL=$(command -v ollama); echo "Using the installed Ollama at $OLL"
  else echo "ERROR: could not install Ollama. Paste this log in the chat."; exit 1; fi
fi
"$OLL" serve > .ollama/serve.log 2>&1 &
OPID=$!
trap 'kill $OPID 2>/dev/null; echo "Ollama stopped, GPU released."' EXIT
for i in $(seq 1 60); do curl -fs http://127.0.0.1:11435/api/version >/dev/null && break; sleep 1; done
if ! curl -fs http://127.0.0.1:11435/api/version; then
  echo "ERROR: the model server did not start. Last lines of .ollama/serve.log:"; tail -20 .ollama/serve.log; exit 1
fi
echo
for m in qwen3-vl:8b-instruct-q4_K_M qwen3-vl:8b-instruct-q8_0 qwen3-vl:4b-instruct; do "$OLL" pull "$m" || { echo "ERROR: could not download $m"; exit 1; }; done

log "Smoke test: one real report"
.venv/bin/python - <<'PY' || { echo "ERROR: the model did not answer. Paste this log in the chat."; exit 1; }
import cv2
from copilot.crops import make_panel
from copilot.data import load_split
from copilot.llm import LLMClient
from copilot.reporter import generate_report
s = load_split("data_deeppcb", "test")[0]; t, r = s.load()
rr = generate_report(LLMClient("qwen3-vl:8b-instruct-q4_K_M"), make_panel(t, r, s.boxes[0]), "v3_reference")
print("valid:", rr.valid, "seconds:", round(rr.seconds, 1)); print(rr.raw[:400])
assert rr.valid
PY

PY=.venv/bin/python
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
