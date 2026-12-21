# Runs every model experiment on your GPU and writes eval/results/*.json.
# Ollama must be running. About 1-2 hours on an RTX-class GPU.
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONPATH = "."
ollama pull qwen3-vl:8b-instruct-q4_K_M
ollama pull qwen3-vl:8b-instruct-q8_0
ollama pull qwen3-vl:4b-instruct
# 1. prompt study: 4 prompt variants x 175 findings (25 per class + 25 false alarms)
& $py eval\score_reports.py --model qwen3-vl:8b-instruct-q4_K_M --per-class 25
# 2. assistant: 50 questions, English and Chinese
& $py eval\score_assistant.py --model qwen3-vl:8b-instruct-q4_K_M
# 3. speed and size: 4-bit vs 8-bit, and a smaller 4B model
foreach ($m in "qwen3-vl:8b-instruct-q4_K_M", "qwen3-vl:8b-instruct-q8_0", "qwen3-vl:4b-instruct") {
  & $py eval\bench_llm.py --model $m --n 20 --concurrency 4
}
# 4. the best prompt on the other models, for the size comparison
& $py eval\score_reports.py --model qwen3-vl:8b-instruct-q8_0 --per-class 25 --variants v4_reference_detector
& $py eval\score_reports.py --model qwen3-vl:4b-instruct --per-class 25 --variants v4_reference_detector
& $py eval\score_assistant.py --model qwen3-vl:4b-instruct
Write-Host "Done. Zip the eval\results folder and send it back."
