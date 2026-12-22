# Runs every model experiment and zips eval\results for you to send back.
#   powershell -ExecutionPolicy Bypass -File .\run_eval.ps1
# With an NVIDIA GPU: full run (about 1-2 hours). Without one: a smaller run on the 4B model (a few hours on a laptop CPU).
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONPATH = "."
$gpu = (Get-Command nvidia-smi -ErrorAction SilentlyContinue) -and ((nvidia-smi -L) -match "GPU")
$start = Get-Date
function Step($name, [scriptblock]$cmd) {
  Write-Host "`n== $name ==  ($((Get-Date).ToString('HH:mm')))" -ForegroundColor Cyan
  & $cmd
  if ($LASTEXITCODE) { Write-Host "Step failed, continuing with the next one." -ForegroundColor Yellow }
}
if ($gpu) {
  $main = "qwen3-vl:8b-instruct-q4_K_M"; $per = 25
  ollama pull $main; ollama pull qwen3-vl:8b-instruct-q8_0; ollama pull qwen3-vl:4b-instruct
} else {
  $main = "qwen3-vl:4b-instruct"; $per = 5
  ollama pull $main
}
Step "Detector check (CPU, about 1 minute)" { & $py eval\score_detector.py }
Step "Prompt study: 4 prompts on $(7*$per) findings with $main" { & $py eval\score_reports.py --model $main --per-class $per }
Step "Assistant: 50 questions with $main" { & $py eval\score_assistant.py --model $main }
Step "Speed: $main" { & $py eval\bench_llm.py --model $main --n $(if ($gpu) {20} else {3}) --concurrency $(if ($gpu) {4} else {1}) }
if ($gpu) {
  Step "Speed: 8-bit" { & $py eval\bench_llm.py --model qwen3-vl:8b-instruct-q8_0 --n 20 --concurrency 4 }
  Step "Speed: 4B" { & $py eval\bench_llm.py --model qwen3-vl:4b-instruct --n 20 --concurrency 4 }
  Step "Best prompt, 8-bit" { & $py eval\score_reports.py --model qwen3-vl:8b-instruct-q8_0 --per-class $per --variants v4_reference_detector }
  Step "Best prompt, 4B" { & $py eval\score_reports.py --model qwen3-vl:4b-instruct --per-class $per --variants v4_reference_detector }
  Step "Assistant, 4B" { & $py eval\score_assistant.py --model qwen3-vl:4b-instruct }
}
# record the hardware so the numbers can be reported honestly
$hw = [ordered]@{ cpu = (Get-CimInstance Win32_Processor).Name; ram_gb = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
  gpu = $(if ($gpu) { (nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) } else { "none (CPU only)" }); ollama = (ollama --version) }
$hw | ConvertTo-Json | Out-File eval\results\hardware.json -Encoding utf8
Compress-Archive -Path eval\results\* -DestinationPath pcb-aoi-assistant-results.zip -Force
Write-Host "`nDone in $([math]::Round(((Get-Date) - $start).TotalMinutes)) minutes. Send pcb-aoi-assistant-results.zip back in the chat." -ForegroundColor Green
