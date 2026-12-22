# Windows setup. From the project folder in PowerShell run:
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1
$ErrorActionPreference = "Stop"
Write-Host "== PCB-AOI Assistant setup ==" -ForegroundColor Cyan

# 1. Python 3.10+
$py = (Get-Command python -ErrorAction SilentlyContinue)
if (-not $py) { Write-Host "Python not found. Install Python 3.11 from https://www.python.org/downloads/ (tick 'Add to PATH') and run this again." -ForegroundColor Red; exit 1 }
python -c "import sys; assert sys.version_info >= (3,10), sys.version" ; if ($LASTEXITCODE) { Write-Host "Python 3.10 or newer is needed." -ForegroundColor Red; exit 1 }

# 2. Virtual environment and packages
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip -q
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -q

# 3. DeepPCB data (git if available, otherwise a zip download)
if (-not (Test-Path data_deeppcb\PCBData)) {
  if (Get-Command git -ErrorAction SilentlyContinue) {
    git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git data_deeppcb
  } else {
    Invoke-WebRequest https://github.com/tangsanli5201/DeepPCB/archive/refs/heads/master.zip -OutFile deeppcb.zip
    Expand-Archive deeppcb.zip -DestinationPath . -Force
    Rename-Item DeepPCB-master data_deeppcb
    Remove-Item deeppcb.zip
  }
}

# 4. Demo defect log
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\seed_log.py
.\.venv\Scripts\python.exe -m pytest -q

# 5. Ollama and the model
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) { Write-Host "Ollama not found. Install it from https://ollama.com/download and run this again." -ForegroundColor Red; exit 1 }
$gpu = (Get-Command nvidia-smi -ErrorAction SilentlyContinue) -and ((nvidia-smi -L) -match "GPU")
if ($gpu) { $model = "qwen3-vl:8b-instruct-q4_K_M"; Write-Host "NVIDIA GPU found:" (nvidia-smi -L) } else { $model = "qwen3-vl:4b-instruct"; Write-Host "No NVIDIA GPU found: using the smaller 4B model." -ForegroundColor Yellow }
ollama pull $model
Write-Host ""
Write-Host "Setup done. Next:" -ForegroundColor Green
Write-Host "  powershell -ExecutionPolicy Bypass -File .\run_eval.ps1"
Write-Host "To try the app: `$env:COPILOT_MODEL='$model'; .\.venv\Scripts\python.exe -m copilot serve   then open http://127.0.0.1:8765"
