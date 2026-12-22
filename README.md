# PCB-AOI Assistant

**Automated optical inspection (AOI) for printed circuit boards: it finds defects, explains them with a vision-language model, and answers operators' questions with cited sources.**

PCB-AOI Assistant compares each bare board with a known-good reference to find defects. A local vision-language model writes a structured report for each finding, and an assistant answers operators' questions from the factory procedures and the defect log, citing its sources. Everything runs on your own machine with open models.

![Inspect view](docs/img/inspect.png)

## What it does

1. **Detect.** A reference-comparison detector, the same principle automated optical inspection (AOI) machines use, finds where the tested board differs from its template. A gradient-boosted classifier then names each difference as one of six defect types, or as a false alarm.
2. **Explain.** For every finding, a vision-language model (Qwen3-VL, served locally by Ollama or vLLM) gets three panels: the tested board, the reference, and a colour change map. It returns a report that must fit a JSON schema: defect type, visual evidence, copper change, severity, recommended action and confidence. The detector's measurements go into the prompt, so the model checks the detector instead of guessing from pixels alone.
3. **Answer.** An assistant answers questions in English or Chinese from the procedures and the defect log. It plans with structured output (procedures, log or both, plus whitelisted filters, so no free-form SQL), answers only from the evidence it was given, and cites source IDs. Citations that don't match real sources are removed before the user sees them, and questions the sources can't answer are declined.

```mermaid
flowchart LR
  A[Tested board + reference] --> B[Difference map<br/>strict + misregistration-tolerant]
  B --> C[Region features<br/>added / missing copper, connectivity, holes]
  C --> D[Gradient-boosted classifier<br/>6 defect types or false alarm]
  D --> E[(SQLite defect log)]
  D --> F[3-panel image + detector evidence]
  F --> G[Qwen3-VL<br/>JSON-schema report]
  Q[Operator question] --> P[LLM planner<br/>structured routing]
  P --> R[BM25 search over procedures<br/>EN + 中文]
  P --> E
  R --> S[LLM answer with citations<br/>invented IDs removed]
  E --> S
```

## Results

### Detector: DeepPCB test set, all 500 images

Measured with the benchmark's own rule (a detection counts when its IoU with a ground-truth box of the same class is above 0.33), and with the stricter IoU > 0.5. The score threshold (0.65) was picked on a validation split taken from the training images; the test set was used once.

| Match rule | mAP | Precision | Recall | F-score |
|---|---|---|---|---|
| IoU > 0.33 (official) | **94.9%** | 94.9% | 92.6% | **93.8%** |
| IoU > 0.5 | 91.7% | 92.9% | 90.6% | 91.8% |

AP per class at IoU > 0.33: open 92.0%, short 92.1%, mousebite 93.6%, spur 95.4%, spurious copper 98.6%, pin hole 98.0%.

**Speed:** 15 ms median and 41 ms 95th percentile per 640×640 board, on 2 CPU cores with no GPU. The first version took 236 ms median and 2.1 s at the 95th percentile because features were recomputed once per feature name. Fixing that gave identical accuracy, about 15× faster. Before and after numbers are in `eval/results/detector_speedup.json`.

Where it misses: the candidate stage reaches 3,081 of the 3,140 test defects (98.1%). Most of the remaining recall loss is in the classifier, which scores some real defects below the threshold or gives them the wrong type. Open and short, the two critical types, have the lowest AP.

### VLM reports, assistant and model speed

*Waiting for the GPU run.* The scripts are written and tested; the numbers will be filled in from `eval/results/` after `run_server.sh` finishes on an RTX 5080.

| Experiment | Script | What it measures |
|---|---|---|
| Prompt study | `eval/score_reports.py` | 4 prompt variants on 175 findings (25 per defect type plus 25 false alarms): valid-JSON rate, accuracy, per-class accuracy, latency, and how often the VLM corrects or breaks the detector's label |
| Assistant | `eval/score_assistant.py` | 50 questions (33 procedure, 12 log, 5 unanswerable; 39 English, 11 Chinese): routing, correctness, citation correctness, refusals, invented citations |
| Quantization and size | `eval/bench_llm.py` | Qwen3-VL 8B at 4-bit vs 8-bit, and the 4B model: seconds per report, reports per minute, tokens per second |

The retrieval step alone finds the right procedure first for 33 of 33 questions. That is a sanity check, not a headline result: the documents and questions were written for this project.

## The prompt variants

| Variant | What the model gets |
|---|---|
| `v1_basic` | "Identify the defect", plus the schema |
| `v2_definitions` | Inspector role, a definition of each defect type, severity policy |
| `v3_reference` | How to read the three panels, and a decision order (added vs missing copper, then connectivity) |
| `v4_reference_detector` | v3, plus the detector's measurements and its guess, with an instruction to keep it or overturn it |

All four use the same image and the same schema, so the comparison isolates the prompt.

## Run it

**Windows (PowerShell)** — needs Python 3.11+, Git and [Ollama](https://ollama.com/download):

```powershell
.\setup.ps1                                  # venv, DeepPCB, demo log, model download
.\.venv\Scripts\python.exe -m copilot serve  # open http://127.0.0.1:8765
.\run_eval.ps1                               # all GPU experiments, about 1-2 hours
```

**Linux / WSL:** `./setup.sh`, then `.venv/bin/python -m copilot serve`.

**Linux GPU server, no sudo:** `bash run_server.sh` installs everything inside the project folder (a private Ollama on port 11435), runs every experiment and releases the GPU when it ends.

**Docker with an NVIDIA GPU:** `docker compose up --build`, then `docker compose exec ollama ollama pull qwen3-vl:8b-instruct-q4_K_M`.

**vLLM instead of Ollama:** set `COPILOT_BACKEND=openai`, `COPILOT_BASE_URL=http://localhost:8000/v1` and `COPILOT_MODEL` to the served model name.

**Retrain and rescore the detector** (CPU, about 6 minutes):

```bash
python eval/train_detector.py && python eval/score_detector.py
```

## Repository layout

```text
copilot/
  detect.py      candidates, features, classifier, NMS
  metrics.py     DeepPCB AP / F-score at any IoU
  crops.py       3-panel image for the VLM
  reporter.py    prompt variants, schema-constrained reports
  llm.py         Ollama and OpenAI-compatible (vLLM) client
  retrieval.py   procedure chunks, BM25 with Chinese bigrams, optional embeddings
  assistant.py   plan → gather → cited answer
  store.py       SQLite defect log with whitelisted queries
  api.py         FastAPI service and web UI
prompts/         the 4 prompt variants as plain text
docs/procedures/ example SOPs, English and Chinese (written for this project)
eval/            training, scoring, benchmark scripts and results/
web/             HTML, CSS, JS interface
tests/           19 tests, run in GitHub Actions
```

## Limits

- DeepPCB images are binarized and aligned. Real AOI images need registration and lighting correction first, and a reference board per product.
- The procedures are examples written for this project, not real factory documents. Line, shift and time in the demo log are simulated; the defects in it are real detector output on the DeepPCB test set.
- Reports and answers are for an engineer to review. They don't decide pass or fail.

## Credits

- Data: [DeepPCB](https://github.com/tangsanli5201/DeepPCB), Tang et al., MIT License.
- Models: [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), Apache 2.0, run through [Ollama](https://ollama.com/library/qwen3-vl) or vLLM.

MIT License © 2026 Pavan Kamodula
