FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git /app/data_deeppcb \
 && python scripts/seed_log.py --data /app/data_deeppcb
ENV COPILOT_BACKEND=ollama COPILOT_BASE_URL=http://ollama:11434 COPILOT_MODEL=qwen3-vl:8b-instruct-q4_K_M
EXPOSE 8765
CMD ["uvicorn", "copilot.api:app", "--host", "0.0.0.0", "--port", "8765"]
