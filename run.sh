#!/usr/bin/env bash
# Start the FastAPI backend and the Gradio UI. Ctrl+C stops both.
#   ./run.sh            → API on http://localhost:8080, UI on http://localhost:7860
set -euo pipefail
cd "$(dirname "$0")"

if [ -f .env ]; then set -a; . ./.env; set +a; fi
if [ -z "${MODEL_ACCESS_KEY:-}" ]; then
  echo "MODEL_ACCESS_KEY is not set: run 'cp .env.example .env' and paste your key into .env" >&2
  exit 1
fi

PY="${PYTHON:-.venv/bin/python}"
[ -x "$PY" ] || PY=python3
API_PORT="${API_PORT:-8080}"
UI_PORT="${UI_PORT:-7860}"

# Stop early with a clear message if something already uses the ports (e.g. an earlier run.sh)
for port in "$API_PORT" "$UI_PORT"; do
  if command -v lsof >/dev/null && lsof -ti ":$port" >/dev/null 2>&1; then
    echo "Port $port is already in use (another run.sh?). Stop it with:  kill \$(lsof -ti :$port)" >&2
    echo "or choose other ports:  API_PORT=8081 UI_PORT=7861 ./run.sh" >&2
    exit 1
  fi
done
export UI_PORT

# 1. Backend
"$PY" -m uvicorn app.main:app --host 127.0.0.1 --port "$API_PORT" &
API_PID=$!
trap 'kill "$API_PID" 2>/dev/null || true' EXIT INT TERM

# 2. Wait until it answers (up to 30 s)
for _ in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:$API_PORT/healthz" >/dev/null; then break; fi
  sleep 0.5
done

# 3. UI (in the foreground; it calls the backend over HTTP)
API_URL="http://127.0.0.1:$API_PORT" "$PY" ui.py
