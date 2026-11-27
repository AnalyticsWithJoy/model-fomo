# Optional: one container running the backend (internal, :8080) and the Gradio UI (:7860).
#   docker build -t model-fomo .
#   docker run --env-file .env -p 7860:7860 model-fomo
FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY static ./static
COPY models.yaml ui.py run.sh ./
ENV PYTHON=python UI_HOST=0.0.0.0 UI_PORT=7860 DB_PATH=/tmp/fomo.db
EXPOSE 7860
CMD ["./run.sh"]
