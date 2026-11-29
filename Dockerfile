FROM node:22-bookworm-slim AS web-build
WORKDIR /ui
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 && pip install --no-cache-dir -r requirements.txt
COPY echomamba/ echomamba/
COPY api/ api/
COPY models/manifest.json models/manifest.json
COPY artifacts/full-best.pt /app/full-best.pt
ENV ECHO_MODEL=/app/full-best.pt
COPY --from=web-build /ui/dist web/dist
RUN useradd --create-home worker && chmod 0444 /app/full-best.pt
USER worker
RUN python -c "import os; from echomamba.inference import load_model; load_model(os.environ['ECHO_MODEL'])"
EXPOSE 8000
CMD ["uvicorn","api.main:app","--host","0.0.0.0","--port","8000"]
