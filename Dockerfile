FROM node:22-bookworm-slim AS web-build
WORKDIR /ui
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
COPY docs/figures/validation.png ./public/validation.png
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 && pip install --no-cache-dir -r requirements.txt
COPY echomamba/ echomamba/
COPY api/ api/
COPY models/manifest.json models/manifest.json
COPY artifacts/full-best.pt artifacts/full-best.pt
COPY --from=web-build /ui/dist web/dist
RUN useradd --create-home worker
USER worker
EXPOSE 8000
CMD ["uvicorn","api.main:app","--host","0.0.0.0","--port","8000"]
