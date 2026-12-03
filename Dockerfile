# Stage 1: Build static React + 3Dmol.js bundle
FROM node:20-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: FastAPI + PyTorch single-server image
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ABCAN_HOST=0.0.0.0 \
    ABCAN_PORT=8000

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py optimize.py predict.py ./
COPY scripts/ ./scripts/
COPY ckpt/pre-trained_model.pt ./ckpt/pre-trained_model.pt
COPY data/M305.csv data/1AHW.pdb data/2B2X.pdb data/architecture.png ./data/
COPY data/pdbs/ ./data/pdbs/
COPY data/splits/ ./data/splits/
COPY results/ ./results/
COPY tests/ ./tests/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

EXPOSE 8000
CMD ["python", "server.py"]
