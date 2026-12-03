# Production image for the SHL Assessment Recommender.
# Package the full-precision ONNX export of the existing embedding checkpoint.

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_XET=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app

COPY requirements-runtime.txt .
RUN python -m pip install "pip>=26.2" "setuptools>=84.1.0" \
    && python -m pip install -r requirements-runtime.txt "onnxruntime==1.32.0" "tokenizers==0.23.3" "huggingface-hub==2.5.0"

ENV SHL_ONNX_MODEL_DIR=/opt/shl-encoder
RUN python -c "import os; from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', allow_patterns=['onnx/model.onnx', 'tokenizer.json'], local_dir=os.environ['SHL_ONNX_MODEL_DIR'])"
ENV HF_HUB_OFFLINE=1

# Copy application code and the pre-built vector artifacts.
COPY app ./app
COPY agent ./agent
COPY llm ./llm
COPY vectorstore ./vectorstore
COPY scraper/catalog.json ./scraper/catalog.json

EXPOSE 8000

# Render/hosts inject $PORT; default to 8000 locally.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port \"${PORT:-8000}\""]
