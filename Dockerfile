# Production image for the SHL Assessment Recommender.
# The embedding model is baked into the image at build time so cold starts are
# fast and the container needs no network access to Hugging Face at runtime.

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app

# Install Python dependencies first (better layer caching).
COPY requirements.txt .
RUN python -m pip install "pip>=26.2" \
    && python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.14.1" \
    && python -m pip install -r requirements.txt

# Pre-download the sentence-transformers model into the image.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
RUN python -m pip install "setuptools>=84.1.0"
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
