# Production image for the SHL Assessment Recommender.
# The embedding model is baked into the image at build time so cold starts are
# fast and the container needs no network access to Hugging Face at runtime.

FROM python:3.11-slim

# System deps: build tools are only needed transiently for a couple of wheels.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# Install Python dependencies first (better layer caching).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the sentence-transformers model into the image.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy application code and the pre-built vector artifacts.
COPY app ./app
COPY agent ./agent
COPY llm ./llm
COPY vectorstore ./vectorstore
COPY scraper/catalog.json ./scraper/catalog.json

EXPOSE 8000

# Render/hosts inject $PORT; default to 8000 locally.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
