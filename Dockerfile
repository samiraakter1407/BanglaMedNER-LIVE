FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NER_MODEL_DIR=artifacts/banglabert-ner/best_model \
    LABEL_SCHEMA_PATH=data/processed/label_schema.json \
    CONCEPT_INDEX_DIR=artifacts/concept_index \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    API_BASE_URL=http://127.0.0.1:8000

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r requirements.txt

COPY src/ ./src/
COPY data/processed/ ./data/processed/
COPY artifacts/ ./artifacts/

EXPOSE 8000 8501
