# API imaji: FastAPI + RAG motoru. Modeller ve ChromaDB imaj olusturulurken hazirlanir,
# boylece konteyner acilir acilmaz cevap verebilir (internet gerekmez).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

# GPU olmayan sunucu icin kucuk CPU torch; sonra projenin sabit surumleri
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

COPY core/ core/
COPY pipeline/ pipeline/
COPY data/chunks.json data/knowledge_base.json data/
COPY api.py .

# Kod modelleri local_files_only=True ile yukler: once indirilir, sonra ChromaDB kurulur
RUN python -c "from sentence_transformers import CrossEncoder, SentenceTransformer; \
from core.retrieval import EMBEDDING_MODEL_NAME, RERANKER_MODEL_NAME; \
SentenceTransformer(EMBEDDING_MODEL_NAME); CrossEncoder(RERANKER_MODEL_NAME)" \
 && python pipeline/create_vector_db.py --rebuild

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
