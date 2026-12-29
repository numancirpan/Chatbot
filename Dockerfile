# API imaji: FastAPI + RAG motoru, 1 GB RAM'li sunucuya sigacak sekilde hafif.
#
# 1. asama (hazirlik): e5 modelinin ONNX hali indirilir, int8'e sikistirilir ve her parcanin
#    vektoru hesaplanir (pipeline/build_vectors.py). Internet yalniz bu asamada gerekir.
# 2. asama (calisan imaj): yalniz sikistirilmis model, vektorler ve kod kopyalanir.
#    torch, sentence-transformers ve ChromaDB yok; api ~780 MB yerine ~390 MB tutar.
#    Reranker torch ister, bu imajda kapali (CHATBOT_ENABLE_RERANKER=0).
#
# Reranker'li tam kurulum gerekirse imaj disinda: pip install -r requirements.txt

FROM python:3.12-slim AS hazirlik

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/tmp/hf
WORKDIR /app
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt onnx==1.24.0 huggingface_hub==1.33.0
COPY core/ core/
COPY pipeline/ pipeline/
COPY data/chunks.json data/bolum_kaynaklari.json data/
RUN python pipeline/build_vectors.py


FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CHATBOT_VECTOR_BACKEND=light \
    CHATBOT_ENABLE_RERANKER=0

WORKDIR /app

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY core/ core/
COPY data/chunks.json data/knowledge_base.json data/belge_etiketleri.json data/bolum_kaynaklari.json data/
# Cevabin altindaki hazir sorular ve bulunamayinca gosterilen iletisim (core/next_steps.py)
COPY data/onerilen_sorular.json data/bolum_iletisim.json data/
COPY api.py .
COPY --from=hazirlik /app/models/e5-onnx/ models/e5-onnx/
COPY --from=hazirlik /app/db/vectors/ db/vectors/

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
