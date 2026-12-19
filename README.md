# TEZ4 — Düzce Üniversitesi Öğrenci İşleri RAG Chatbot

## 📁 Klasör Yapısı

```
TEZ4/
├── api.py                  ← FastAPI servis katmanı
├── config.json              ← Taranacak URL'ler
├── chatbot_interface.py     ← Streamlit arayüzü (ANA UYGULAMA)
│
├── data/                    ← Tüm veri dosyaları (otomatik oluşur)
│   ├── knowledge_base.json  ← Ham crawler çıktısı
│   ├── chunks.json          ← İşlenmiş chunk'lar
│   ├── retrieval_finetune_data.json   ← Retrieval eğitim verisi
│   └── generation_finetune_data.json  ← Generation eğitim verisi
│
├── db/
│   └── chroma_db/           ← ChromaDB (otomatik oluşur)
│
├── core/
│   ├── chatbot.py           ← RAGChatbot: arama → kanıt → cevap akışı, sohbet hafızası
│   ├── retrieval.py         ← BM25, e5 embedding, model ve ChromaDB sabitleri
│   ├── intents.py           ← Soru konusu, program kapsamı, takip sorusu tespiti
│   ├── sources.py           ← Kaynak başlığı ve chunk metadata'sı
│   ├── prompts.py           ← Sistem cevapları, JSON şemaları, istemler, atıf ayıklama
│   ├── text.py              ← Türkçe metin normalleştirme ve yardımcılar
│   ├── llm.py               ← LLM sağlayıcıları (ollama / openai / stub)
│   └── settings.py          ← Ayarlar (.env)
│
├── frontend/                ← React arayüzü (Vite)
├── tests/                   ← Birim testleri ve Katman 1-3 ölçümleri
│
├── pipeline/                ← Veri hazırlama (1 kez çalıştırılır)
│   ├── crawler.py           ← Siteyi tara → data/knowledge_base.json
│   ├── smart_chunker.py     ← Temizle & böl → data/chunks.json
│   ├── create_vector_db.py  ← ChromaDB oluştur → db/chroma_db/
│   ├── build_finetune_datasets.py  ← Fine-tune JSON'larını üret
│   └── veri_kalite_test.py  ← Chunk kalitesini puanla
│
└── logs/
    └── crawler_log.txt      ← Crawler logları
```

## 🐳 Docker ile tek komutta çalıştırma

Python ve Node kurmadan API ile arayüzü birlikte açar:

```bash
ollama serve                  # LLM senin bilgisayarında (ayrı terminal)
docker compose up --build     # ilk seferde modelleri indirip ChromaDB'yi kurar
```

- Arayüz: http://localhost:5173
- API ve dokümantasyonu: http://localhost:8000/docs
- Ollama'yı da konteynerde çalıştırmak için: `docker compose --profile ollama up --build`
  ve `.env` dosyasına `OLLAMA_BASE_URL=http://ollama:11434`.
- LLM olmadan denemek için `.env` dosyasına `LLM_PROVIDER=stub` (cevaplar sahte, kaynaklar gerçek).

## 🚀 Kurulum ve Çalıştırma

### 1. Gereksinimleri Yükle
```bash
python -m venv .venv            # Python 3.12 onerilir
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Testleri de calistiracaksan `pip install -r requirements-dev.txt` (pytest ve httpx ekler).
Surumler sabit; yeni bir paket surumune gecmek icin `requirements.txt` guncellenir ve
GitHub Actions testleri gecmelidir.

### 2. Ollama'yı Başlat (ayrı terminal)
```bash
ollama serve
ollama pull qwen3.6:35b-a3b   # cevap modeli (~22 GB, 8 GB GPU + RAM ile calisir)
ollama pull gemma3:12b        # yalnizca Katman 2/3 hakemi icin
```

Dusuk donanimda daha kucuk modelle: `$env:CHATBOT_MODEL="qwen2.5:7b"` (daha hizli, daha cok
kanitla celisen cevap; olcumler `CHECKPOINT.md`).

### Ayarlar (`.env`)

Makineye göre değişen her şey `core/settings.py` üzerinden okunur. Örnek dosyayı kopyalayıp
değerleri değiştir:

```bash
cp .env.example .env    # Windows: copy .env.example .env
```

| Değişken | Varsayılan | Ne işe yarar |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | `ollama` (yerel), `openai` (OpenAI uyumlu servis) ya da `stub` (sahte, testler için) |
| `LLM_API_BASE_URL` / `LLM_API_KEY` | boş | Yalnızca `LLM_PROVIDER=openai` için servis adresi ve anahtarı |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama sunucusunun adresi |
| `CHATBOT_MODEL` | boş (kurulu ilk tercih) | Cevap modeli, ör. `qwen3:14b` |
| `CHATBOT_JUDGE_MODEL` | `qwen3.6:35b-a3b` | Katman 2/3 hakem modeli |
| `CHATBOT_ANSWER_NUM_CTX` / `CHATBOT_JUDGE_NUM_CTX` | `8192` / `16384` | Ollama bağlam uzunluğu |
| `CHATBOT_LLM_TIMEOUT` | `300` | LLM isteği zaman aşımı (saniye) |
| `CHATBOT_ENABLE_RERANKER` | `1` | `0` = reranker kapalı (hızlı, daha az isabetli) |
| `CHATBOT_QUERY_REWRITE` | `0` | `1` = aramadan önce soruyu LLM ile düzgün Türkçeye çevir (günlük dil, yazım hatası) |
| `CHATBOT_CORS_ORIGINS` | `http://localhost:5173,...` | React arayüzünün adresleri |

Ortam değişkeni tanımlıysa `.env`'deki değerin önüne geçer. `.env` Git'e girmez.

LLM'e ulaşılamazsa (ör. Ollama kapalı) API hata vermez: cevap yerine "dil modeline
ulaşılamıyor" notu ve soruyla en ilgili resmi kaynaklar döner. Katman 2/3 ölçümünde bu
cevaplar `llm_unavailable` olarak işaretlenir.

### 3. Veri Pipeline'ını Çalıştır (sadece ilk kez)
```bash
# Siteyi tara
python pipeline/crawler.py

# Akıllı chunk'lama yap
python pipeline/smart_chunker.py

# ChromaDB oluştur
python pipeline/create_vector_db.py

# Fine-tune veri setlerini üret
python pipeline/build_finetune_datasets.py
```

Not: `db/chroma_db/` Git'e eklenmez. Yeni makinede, DB silindiyse veya ChromaDB kayıt sayısı
`0` görünüyorsa aşağıdaki komutla yerelde yeniden üretin:

```bash
python pipeline/create_vector_db.py --rebuild
```

### 4. Uygulamayı Başlat
```bash
streamlit run chatbot_interface.py
```

Alternatif olarak HTTP API servisini başlatmak için:

```bash
uvicorn api:app --reload
```

React arayüzü (`frontend/`) bu API'yi kullanır. API çalışırken ayrı bir terminalde:

```bash
cd frontend
npm install
npm run dev
```

Arayüz http://localhost:5173 adresinde açılır. Cevap `/chat/stream` ucundan yazıldıkça ekrana gelir; arama ve incelenen kaynaklar beklerken gösterilir. API adresi varsayılan olarak
`http://localhost:8000`'dir; değiştirmek için `frontend/.env` dosyasına
`VITE_API_BASE_URL=...` yazılır. Her sohbet sekmesi kendi `session_id`'si ile
gider; API modelleri bir kez yükler, her oturuma yalnızca kendi sohbet geçmişini verir.

Arama, BM25 ve çok dilli `intfloat/multilingual-e5-small` vektör aramasının sıralamalarını
Reciprocal Rank Fusion ile birleştirir. Embedding modeli değişirse DB yeniden üretilmelidir:
`python pipeline/create_vector_db.py --rebuild`.

Ilk 20 aday cok dilli `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` ile yeniden siralanir.
Dusuk donanimda kapatmak icin: `$env:CHATBOT_ENABLE_RERANKER=0` (daha hizli, hit@5 ~8 puan dusuk).

### Testler

```bash
# Birim testleri — model, ChromaDB ve Ollama gerekmez (~10 sn)
python -m pytest -m "not models" -q

# Katman 1 — arama, Ollama gerekmez
$env:CHATBOT_ENABLE_RERANKER=0; python -m pytest tests -q   # hizli mod, ~25 sn
python -m pytest tests -q                                    # tam mod (uretim yolu), ~7 dk
python tests/test_retrieval.py                               # hit@5 raporu ve kacirilan sorular

# Katman 2 — cevap kalitesi, ikili dogrulama (Ollama + hakem model gerekir)
python tests/eval_answers.py --limit 20
```

Ilerleme ve olcumler: `CHECKPOINT.md`.

### 5. Dataset Audit Çalıştır
```bash
python pipeline/dataset_audit.py
```

Bu komut ham kayıt, chunk ve ChromaDB kayıt sayılarını birlikte gösterir. ChromaDB sayısı
`chunks.json` sayısından farklıysa vektör veritabanını yeniden oluşturun.

### 6. Golden Evaluation Çalıştır
```bash
python pipeline/evaluate_golden.py
```

`data/golden_questions.json` gerçek kullanıcı sorularından oluşan küçük bir regresyon setidir.
Bu test modeli eğitmez; cevapların beklenen bilgi, yasaklı ifade ve kaynak şartlarını sağlayıp
sağlamadığını kontrol eder. Hızlı kontrol için:

```bash
python pipeline/rag_smoke_test.py
```

Fine-tune veri setlerinin güncel durumunu özetlemek için:

```bash
python pipeline/finetune_dataset_audit.py
```

`build_finetune_datasets.py` veri üretimini Ollama'ya bağlı olmadan offline yapar; soru
varyantları ve takip soruları kullanılarak daha geniş retrieval/generation örnekleri üretir.

Fine-tune export dosyalarini olusturmak icin:

```bash
python pipeline/export_finetune_jsonl.py
```

Bu exportlar `data/exports/` altina yazilir. Her kayitta deterministik `train` /
`validation` split bilgisi ve generation tarafinda secilen `evidence_sentences`
alanlari bulunur.

### 7. Disaridan Hazirlanan Fine-Tune JSON URL'lerini Duzelt

Masaustunde veya baska bir klasorde hazirladiginiz `golden_questions.json`,
`retrieval_finetune_data.json` ve `generation_finetune_data.json` dosyalarindaki
ornek/fake URL'leri, projedeki `data/chunks.json` ile eslestirerek duzeltebilirsiniz:

```bash
python pipeline/suggest_dataset_urls.py ^
  --golden "C:\Users\Esra Kılıç\Desktop\Tübitak\golden_questions.json" ^
  --retrieval "C:\Users\Esra Kılıç\Desktop\Tübitak\retrieval_finetune_data.json" ^
  --generation "C:\Users\Esra Kılıç\Desktop\Tübitak\generation_finetune_data.json"
```

Bu komut orijinal dosyalari bozmaz; yanlarina `_url_suggestions.json` kopyalari uretir.
Eger dogrudan kendi dosyalarinizin ustune yazmak isterseniz `--apply` ekleyin:

```bash
python pipeline/suggest_dataset_urls.py ^
  --golden "C:\Users\Esra Kılıç\Desktop\Tübitak\golden_questions.json" ^
  --retrieval "C:\Users\Esra Kılıç\Desktop\Tübitak\retrieval_finetune_data.json" ^
  --generation "C:\Users\Esra Kılıç\Desktop\Tübitak\generation_finetune_data.json" ^
  --apply
```

Not: Script, her kayda `url_candidates` alanini ekler. Otomatik secim faydali bir baslangictir
ama nihai veri setinden once bu URL'leri gozle kontrol etmeniz onerilir.

## Cevaplama Mimarisi

Sistem model ağırlıklarına mevzuat ezberletmez. Bilgi `data/chunks.json` ve ChromaDB/BM25
arama katmanından gelir. Chatbot cevap üretmeden önce ilgili kaynaklardan kanıt cümlelerini
seçer; LLM yalnızca bu kanıtları resmi ve okunabilir Türkçe cevaba dönüştürmek için kullanılır.
Kanıt bulunamazsa cevap vermek yerine resmi belgelerde bilgiye ulaşılamadığını belirtmelidir.

## 🔄 Veriyi Güncellemek

```bash
python pipeline/crawler.py          # Yeni veriyi çek
python pipeline/smart_chunker.py    # Yeniden chunk'la
python pipeline/create_vector_db.py --rebuild  # DB'yi yenile
```

Kaynak kurallari `source_rules.json` dosyasindan yonetilir.
Bu dosyada yalnizca acikca gurultulu veya alakasiz URL oruntulerini dislayin;
veriyi gereksiz yere daraltmayin.

## 🧪 Chunk Kalitesini Test Et

```bash
# İlk 10 chunk'ı puanla
python pipeline/veri_kalite_test.py 10
```
