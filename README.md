# Düzce Üniversitesi Öğrenci İşleri RAG Chatbot

Düzce Üniversitesi öğrencilerinin yönetmelik, staj, sınav, ders kaydı ve mezuniyet gibi sorularını
**üniversitenin resmi belgelerine dayanarak** cevaplayan, Türkçe bir RAG (Retrieval-Augmented
Generation) asistanı. Bilgisayar Mühendisliği bitirme projesi olarak geliştirildi.

- Cevaplar yalnızca resmi belgelerden alınan kanıtlara dayanır; her iddia `[Kaynak n]` ile belgeye bağlanır.
- Kanıt yoksa uydurmaz: "Bu konuda resmi belgelerde bilgiye ulaşılamadı" der.
- Model yerel çalışır (Ollama); öğrenci soruları dışarıya gitmez.

## Nasıl çalışır

```mermaid
flowchart LR
    S([Öğrenci sorusu]) --> Q[Sorgu hazırlama<br/>takip sorusu, kapsam]
    Q --> B[BM25<br/>kelime araması]
    Q --> E[e5 vektör araması<br/>ChromaDB]
    B --> R[RRF ile birleştirme]
    E --> R
    R --> X[Çok dilli reranker<br/>ilk 20 aday]
    X --> K[İlk 5 kanıt]
    K --> L[LLM - Ollama<br/>önce alıntı, sonra cevap]
    L --> C([Cevap + atıf yapılan kaynaklar])
```

1. **Veri:** `pipeline/crawler.py` üniversitenin mevzuat, akademik takvim, fakülte ve duyuru sayfalarını (PDF ve Word dahil) tarar; `smart_chunker.py` metni anlamlı parçalara böler. Şu an 1.196 parça.
2. **Arama:** kelime tabanlı BM25 ile çok dilli `intfloat/multilingual-e5-small` vektör araması paralel çalışır, sonuçlar Reciprocal Rank Fusion ile birleşir. İlk 20 aday `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` ile yeniden sıralanır.
3. **Cevap:** LLM'e ilk 5 kanıt bütün halinde verilir. Model JSON biçiminde önce soruyu cevaplayan cümleleri kanıtlardan **aynen alıntılar**, sonra cevabı yazar. Alıntı yoksa kod "bilgi bulunamadı" der; böylece model kanıtsız cevap veremez.
4. **Kaynaklar:** kullanıcıya gösterilen kaynaklar, modelin `[Kaynak n]` ile atıf yaptığı kanıtlardır.

## Ölçüm

Kalite üç katmanda ölçülür. Kural ya da ayar, Katman 3 setine bakılarak **yazılmaz**.

| Katman | Ne ölçer | Sonuç |
| --- | --- | --- |
| 1 — Arama | Doğru kaynak ilk 5 sonuçta mı (100 soru + 309 varyant) | soru **%57**, varyant **%49,8** (başlangıç %37 / %33) |
| 2 — Cevap | 100 soru; biçim kuralları + farklı bir modelle hakem: dayanaklı mı, beklenen davranış mı ("ikili doğrulama") | ikili doğrulanmış **%48**, dayanaklı **%69** (başlangıç %33 / %45) |
| 3 — Görülmemiş sorular | 30 soru: yeni konu, günlük dil, takip, yanlış öncül, kapsam dışı, İngilizce, istem saldırısı | ikili doğrulanmış **%43** |

Cevap modeli `qwen2.5:7b`, hakem `qwen3.6:35b-a3b`. Ayrıntılı ölçüm geçmişi ve her adımın etkisi: [`CHECKPOINT.md`](CHECKPOINT.md).
Katman 1 her PR'da GitHub Actions'ta otomatik çalışır.

## Teknolojiler

Python 3.12 · FastAPI · React + Vite · Ollama · ChromaDB · sentence-transformers · rank-bm25 · LangChain · pytest · GitHub Actions · Docker

## Hızlı başlangıç (Docker)

```bash
ollama serve                  # LLM senin bilgisayarında (ayrı terminal)
ollama pull qwen2.5:7b
docker compose up --build     # ilk seferde modelleri indirip ChromaDB'yi kurar
```

- Arayüz: http://localhost:5173
- API ve dokümantasyonu: http://localhost:8000/docs
- Ollama'yı da konteynerde çalıştırmak için: `docker compose --profile ollama up --build` ve `.env` dosyasına `OLLAMA_BASE_URL=http://ollama:11434`.
- LLM olmadan denemek için `.env` dosyasına `LLM_PROVIDER=stub` (cevaplar sahte, arama ve kaynaklar gerçek).

## Geliştirme kurulumu

```bash
python -m venv .venv            # Python 3.12 önerilir
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
python pipeline/create_vector_db.py --rebuild   # ChromaDB Git'te yok, yerelde üretilir
```

Ollama (ayrı terminal):

```bash
ollama serve
ollama pull qwen2.5:7b        # cevap modeli
ollama pull qwen3.6:35b-a3b   # yalnızca Katman 2/3 hakemi için (~22 GB)
```

Uygulama:

```bash
uvicorn api:app --reload                      # API: http://localhost:8000
cd web && npm install && npm run dev          # arayüz: http://localhost:5174
```

Cevap `/chat/stream` ucundan yazıldıkça ekrana gelir. Her sohbet sekmesi kendi `session_id`'si ile
gider; API modelleri bir kez yükler, her oturuma yalnızca kendi sohbet geçmişini verir.
Eski Streamlit arayüzü de duruyor: `streamlit run chatbot_interface.py`.

### Ayarlar (`.env`)

Makineye göre değişen her şey `core/settings.py` üzerinden okunur: `cp .env.example .env`
(Windows: `copy .env.example .env`), sonra değerleri değiştir. Ortam değişkeni tanımlıysa
`.env`'deki değerin önüne geçer; `.env` Git'e girmez.

| Değişken | Varsayılan | Ne işe yarar |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | `ollama` (yerel), `openai` (OpenAI uyumlu servis) ya da `stub` (sahte, testler için) |
| `LLM_API_BASE_URL` / `LLM_API_KEY` | boş | Yalnızca `LLM_PROVIDER=openai` için servis adresi ve anahtarı |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama sunucusunun adresi |
| `CHATBOT_MODEL` | boş (kurulu ilk tercih) | Cevap modeli, ör. `qwen3:14b` |
| `CHATBOT_JUDGE_MODEL` | `qwen3.6:35b-a3b` | Katman 2/3 hakem modeli |
| `CHATBOT_ANSWER_NUM_CTX` / `CHATBOT_JUDGE_NUM_CTX` | `8192` / `16384` | Ollama bağlam uzunluğu |
| `CHATBOT_LLM_TIMEOUT` | `300` | LLM isteği zaman aşımı (saniye) |
| `CHATBOT_ENABLE_RERANKER` | `1` | `0` = reranker kapalı (daha hızlı, hit@5 ~8 puan düşük) |
| `CHATBOT_QUERY_REWRITE` | `0` | `1` = aramadan önce soruyu LLM ile düzgün Türkçeye çevir |
| `CHATBOT_TRANSLATE_ENGLISH` | `1` | İngilizce soruyu yalnızca arama için LLM ile Türkçeye çevir (İngilizce soruda +1 LLM isteği) |
| `CHATBOT_CORS_ORIGINS` | `http://localhost:5173,...` | React arayüzünün adresleri |

LLM'e ulaşılamazsa (ör. Ollama kapalı) API hata vermez: "dil modeline ulaşılamıyor" notu ve
soruyla en ilgili resmi kaynaklar döner.

## Testler ve ölçüm

```bash
# Birim testleri: model, ChromaDB ve Ollama gerekmez (~20 sn)
python -m pytest -m "not models" -q

# Katman 1: arama, Ollama gerekmez
$env:CHATBOT_ENABLE_RERANKER=0; python -m pytest -m models -q   # hızlı mod, ~25 sn
python -m pytest -m models -q                                    # tam mod, ~7 dk
python tests/test_retrieval.py                                   # hit@5 raporu ve kaçırılan sorular

# Katman 2 ve 3: cevap kalitesi (Ollama + hakem model gerekir)
python tests/eval_answers.py --limit 20
python tests/eval_answers.py --cases data/heldout_questions.json
```

## Klasör yapısı

```
├── api.py                 FastAPI: /chat, /chat/stream, /health, /reset-memory
├── core/
│   ├── chatbot.py         RAGChatbot: arama → kanıt → cevap akışı, sohbet hafızası
│   ├── retrieval.py       BM25, e5 embedding, model ve ChromaDB sabitleri
│   ├── intents.py         Soru konusu, program kapsamı, takip sorusu tespiti
│   ├── sources.py         Kaynak başlığı ve chunk metadata'sı
│   ├── prompts.py         Sistem cevapları, JSON şemaları, istemler, atıf ayıklama
│   ├── sohbet.py          Selam, duygu ve kriz mesajları: hazır metinler, modele istek gitmez
│   ├── text.py            Türkçe metin normalleştirme
│   ├── llm.py             LLM sağlayıcıları (ollama / openai / stub)
│   └── settings.py        Ayarlar (.env)
├── web/                   React arayüzü (TypeScript, Vite); üniversiteye özel ayarlar: src/config/site.ts
├── frontend/              Önceki arayüz; artık yayınlanmıyor
├── pipeline/              Veri toplama, parçalama, ChromaDB, veri denetimleri
├── data/                  Ham veri, chunk'lar, test soru setleri, ölçüm raporları
├── tests/                 Birim testleri ve Katman 1-3 ölçümleri
├── docs/                  Ek belgeler
├── Dockerfile, docker-compose.yml
└── CHECKPOINT.md          Adım adım geliştirme ve ölçüm geçmişi
```

Veriyi yeniden toplama, veri denetimleri ve ince ayar veri setleri: [`docs/veri-hazirlama.md`](docs/veri-hazirlama.md).
