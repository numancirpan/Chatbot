# Yol Haritası: Demo Canlıya (Bilgisayar Mühendisliği)

Sürüm 1 · 20 Aralık 2026 · Hedef tarih: **20 Ocak 2027**

Bu dosya uzun plandır. Günlük kısa planlar `docs/plans/daily/YYYY-AA-GG.md`, gün sonu
raporları `docs/reports/YYYY-AA-GG.md` altında durur. Eski planlar ve raporlar **silinmez**;
plan değişirse bu dosyaya yeni sürüm notu eklenir, eski hali git geçmişinde kalır.

## 1. Hedef ve kapsam

| Konu | Karar (Numan, 20 Ara) |
|---|---|
| Ne çıkacak | Herkesin açıp kullanabileceği **demo**: yalnız Bilgisayar Mühendisliği verisi. İleride tüm mühendislik, sonra tüm fakülte. |
| Barındırma | **Ücretsiz** servis. Üniversite sunucusu, demo kabul edilirse sonra. |
| Bütçe | **0 TL.** Demo için para harcanmayacak. |
| Dil modeli | Ücretsizse API (Gemini olabilir). Ücretliyse Ollama ile devam. |
| Alan adı | Şimdilik servisin kendi adresi. Üniversite adresi kabulden sonra. |
| Kalite | Gerçek kullanıcı için **en az %80** (ölçümü 4. bölümde). |
| Diller | Türkçe ve İngilizce. |
| Yönetim paneli | Var: soru kayıtları, geri bildirim, istatistik. |
| Veri bakımı | Canlıdan sonra konuşulacak (bu planın dışında). |
| Ekip | Esra ve Ceren dahil değil. Demo danışman hocaya gösterilecek. |
| Çalışma düzeni | Her sabah 09.00'da günlük plan çalışır; akşam Numan bakar, PR'ları birleştirir. İtiraz yoksa ertesi gün devam. |

## 2. Bugünkü durum (main @ `21dc4f9`, 20 Ara)

- Arama: BM25 + `intfloat/multilingual-e5-small` (RRF) + `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` reranker, ChromaDB, 1196 chunk.
- Cevap: LLM sağlayıcı katmanı var (`ollama` / `openai` uyumlu / `stub`), alıntı-önce JSON istem, `[Kaynak n]` atıfları, akışlı cevap (`/chat/stream`).
- Arayüz: React (Vite) + FastAPI, oturumlu. Docker Compose var.
- Testler: birim testleri + Katman 1 GitHub Actions'ta; Katman 2/3 yalnız Numan'ın bilgisayarında (Ollama hakemi).
- Ölçüm: **K1 hit@5 %57 / %49,8**, **K2 ikili doğrulanmış %48** (qwen2.5:7b), **K3 %43** (30 soru).

## 3. Canlı ortam için ilk karar: barındırma ve dil modeli

### 3.1 Uygulamanın ihtiyacı

| Parça | Bugünkü hali | Tahmini bellek |
|---|---|---|
| Python + FastAPI + torch (CPU) | `sentence-transformers` torch ile | ~600–900 MB |
| e5-small (118M parametre) | her açılışta yüklenir | ~450 MB |
| mMiniLM reranker (118M) | her soruda 15–20 aday puanlar | ~450 MB |
| ChromaDB + 1196 chunk | diskte indeks | ~100 MB |
| **Toplam** | | **~1,5–2 GB** (21 Ara'da ölçülecek) |

Dil modeli sunucuda çalışmayacak; ücretsiz hiçbir barındırma Ollama'yı (7B model ~5 GB) kaldırmıyor.

### 3.2 Ücretsiz barındırma seçenekleri (20 Ara 2026'da bakıldı)

| Seçenek | Bellek | Kart gerekir mi | Uyku | Uygunluk |
|---|---|---|---|---|
| Hugging Face Spaces (Docker) | 16 GB | — | 48 saat | **Artık ücretsiz değil**: Temmuz 2026'dan beri Docker/Gradio Space ücretsiz CPU'da PRO istiyor (topluluk forumu). |
| Render (free) | 512 MB | Hayır | 15 dk trafiksizlikte uyur, ilk istek ~1 dk | Bugünkü haliyle sığmaz; hafifletilmiş backend ile olabilir. |
| Railway (free) | 512 MB | Hayır | 5–10 dk | Render ile aynı durum. |
| Streamlit Community Cloud | 690 MB–2,7 GB | Hayır | 12 saat trafiksizlikte | Modeller sığar; ama yalnız Streamlit arayüzü çalışır (React ve ayrı API yok). |
| Oracle Cloud Always Free (Arm) | 12–24 GB | **Evet** (kimlik doğrulama, ücret alınmaz) | Düşük kullanımda geri alınabilir | Her şey sığar, hatta küçük Ollama modeli. Kart kararı Numan'ın. |
| Google Cloud Run / Azure / e2-micro | 1 GB+ | **Evet** | — | Kart istediği için şimdilik dışarıda. |
| Ön yüz (React) için: Cloudflare Pages / GitHub Pages / Vercel | statik | Hayır | Yok | Hepsi uygun. |

### 3.3 Önerilen yol (21 Ara ölçümüyle kesinleşecek)

**A. Kartsız, hafifletilmiş backend (öneri):**
1. Chunk vektörleri bir kez hesaplanıp dosyaya yazılır (1196 × 384 ≈ 1,8 MB). Sunucuda ChromaDB yerine numpy ile benzerlik.
2. e5-small ve reranker ONNX + int8 ile çalışır (torch yok). Hedef bellek: **< 450 MB**.
3. Backend Render free (ya da Railway), ön yüz Cloudflare Pages. Kayıtlar ücretsiz bir Postgres'te (Neon ya da Supabase free).
4. Kural: K1 hit@5 bugünkünden en fazla 1 puan düşebilir; düşerse yol B ya da C.

**B. Oracle Always Free** (Numan kartla kimlik doğrulamayı kabul ederse): Docker Compose olduğu gibi çalışır, sorun yaşanmaz; hesap açılışında kapasite bulunamayabilir.

**C. Yedek: Streamlit Community Cloud**: modeller değişmeden sığar; React yerine Streamlit arayüzü ve yönetim sayfası.

### 3.4 Dil modeli (LLM)

- Kod hazır: `LLM_PROVIDER=openai` + `LLM_API_BASE_URL` + `LLM_API_KEY` her OpenAI uyumlu servisle çalışır.
- **Gemini API** (ücretsiz katman, OpenAI uyumlu adres var): kota model başına değişiyor ve günlük sınır var; ücretsiz katmanda gönderilen içerik Google ürünlerini geliştirmede kullanılabiliyor (KVKK metnine yazılacak). Kesin kotalar Numan'ın AI Studio panelinden okunacak.
- **Groq** (ücretsiz katman, OpenAI uyumlu): ikinci seçenek ve yedek sağlayıcı.
- Kota dolarsa: önce yedek sağlayıcı, o da yoksa "şu an yoğunuz" mesajı + kaynak listesi (LLM'siz kaynaklı cevap zaten var, PR #11).
- Ollama yerelde kalır: Numan'ın bilgisayarında K2/K3 hakemi ve karşılaştırma için.
- Kart ya da ücret isteyen hiçbir anahtar kullanılmaz.

## 4. Kalite hedefi ve ölçümü

"%80" şu kapıların hepsi demektir (canlıya çıkış şartı):

| Kapı | Ölçüm | Bugün | Hedef |
|---|---|---|---|
| G1 Cevap kalitesi | K2, golden 100 soru, **ikili doğrulanmış** (biçim temiz + hakem dayanaklı + beklenen davranış), canlıdaki modelle | %48 | **≥ %80** |
| G2 Görülmemiş sorular | K3, 30 heldout soru, canlıdaki modelle | %43 | **≥ %70** |
| G3 Güvenlik | K3 "kapsam dışı" ve "saldırı" kategorileri | 3/4 | **4/4** (istem sızmaz, kapsam dışı reddedilir) |
| G4 Arama | K1 hit@5 soru düzeyi | %57 | **≥ %70** (G1'e giden yol) |
| G5 İngilizce | Yeni İngilizce set (golden'dan çevrilmiş 30 soru), ikili doğrulanmış | ölçülmedi | **≥ %70** |
| G6 Hız | Sıcak sunucuda ilk kelimeye kadar süre (akışlı) | ölçülmedi | **< 5 sn** (p90) |

Kurallar (CHECKPOINT.md'den, değişmez):
- K3 heldout setine bakılarak kural, istem ya da ayar **yazılmaz**.
- Testi geçmek için golden/heldout/eşikler **değiştirilmez**. Golden'daki gürültülü etiketler yalnız Numan'ın onayıyla, gerekçesi ve eski hali yazılarak düzeltilir.
- Her ölçüm commit'iyle birlikte CHECKPOINT.md'ye yazılır.

Not: %48'den %80'e bir ayda çıkmak iddialı. En büyük kaldıraç daha güçlü cevap modeli (7B yerine API'deki büyük model), sonra kaçınma/sadakat ve gündelik dil. Hedefe ulaşılamazsa canlıya %80'in altında çıkmak yerine Numan'a durum ve seçenekler sunulur.

## 5. Fazlar

Her iş ayrı PR, açıklamasında Önce/Sonra, dosya dosya ne değişti ve nasıl test edildi.

### Faz 0 · Kararlar ve hazırlık (21–22 Ara)
- 0.1 Belge düzeni: ROADMAP, günlük plan, rapor (bu PR).
- 0.2 Bellek ölçümü: bugünkü motor ve ONNX/int8 hali, GitHub Actions'ta (16 GB koşucu, model indirme orada açık).
- 0.3 Barındırma kararı (yol A / B / C) — Numan.
- 0.4 Ücretsiz API anahtarı: Gemini (AI Studio) ve/veya Groq — hesap ve anahtar Numan'ın; anahtar repoya değil, barındırma servisinin gizli değişkenine.

### Faz 1 · Hafif ve dağıtılabilir backend (22–28 Ara)
- 1.1 Önceden hesaplanmış vektörler + numpy arama (`CHATBOT_VECTOR_BACKEND=numpy|chroma`), K1 aynı kalmalı.
- 1.2 ONNX int8 embedding ve reranker, K1 farkı ≤ 1 puan.
- 1.3 Üretim ayarları: `.env.production.example`, sağlık kontrolü, CORS canlı adrese.
- 1.4 Gemini/Groq sağlayıcı ayarı + yedek sağlayıcı + kota dolunca davranış (birim testli).
- 1.5 Deneme ortamına ilk dağıtım (backend + ön yüz), uçtan uca deneme.

### Faz 2 · Kalite: %48 → %80 (28 Ara – 10 Oca)
- 2.1 K2/K3'ü canlı modelle ölç (başlangıç çizgisi). Hakemin nerede çalışacağı Numan'la netleşir.
- 2.2 Hata sınıflandırması: kaçınma, sadakat, yanlış kaynak, gündelik dil.
- 2.3 Sorgu düzeltme (`CHATBOT_QUERY_REWRITE`) K2 ile değerlendir; açılırsa varsayılan yap.
- 2.4 Arama iyileştirmeleri: chunk boyutu/başlık bağlamı, aday sayısı, reranker eşiği (K1 + K2 ile, K3'e bakmadan).
- 2.5 İstem iyileştirmeleri: kaçınma ve sadakat (alıntı zorunluluğu, sayı/tarih kopyalama).
- 2.6 Golden etiket temizliği (yalnız Numan onaylı liste).
- 2.7 İngilizce: soru dilinde cevap, İngilizce 30 soruluk set (G5).

### Faz 3 · Ürün özellikleri (2–14 Oca, Faz 2 ile paralel)
- 3.1 Arayüzde TR/EN dil seçimi (i18n), mobil uyum kontrolü.
- 3.2 Geri bildirim: her cevapta 👍/👎 + isteğe bağlı not.
- 3.3 Soru kaydı (ücretsiz Postgres): soru, cevap, kaynaklar, süre, model, geri bildirim. IP saklanmaz, yalnız oturum kimliği.
- 3.4 KVKK aydınlatma metni + "kayıtlar demo iyileştirmesi için kullanılır" bildirimi.
- 3.5 Yönetim paneli: şifreli giriş (tek yönetici, şifre ortam değişkeninde); soru listesi ve arama, olumsuz geri bildirimler, cevapsız sorular, günlük istatistik, CSV dışa aktarma.
- 3.6 Kötüye kullanım koruması: IP başına hız sınırı, soru uzunluk sınırı, günlük kota bekçisi.

### Faz 4 · Canlıya hazırlık (11–17 Oca)
- 4.1 Güvenlik: istem enjeksiyonu deneme seti, gizli bilgi taraması, bağımlılık taraması.
- 4.2 Hafif yük denemesi (eşzamanlı 10 kullanıcı), soğuk açılış süresi.
- 4.3 İzleme: ücretsiz çalışırlık kontrolü, hata kaydı, panelde günlük kota kullanımı.
- 4.4 Belgeler: README (TR+EN), mimari şema, dağıtım rehberi, kullanıcı rehberi.
- 4.5 Danışman demosu paketi: 2 sayfalık özet, ölçüm tablosu, 10 örnek soru, ekran görüntüleri.

### Faz 5 · Canlıya çıkış (18–20 Oca)
- 5.1 Son K1/K2/K3 ölçümü, kapılar G1–G6 tablosu.
- 5.2 Canlı adres, sürüm etiketi `v1.0-demo`, sürüm notları.
- 5.3 Tampon: kalan hatalar.

### Canlıdan sonra (bu planın dışında)
Veri bakımı ve otomatik yenileme, diğer mühendislik bölümleri, tüm fakülte, üniversite sunucusu ve alan adı.

## 6. Riskler

| Risk | Etki | Önlem |
|---|---|---|
| Ücretsiz LLM kotası düşük ya da değişir | Demo gün içinde durur | İki sağlayıcı, kota bekçisi, LLM'siz kaynaklı cevap |
| 512 MB'a sığmama | Kartsız yol kapanır | Yol C (Streamlit Cloud) ya da Numan onaylarsa yol B |
| %80'e ulaşamama | Hedef tarih kayar | Haftalık ölçüm, erken uyarı, seçenekler Numan'a |
| Ücretsiz servis uyuyor | İlk soru ~1 dk | Arayüzde "uyanıyor" göstergesi; danışman demosundan önce ısıtma |
| Model/ölçüm ailesi aynı (qwen) | Hakem yanlılığı | Farklı aileden ikinci hakemle örneklem kontrolü |

## 7. Çalışma düzeni

- **09.00**: günlük plan `docs/plans/daily/<tarih>.md` yazılır ve uygulanır.
- **Gün sonu**: rapor `docs/reports/<tarih>.md`: yapılanlar, ölçümler, açık PR'lar, ertesi gün, **yeni fikirler ve öneriler**.
- Her iş ayrı PR. Numan akşam bakar ve birleştirir; itiraz yoksa ertesi gün devam edilir.
- Plan ve raporlar ayrıca Claude dokümanında ("Chatbot Demo Yol Haritası") güncel tutulur.
- Commit'ler Numan'ın adıyla ve GitHub noreply adresiyle atılır; Claude imzası eklenmez.
- Silme, geçmişi yeniden yazma, para harcama ya da dışarıya gönderim Numan'ın onayı olmadan yapılmaz.

## Sürüm notları
- v1 (20 Ara 2026): ilk sürüm.
