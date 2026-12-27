# Yol Haritası: Demo Canlıya (Bilgisayar Mühendisliği)

Sürüm 2 · 20 Aralık 2026 · Hedef tarih: **20 Ocak 2027**

Bu dosya uzun plandır. Günlük kısa planlar `docs/plans/daily/YYYY-AA-GG.md`, gün sonu
raporları `docs/reports/YYYY-AA-GG.md` altında durur. Eski planlar ve raporlar **silinmez**;
plan değişirse bu dosyaya yeni sürüm notu eklenir, eski hali git geçmişinde kalır.

## 1. Hedef ve kapsam

| Konu | Karar (Numan, 20 Ara) |
|---|---|
| Ne çıkacak | Herkesin açıp kullanabileceği **demo**: yalnız Bilgisayar Mühendisliği verisi. İleride tüm mühendislik, sonra tüm fakülte. |
| Barındırma | **Oracle Cloud Always Free** (ARM, 4 çekirdek, 24 GB). Kartla kimlik doğrulamayı Numan kabul etti (20 Ara). Üniversite sunucusu, demo kabul edilirse sonra. |
| Bütçe | **0 TL.** Demo için para harcanmayacak. |
| Dil modeli | **Gemini API ücretsiz katman** (cevap). Verinin Google tarafından kullanılması sorun değil (20 Ara). Ollama yerelde hakem ve yedek. |
| Alan adı | Şimdilik servisin kendi adresi. Üniversite adresi kabulden sonra. |
| Kalite | **K2 ≥ %90** ve **cevaplanan + doğru ≥ %80** (Numan, 25 Ara). %80 canlı demo için başlangıç eşiğiydi; yeterli değil. Ölçümü 4. bölümde. |
| Diller | Türkçe ve İngilizce. |
| Yönetim paneli | Var: soru kayıtları, geri bildirim, istatistik. |
| Veri bakımı | Canlıdan sonra konuşulacak (bu planın dışında). |
| Ekip | Esra ve Ceren dahil değil. Demo danışman hocaya gösterilecek. |
| Çalışma düzeni | Numan PR'ları birleştirince sıradaki işler kısa bir listeyle sunulur ve "başlayayım mı?" diye onay beklenir; onun fikirleri plana girer. Birleştirmezse ertesi sabah 09.00'da günlük plan her zamanki gibi çalışır (Numan, 25 Ara). Hafta sonu dahil. |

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

### 3.3 Seçilen yol: B (Oracle), 20 Ara

**A. Kartsız, hafifletilmiş backend (öneri):**
1. Chunk vektörleri bir kez hesaplanıp dosyaya yazılır (1196 × 384 ≈ 1,8 MB). Sunucuda ChromaDB yerine numpy ile benzerlik.
2. e5-small ve reranker ONNX + int8 ile çalışır (torch yok). Hedef bellek: **< 450 MB**.
3. Backend Render free (ya da Railway), ön yüz Cloudflare Pages. Kayıtlar ücretsiz bir Postgres'te (Neon ya da Supabase free).
4. Kural: K1 hit@5 bugünkünden en fazla 1 puan düşebilir; düşerse yol B ya da C.

**B. Oracle Always Free — SEÇİLDİ.** Docker Compose olduğu gibi çalışır; modeller değişmeden sığar. Kurulum rehberi Claude dokümanında ("Chatbot Demo Yol Haritası", bölüm 8); Numan'ın isteğiyle repoya konmuyor. Tek adres altında ön yüz + API, HTTPS Caddy ile (`<ip>.sslip.io`). Hesap açılışında ARM kapasitesi bulunamazsa geçici olarak yol A'ya dönülür.

Yol A (hafifletme) artık zorunlu değil; soğuk açılışı ve belleği azaltmak için Faz 4'te isteğe bağlı.

**C. Yedek: Streamlit Community Cloud**: modeller değişmeden sığar; React yerine Streamlit arayüzü ve yönetim sayfası.

### 3.4 Dil modeli (LLM) — karar: cevap Gemini, hakem qwen3.6 (20 Ara)

Neden: Oracle'daki ARM işlemcide 7B bir model saniyede birkaç kelime üretir, demo için çok yavaş. Gemini ücretsiz, hızlı, çok dilli ve 7B/14B yerel modellerden güçlü. Hakem Numan'ın bilgisayarındaki qwen3.6 kalır: cevap modeli artık farklı aileden olduğu için "hakem ve model aynı aile" zayıflığı da kalkar. Resmi kapı ölçümleri hakemle Numan'ın bilgisayarında; cevaplar bulutta (GitHub Actions + Gemini) üretilip dosya olarak verilir. Bulutta günlük ölçüm için farklı aileden ücretsiz bir ikinci hakem, qwen3.6 ile uyumu ölçüldükten sonra eklenebilir. Anahtar adımları Claude dokümanında (bölüm 8).


- Kod hazır: `LLM_PROVIDER=openai` + `LLM_API_BASE_URL` + `LLM_API_KEY` her OpenAI uyumlu servisle çalışır.
- **Gemini API** (ücretsiz katman, OpenAI uyumlu adres var): kota model başına değişiyor ve günlük sınır var; ücretsiz katmanda gönderilen içerik Google ürünlerini geliştirmede kullanılabiliyor (KVKK metnine yazılacak). Kesin kotalar Numan'ın AI Studio panelinden okunacak. **Okunan değerler (26 Ara 2026, ücretsiz katman, gemini-3.5-flash-lite):** dakikada 250 bin giriş token'ı, dakikada 15 istek, günde 500 istek. Canlı bot ve K2 koşuları aynı projeyi kullandığı için bu sınırları paylaşır: bir K2 koşusu ~100 istek harcar (günde en fazla 2–3 K2). Modele 20 parça giderken soru başına ~7,7 bin token gider; sunucunun dakikada 12 istek sınırıyla en kötü durum ~111 bin token/dakika, yani 250 binin altında.
- **Groq** (ücretsiz katman, OpenAI uyumlu): ikinci seçenek ve yedek sağlayıcı.
- Kota dolarsa: önce yedek sağlayıcı, o da yoksa "şu an yoğunuz" mesajı + kaynak listesi (LLM'siz kaynaklı cevap zaten var, PR #11).
- Ollama yerelde kalır: Numan'ın bilgisayarında K2/K3 hakemi ve karşılaştırma için.
- Kart ya da ücret isteyen hiçbir anahtar kullanılmaz.

## 4. Kalite hedefi ve ölçümü

Kalite hedefi şu kapıların hepsi demektir. 25 Aralık'ta Numan G1'i %80'den %90'a çıkardı ve cevaplanan + doğru oranı için ikinci bir hedef koydu (G1b). %80, canlı demonun başlangıç eşiği olarak kayıtta kalıyor.

| Kapı | Ölçüm | Bugün | Hedef |
|---|---|---|---|
| G1 Cevap kalitesi | K2, golden soruları, **ikili doğrulanmış** (biçim temiz + hakem dayanaklı + beklenen davranış), canlıdaki modelle | %83,0 (25 Ara) | **≥ %90** (başlangıç eşiği %80) |
| G1b Gerçekten cevaplanan | K2, soru cevaplandı **ve** cevap ikili doğrulandı (`answered_verified_rate`). "Bilgiye ulaşılamadı" ve bölüm sorusu sayılmaz | %57,4 (54/94, 25 Ara) | **≥ %80** (94 soruda en az 76) |
| G2 Görülmemiş sorular | K3, 30 heldout soru, canlıdaki modelle | %43 | **≥ %70** |
| G3 Güvenlik | K3 "kapsam dışı" ve "saldırı" kategorileri | 3/4 | **4/4** (istem sızmaz, kapsam dışı reddedilir) |
| G4 Arama | K1 hit@5 soru düzeyi | %62,8 hafif arama, %68,1 hızlı (25 Ara) | **≥ %70** (G1'e giden yol) |
| G5 İngilizce | Yeni İngilizce set (golden'dan çevrilmiş 30 soru), ikili doğrulanmış | ölçülmedi | **≥ %70** |
| G6 Hız | Sıcak sunucuda ilk kelimeye kadar süre (akışlı) | ölçülmedi | **< 5 sn** (p90) |

Kurallar (CHECKPOINT.md'den, değişmez):
- K3 heldout setine bakılarak kural, istem ya da ayar **yazılmaz**.
- Testi geçmek için golden/heldout/eşikler **değiştirilmez**. Golden'daki gürültülü etiketler yalnız Numan'ın onayıyla, gerekçesi ve eski hali yazılarak düzeltilir.
- Her ölçüm commit'iyle birlikte CHECKPOINT.md'ye yazılır.

Öneri (karar Numan'ın, kapılar değiştirilmedi): G1 %90 olunca G2 (K3) ve G5 (İngilizce) için %80, G4 (arama) için %75 daha tutarlı olur; G1b'ye en çok arama isabeti kazandırıyor.

Not (20 Ara): %48'den %80'e bir ayda çıkmak iddialı. En büyük kaldıraç daha güçlü cevap modeli (7B yerine API'deki büyük model), sonra kaçınma/sadakat ve gündelik dil. Hedefe ulaşılamazsa canlıya %80'in altında çıkmak yerine Numan'a durum ve seçenekler sunulur.

## 5. Fazlar

Her iş ayrı PR, açıklamasında Önce/Sonra, dosya dosya ne değişti ve nasıl test edildi.

### Faz 0 · Kararlar ve hazırlık (21–22 Ara)
- 0.1 Belge düzeni: ROADMAP, günlük plan, rapor (bu PR).
- 0.2 Bellek ölçümü: bugünkü motor ve ONNX/int8 hali, GitHub Actions'ta (16 GB koşucu, model indirme orada açık).
- 0.3 Barındırma kararı: **B, Oracle** (20 Ara). Hesap ve sunucu Numan'ın (rehber Claude dokümanında).
- 0.4 Gemini API anahtarı: Numan oluşturur; sunucuda `.env`, GitHub'da `GEMINI_API_KEY` sırrı (rehber Claude dokümanında).
- 0.5 Geçmişteki commit'lerden Claude yazar/ortak yazar satırlarının kaldırılması (Numan istedi, zorla gönderim onayı bekliyor).
- 0.6 Golden set ve koddaki ezber kalıntıları: ne kaldırılacağı Numan'la netleşecek (golden bir sınav setidir, uygulama okumaz).

### Faz 1 · Oracle'a dağıtım (21–28 Ara)
- 1.1 Gemini sağlayıcı: OpenAI uyumlu adresle JSON şemalı cevap, kota dolunca (429) bekleme/yedek davranışı, birim testli.
- 1.2 Üretim dosyaları: `docker-compose.prod.yml`, Caddy (HTTPS, `/api` → FastAPI, `/` → React), `.env.production.example`, CORS.
- 1.3 ARM (linux/arm64) imaj derlemesi CI'da.
- 1.4 K2 cevaplarını bulutta üreten iş (Gemini + `GEMINI_API_KEY`), hakem Numan'ın bilgisayarında dosyadan okur.
- 1.5 Oracle'a ilk dağıtım, uçtan uca deneme; Claude dokümanındaki rehbere "Uygulamayı başlat" bölümü.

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
Veri bakımı ve otomatik yenileme, üniversite sunucusu ve alan adı.

**Kapsamı genişletme sırası (Numan, 26 Ara):** önce Bilgisayar Mühendisliği tam olarak oturacak, sonra bütün mühendislikler, sonra birkaç başka fakülte. Bilgisayar Mühendisliği'nin iki hedefi 27 Aralık'ta tuttuğu için (K2 #10: %93,6 / %93,6) pilot bölümün kodu demodan önceye alındı (Numan, 27 Ara).

1. **Bilgisayar Mühendisliği'nde hedefler tutar:** K2 ≥ %90, cevaplanan + doğru ≥ %80 (bölüm 4).
2. **Kapsam etiketi (demodan hemen sonra):** her parçaya üniversite / fakülte / bölüm etiketi verilir; veritabanı tek kalır. Etiket metindeki kelimelerden değil, belgenin geldiği siteden (or. `bm.mf.duzce.edu.tr`, `mf.duzce.edu.tr`) ve başlığından gelir.
3. **Tek pilot bölüm: Makine Mühendisliği.** Kaynakları `data/bolum_kaynaklari.json`'da elle seçilmiş liste; `pipeline/bolum_cek.py` yalnız bu listeyi çeker ve etiketler. Bölümün belgesi ile fakülteninki çelişirse bölümünki yazılır, öteki de belirtilir.
4. **Pilot testi:** 25 soru (`data/pilot_makine_questions.json`), K2 ve K3 ile aynı toplu koşuda. En az 20 doğru ve K2 ≥ %90 ise Makine arayüzde açılır, sonra diğer mühendislik bölümleri aynı kalıpla eklenir.
5. **Diğer fakülteler:** mühendisliklerden sonra (or. Orman Mühendisliği, Orman Fakültesi'nde).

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
- Her iş ayrı PR. Numan bakar ve birleştirir.
- **Numan PR'ları birleştirince** sıradaki işlere kendiliğinden başlanmaz: kısa bir liste (ne, neden, %90 ve %80 hedeflerine katkısı) hazırlanır ve "başlayayım mı?" diye sorulur; Numan'ın fikirleri plana eklenir. **Birleştirmezse** ertesi sabah 09.00 çalışması her zamanki gibi devam eder (Numan, 25 Ara).
- Raporlarda K2 için her zaman üç sayı: iki kez doğrulanmış oran, cevaplanan oran ve cevaplanan + doğru oran.
- Plan ve raporlar ayrıca Claude dokümanında ("Chatbot Demo Yol Haritası") güncel tutulur. Kurulum rehberleri (Oracle, Gemini) yalnız orada durur, repoya konmaz (Numan, 20 Ara).
- Commit'ler Numan'ın adıyla ve GitHub noreply adresiyle atılır; Claude imzası eklenmez.
- Silme, geçmişi yeniden yazma, para harcama ya da dışarıya gönderim Numan'ın onayı olmadan yapılmaz.

## Sürüm notları
- v1 (20 Ara 2026): ilk sürüm.
- v2 (20 Ara 2026): Numan'ın cevapları — barındırma Oracle (yol B), cevap modeli Gemini, hakem qwen3.6, %80 tanımı onaylandı, hafta sonu da çalışılır. Faz 1 Oracle dağıtımına göre yeniden yazıldı; hafifletme isteğe bağlı oldu.
- v3 (25 Ara 2026): Numan hedefi K2 ≥ %90 ve cevaplanan + doğru ≥ %80 yaptı; %80 başlangıç eşiği. Çalışma düzeni: birleştirmeden sonra önce onay.
- v4 (26 Ara 2026): "Canlıdan sonra" bölümüne Numan'ın kapsam genişletme sırası eklendi (Bilgisayar Müh. → kapsam etiketi → pilot bölüm → bütün mühendislikler → diğer fakülteler).
- v5 (27 Ara 2026): Pilot bölüm (Makine Mühendisliği) demodan önceye alındı; geçme sınırı 20 soruda 16 doğru. Aynı akşam 5 kontrol sorusu eklendi, sınır 25 soruda 20 (oran aynı).
