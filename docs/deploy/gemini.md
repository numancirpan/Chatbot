# Gemini API anahtarı (ücretsiz katman)

Anahtarı **Numan** oluşturur. Anahtar **asla** sohbete, commit'e ya da PR'a yazılmaz.

## 1. Anahtarı oluştur
1. https://aistudio.google.com adresine Google hesabınla gir.
2. **Get API key → Create API key** (yeni proje oluşturabilir).
3. **Faturalandırmayı (billing) açma.** Ücretsiz katman faturasız çalışır.
4. AI Studio'daki kullanım / hız sınırları sayfasında ücretsiz kotası olan **Flash** modelinin adını not al ve bana yalnız **model adını** yaz.

Ücretsiz katmanda gönderilen içerik Google'ın ürünlerini geliştirmede kullanılabilir. Numan bunu kabul etti (20 Ara);
canlıdaki KVKK aydınlatma metninde de yazacak.

## 2. Anahtarı uygulamaya ver (repoya girmeden)
Kod hazır: `LLM_PROVIDER=openai` her OpenAI uyumlu servisle çalışır, Gemini'nin de böyle bir adresi var.

**a) Oracle sunucusunda** (`~/chatbot/.env`, git bu dosyayı yok sayar):
```bash
cd ~/chatbot
nano .env
```
```
LLM_PROVIDER=openai
LLM_API_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
LLM_API_KEY=<anahtar>
CHATBOT_MODEL=<AI Studio'daki model adı>
```
```bash
chmod 600 .env
```

**b) GitHub Actions için** (bulutta K2 cevaplarını üretmek için):
Repo → **Settings → Secrets and variables → Actions → New repository secret**
- Name: `GEMINI_API_KEY`
- Secret: anahtar

GitHub sırrı şifreli saklar; iş kayıtlarında `***` olarak görünür.

**c) Kendi bilgisayarında** (yerel deneme): proje klasöründeki `.env` dosyasına (a)'daki satırlar.

## 3. Anahtar sızarsa
AI Studio → API keys → anahtarı sil, yenisini oluştur, a/b/c'deki yerlerde değiştir.
