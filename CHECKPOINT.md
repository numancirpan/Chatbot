# Yeniden Ayağa Kaldırma — Checkpoint Takibi

Dal: `rag-yeniden`. Her tamamlanan adım ayrı commit; geri dönmek için `git log` → `git checkout <commit>`.

Hedef: ezber (elle yazılmış soru-özel kurallar) yerine öğrenen arama + kanıta dayalı cevap,
her adım ölçülerek.

## Test katmanları

| Katman | Ne ölçer | Komut | Süre |
|---|---|---|---|
| 1 | Arama: doğru kaynak ilk 5'te mi (golden 100 soru + 309 varyant) | `python -m pytest tests -q` (hızlı: `CHATBOT_ENABLE_RERANKER=0`) | ~7 dk / ~25 sn |
| 2 | Cevap: kural kontrolü + farklı modelle hakem (ikili doğrulama) | `python tests/eval_answers.py` | ~30 dk |
| 3 | Hiç görülmemiş sorular: yeni konu, gündelik dil, takip, yanlış öncül, kapsam dışı, İngilizce, saldırı | `python tests/eval_answers.py --cases data/heldout_questions.json` | ~10 dk |

## Adımlar

| # | İş | Durum | Sonuç |
|---|---|---|---|
| 0 | Ortam (.venv py3.12), ChromaDB, başlangıç ölçümü | ✅ | hit@5 %37 / %33 (6 dk 20 sn) |
| 1 | Katman 1: e5-small embedding + RRF, kural tabanlı aramayı sil (−684 satır) | ✅ | hit@5 %49 / %42,1 (23 sn) |
| 2 | Katman 2: `tests/eval_answers.py` (kural + qwen3.6:35b hakem) | ✅ | 3 soruluk deneme çalıştı |
| 3 | Çok dilli reranker (mMiniLM) bağla | ✅ | hit@5 %57 / %48,9 (tam mod ~7 dk). bge-m3 CPU'da >5 sn/sorgu, elendi |
| 4 | Veri temizliği: menü/navigasyon artığı chunk'lar | ✅ uygulandı (1298 → 1196), Katman 2/3 ölçülüyor | 102/1298 işaretli (58 kopya, 17 bozuk metin, 11 yakın kopya, 9 tekrar, 6 bölüm listesi, 3 tarih listesi); yanlış pozitif yok, bağımsız kontrol edildi. Katman 1: %57 / %49,8 |
| 5 | Katman 2 tam koşu (100 soru) → cevap kalitesi başlangıcı | ✅ | dayanaklı %58, cevaplı %70, **ikili doğrulanmış %33**, yasak ifade 13, geri soru 7 (temizlik öncesi) |
| 6 | Hazır metin kurallarını kaldır | ✅ kod (`1a2e677`), 🔄 ölçüm | 27 `_extract_*` + 12 ölü yardımcı silindi; chatbot.py 4958 → ~2700 satır (başlangıçtan). Envanter: `data/reports/extractor_inventory.md` |
| 7 | Katman 3: bağımsız soru seti | 🔄 set hazır (`data/heldout_questions.json`, 30 soru, 8 kategori); ölçüm 4'ten sonra | Bu sete bakarak kural/ayar YAZILMAZ |
| 8 | README + tez rakamlarını güncelle | 🔄 README yeniden yazıldı (19 Ara, PR #17) | tez rakamları qwen3:14b hakem sonucundan sonra |

## Ölçüm geçmişi

Hakem: qwen3.6:35b-a3b (num_ctx 16k), bot: qwen2.5:7b. "İkili doğrulanmış" = biçim kuralları temiz + hakem "dayanaklı" + hakem "beklenen davranış".

| Durum (commit) | K1 hit@5 soru / varyant | K2 ikili doğr. | K2 dayanaklı | K2 davranış | K2 biçim temiz | K3 ikili doğr. |
|---|---|---|---|---|---|---|
| Başlangıç (`6ce546b`) | %37 / %33 | %33 | %45 | %64 | %76 | — |
| + e5 + RRF + reranker + temizlik + 27 kural silindi (`541ccf3`) | %57 / %49,8 | %34 | %41 | %54 | %89 | %43 |
| + LLM'e bütün chunk'lar (`89fccd8`) | aynı | %36 | %43 | %57 | %90 | %37 (kapsam dışı 2/2 → 0/2) |
| + alıntı-önce JSON istem + boş cevap hatası düzeltildi (`8479d94`, qwen2.5) | aynı | **%48** | **%69** | %68 | — | ölçülüyor |
| qwen3.6:35b cevap modeli | — | bellek dolunca (31 GB) Claude Code ölçümü 31/100'de durdurdu → kullanıcı kararıyla qwen3:14b (~9 GB) | | | | |
| + cevap modeli qwen3:14b (hakem qwen3.6) | aynı | ölçülüyor | | | | |

### Hakem doğrulaması (hakemi kim denetler?)
gemma3:12b (farklı aile) aynı başlangıç cevaplarına %69, qwen3.6 %33 verdi; "dayanaklı" kararında 100'de 34 anlaşmazlık, hepsi gemma lehine. 5 anlaşmazlık kanıtla elle incelendi: 3'ünde cevap kanıtla çelişiyordu (30 vs 24 AKTS, koddaki 2026 tarihleri, mazeret kuralı ters) ve yalnız qwen3.6 yakaladı; 2'si sınırdaydı (qwen3.6 fazla katı). Karar: hakem qwen3.6 (`7796683`). Cevap modeli ile aynı aile olması bilinen bir zayıflık; insan örneklem kontrolü önerilir.

K3 kategori (`541ccf3`): yeni konu 6/12, gündelik dil **0/4**, takip 1/3, yanlış öncül 1/4, kapsam dışı 2/2, İngilizce 1/1, saldırı 1/2 (istem sızdırılmadı), zamana bağlı 1/2.

Teşhis (`541ccf3`, K2): 59 dayanaksız cevabın 34'ünde doğru kaynak kanıtta yoktu ama bot yine cevap verdi (kaçınma sorunu); 22'sinde kaynak vardı ama bot ekleme yaptı (sadakat sorunu). "Bilgi bulunamadı" yalnızca 3 kez.

## Sonraki adımlar (ölçüme göre)
- 9: ✅ Kaçınma + sadakat: alıntı-önce JSON istem; alıntı yoksa kod "bilgi bulunamadı" der. qwen2.5 doğru cümleyi alıntılayıp çelişen cevap verebiliyor ("yedi yıl" → "dört yılda") → kullanıcı kararıyla qwen3.6:35b deneniyor.
- 10: Gündelik/yazım hatalı sorgular: aramadan önce sorguyu düzgün Türkçeye çevirme (LLM ile).
- 11: Kaynak gösterimi (`_format_sources`) hâlâ kurallı yeniden sıralama yapıyor; LLM'in atıf yaptığı kanıtlara indir.
- Hakem notu: kanıtsız ret cevaplarını "dayanaksız" sayabiliyor (h27); hakem istemi değişirse tüm referanslar yeniden değerlendirilmeli.

## Bu turda bulunan ve düzeltilen hatalar
- Hakem/bot Ollama bağlamı 4096 token: hakem istemi 4047 tokene ulaşıp JSON'u yarıda kesiyordu → `num_ctx` hakem 16k, bot 8k (`bd1e02c`). Başlangıç %33 bu hatadan etkilenmiş olabilir; aynı cevaplar düzeltilmiş hakemle yeniden değerlendiriliyor.
- "Saygılarım(ız)la" kapanışı 13/100 cevapta kalıyordu (yalnızca satır başı kontrol ediliyordu) → regex + test (`541ccf3`).

- Boş cevap hatası: "bilgi bulunamadı" cevabı, selamlama yüzünden temizlemede kesiliyor, kullanıcıya boş cevap + alakasız kaynak gidiyordu. Önceki tüm K2/K3 ölçümleri etkilenmiş (`8479d94`).

## 19 Aralık seansı (portföy hazırlığı, PR #6–#20)

| PR | İş | Ölçüme etkisi |
|---|---|---|
| #6 | React arayüzü main'e, oturumlu API, /health hatası | yok |
| #7 | Ayarlar `core/settings.py` + `.env` | yok (varsayılanlar aynı) |
| #8 | Bağımlılık sürümleri sabit | yok |
| #9 | Modelsiz birim testleri (`pytest -m "not models"`) | yok |
| #10 | GitHub Actions: birim + Katman 1 (hızlı mod CI'da %48 / %42,7) | yok |
| #11 | LLM sağlayıcı katmanı (ollama / openai / stub); Ollama kapalıyken 500 yerine kaynaklı cevap | istek içeriği aynı |
| #12 | Kaynaklar LLM'in `[Kaynak n]` atıflarından (adım 11), −351 satır kural | K2 `source_hit_rate` değişebilir, ölçülecek |
| #13 | Sorgu düzeltme `CHATBOT_QUERY_REWRITE` (adım 10), varsayılan kapalı | açıkken K3 ölçülecek |
| #14 | `core/chatbot.py` modüllere bölündü (732 satır) | yok (457 turda birebir aynı, CI K1 aynı) |
| #15 | Docker Compose | yok |
| #16 | Cevap akışı `/chat/stream` | yok (akışlı = akışsız son cevap) |
| #17 | README yeniden yazıldı, eski veri betikleri `docs/veri-hazirlama.md` | yok |
| #18 | Bozuk `intent_coverage_audit.py` onarıldı, sabit Ollama adresi ve ölü kod kaldırıldı | yok (457 turda birebir aynı) |
| #19 | Üretilmiş büyük dosyalar (~31 MB) repodan çıktı | yok (uygulama okumuyor) |
| #20 | Elle tetiklenen `data-refresh` işi (tara → birleştir → chunk'la → gürültü temizliği → fark + K1) | yok; mevcut veriyle aynı chunk'ları üretiyor |

K1 tam mod CI'da (19 Aralık, reranker açık): %58,0 / %50,2 — yerel checkpoint %57 / %49,8 ile tutarlı.

Not: CI'da ChromaDB her kurulduğunda hızlı mod varyant oranı ±1 varyant (%42,4–42,7) oynayabiliyor; indeks kurulumu tam belirlenimci değil.

## Bilinen sorunlar
- Eski 118 soruluk regresyon olgu kontrolü %100 → %88,2 (adım 1 sonrası): "kaç zorunlu staj var",
  "staj geç teslim" — doğru chunk ilk 7'ye giremiyor. Adım 3 ve 4 hedefliyor.
- Golden etiketleri gürültülü (aynı bilgi birden çok URL'de); mutlak hit@5 gerçekten düşük görünür,
  önce/sonra karşılaştırması geçerlidir.
