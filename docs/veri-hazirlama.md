# Veri hazırlama, denetim ve ince ayar veri setleri

Bu sayfa ana README'den taşındı: chatbot'u çalıştırmak için gerekmeyen, veri üzerinde çalışırken kullanılan betikler.

## Veriyi güncellemek

```bash
python pipeline/crawler.py                     # 1) Siteyi tara -> data/knowledge_base.json
python pipeline/merge_supplemental_sources.py  # 2) Elle eklenen kaynakları birleştir
python pipeline/smart_chunker.py               # 3) Chunk'la -> data/chunks.json
python pipeline/noise_audit.py --apply         # 4) Menü/kopya artığı chunk'ları temizle
python pipeline/create_vector_db.py --rebuild  # 5) Vektör DB'yi yenile
python pipeline/data_diff.py ESKI_KLASOR data  # İsteğe bağlı: eski veriyle farkı göster
```

2–4. adımlar mevcut `knowledge_base.json` üzerinde çalıştırıldığında repodaki `chunks.json` bayt bayt aynı çıkar; yani bu sıra şu anki verinin üretildiği sıradır.

### GitHub Actions ile

Bilgisayar açık değilken: GitHub'da **Actions > data-refresh > Run workflow**. İş 1–4. adımları çalıştırır, eski veriyle farkı ve yeni veriyle Katman 1 ölçümünü özet sayfasına yazar. Repoya bir şey yazmaz; yeni `knowledge_base.json` ve `chunks.json` dosyaları işin sayfasındaki **yeni-veri** artifact'ından indirilir, uygunsa bir PR ile eklenir.

Kaynak kurallari `source_rules.json` dosyasindan yonetilir.
Bu dosyada yalnizca acikca gurultulu veya alakasiz URL oruntulerini dislayin;
veriyi gereksiz yere daraltmayin.

## Chunk kalitesini puanlamak

```bash
# İlk 10 chunk'ı puanla
python pipeline/veri_kalite_test.py 10
```

## Dataset denetimi
```bash
python pipeline/dataset_audit.py
```

Bu komut ham kayıt, chunk ve ChromaDB kayıt sayılarını birlikte gösterir. ChromaDB sayısı
`chunks.json` sayısından farklıysa vektör veritabanını yeniden oluşturun.

## Eski golden değerlendirmesi (Aralık 2026 öncesi)
```bash
python pipeline/evaluate_golden.py
```

Güncel ölçüm `tests/` altındaki 3 katmanlı yapıdır (ana README, "Testler ve ölçüm"). Bu betik eski yapıdan kalmıştır.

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

Üretilen `data/retrieval_finetune_data.json`, `data/generation_finetune_data.json` ve `data/exports/` repoda tutulmaz (`.gitignore`). Gerektiğinde bu betiklerle yeniden oluşturulabilir (ilk betik uzun sürer), ya da son halleri git geçmişinden geri alınabilir (`git checkout f7160ed -- data/exports data/retrieval_finetune_data.json data/generation_finetune_data.json`):

```bash
python pipeline/build_finetune_datasets.py
python pipeline/export_finetune_jsonl.py
```

Fine-tune export dosyalarini olusturmak icin:

```bash
python pipeline/export_finetune_jsonl.py
```

Bu exportlar `data/exports/` altina yazilir. Her kayitta deterministik `train` /
`validation` split bilgisi ve generation tarafinda secilen `evidence_sentences`
alanlari bulunur.

## Dışarıda hazırlanan fine-tune JSON'larındaki URL'leri düzeltmek

Masaustunde veya baska bir klasorde hazirladiginiz `golden_questions.json`,
`retrieval_finetune_data.json` ve `generation_finetune_data.json` dosyalarindaki
ornek/fake URL'leri, projedeki `data/chunks.json` ile eslestirerek duzeltebilirsiniz:

```bash
python pipeline/suggest_dataset_urls.py ^
  --golden "C:\yol\klasor\golden_questions.json" ^
  --retrieval "C:\yol\klasor\retrieval_finetune_data.json" ^
  --generation "C:\yol\klasor\generation_finetune_data.json"
```

Bu komut orijinal dosyalari bozmaz; yanlarina `_url_suggestions.json` kopyalari uretir.
Eger dogrudan kendi dosyalarinizin ustune yazmak isterseniz `--apply` ekleyin:

```bash
python pipeline/suggest_dataset_urls.py ^
  --golden "C:\yol\klasor\golden_questions.json" ^
  --retrieval "C:\yol\klasor\retrieval_finetune_data.json" ^
  --generation "C:\yol\klasor\generation_finetune_data.json" ^
  --apply
```

Not: Script, her kayda `url_candidates` alanini ekler. Otomatik secim faydali bir baslangictir
ama nihai veri setinden once bu URL'leri gozle kontrol etmeniz onerilir.
