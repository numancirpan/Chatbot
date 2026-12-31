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

## Bölüm duyuruları (her sabah, kendiliğinden)

`duyuru-tarama` işi 05.17'den 14.17'ye kadar saat başı dener; ilk çalışan sekiz bölümün ve fakültenin duyuru sayfasını okur, sonucu `duyuru-verisi` dalındaki `duyurular.json` dosyasına yazar. Sunucu dosyayı 15 dakikada bir sorar; yeni duyuru yayın gerekmeden **Duyurular** sekmesine düşer. Altı saat içinde okunmuş site atlanır, açılmayan site sonraki denemeye kalır; 09.17 ve 14.17'de de açılmazsa iş kırmızı olur. Final haftalarında (3-10 Ocak ve 7-18 Haziran 2027) 14.00'ten sonra bütün siteler ve kaynaklar bir kez daha okunur; hafta bitince kendiliğinden eski düzene döner. GitHub hiç başlatmazsa açık duran hakem penceresi 07.00'den, ikinci turda 16.00'dan sonra başlatır. Hemen taramak için: **Actions > duyuru-tarama > Run workflow**. Ne değiştiği işin özet sayfasında yazar.

Yeni site eklemek için `data/duyuru_siteleri.json` dosyasına bir satır yeter. Ekteki dosyaların içi okunmaz, yalnız bağlantısı gelir (belge sunucusu GitHub'dan açılmıyor).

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

Fine-tune (eğitim verisi) betikleri kaldırıldı (20 Ara 2026): `build_finetune_datasets.py`
golden setin sorularından ve takip sorularından eğitim örnekleri üretiyordu. Ölçüm setinden
eğitim verisi üretmek modelin sınav sorularını ezberlemesi demektir; golden yalnız ölçüm için
kalır. Eski betikler git geçmişinde durur.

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
