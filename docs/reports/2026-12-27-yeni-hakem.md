# 27 Aralık koşusu, yeni hakemle

Kaynak: `rapor/k2-2026-12-27-2` dalı (27 Aralık akşamki toplu koşu). Cevaplar aynı, yalnız puanlama değişti. Kurallar: [hakem yönergesi](../hakem-yonergesi.md). Bu puanlar yeni başlangıçtır; önceki qwen yüzdeleriyle kıyaslanmaz.

| Set | qwen (ikili doğrulanmış) | Yeni: hatasız | Yeni: tam doğru | eksik | yanlış | bulunamadı | uyuşmaz |
|---|---|---|---|---|---|---|---|
| K2 (94) | 90 (%95,7) | **79 (%84,0)** | 52 (%55,3) | 20 | 14 | 1 | 7 |
| K3 (30) | 27 (%90,0) | **27 (%90,0)** | 15 (%50,0) | 7 | 1 | 4 | 3 |
| Makine pilotu (20) | 20 (%100) | 19 | 15 | 4 | 1 | 0 | 0 |

- Hatasız: hiçbir okumada "yanlış" denmeyen cevap. K2'de bir uyuşmaz cevap da (`yatay_gecis_004`) bir okumada yanlış sayıldığı için hatasız değildir.
- K2 hedefi %90, yani 94'te 85. Yeni ölçüyle 6 cevap eksik.
- Makine pilotunun sınırı tam doğru sayısına bakar; 15/20 değişmedi.

## K2'deki 14 yanlış

qwen bunların 12'sini doğru saymıştı. Hepsi kanıt metniyle ayrıca karşılaştırıldı.

**Başka bir grubun kuralı, soran öğrencinin kuralı gibi verilmiş (10):**

| Soru | Karışan kural |
|---|---|
| `burs_001`, `burs_002`, `burs_004` | Yalnız yabancı uyruklu öğrencilere açık Türkiye Bursları |
| `ogrenci_belgesi_transkript_001` | Eğitim Fakültesi'nin e-posta adresi |
| `ogrenci_belgesi_transkript_006` | Sosyal transkript ve gelen Erasmus öğrencileri |
| `sinavlar_002` | Hazırlık sınıfının 40 ortalama şartı |
| `staj_003` | 50 günlük birleştirilmiş stajın teslim yolu |
| `staj_004` | İşletmede Mesleki Eğitim sözleşmesinin sigorta şartı |
| `muafiyet_intibak_004` | Kayıt donduranların süresi, hazırlıktan feragat edenlere |
| `muafiyet_intibak_005` | Yatay geçiş sonuçlarının ilan yeri |

**Diğer (4):**

- `sinavlar_001`: final için ayrıca mazeret sınavı yapılmadığı söylenmiyor, yapılıyormuş gibi anlaşılıyor.
- `ogrenci_belgesi_transkript_002`: akademik transkript yerine sosyal transkript; bilgi kanıtta varken "yok" deniyor.
- `ders_kaydi_005`: takvimde mazeretli ders kaydı satırı varken "belgelerde tarih yok" deniyor.
- `burs_006`: ders başarısızlığı soruluyor, disiplin cezası anlatılıyor.

## Sınırlar

- Puanlayan da cevapları kontrol eden de aynı model ailesi. Bu yüzden her koşuda birkaç cevaba Numan da bakar.
- K2'nin 28 cevabı ve pilotun tamamı, yönergenin taslağıyla yapılan ilk denemede okundu. Karar tanımları aynıydı, yalnız "bulunamadı" değeri sonradan eklendi.
- K3'te yalnız sayılar yazılır, sorular kural yazmak için kullanılmaz.
