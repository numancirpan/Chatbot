# 28 Aralık akşam toplu ölçümü

29 Aralık için hazırlanan dal, Numan'ın isteğiyle aynı akşam ölçüldü.

**Ölçülen sürüm:** güncel main (4e0870f) ve üç açık PR.

- #123: çift anadal ve yandalda yeni tarihli yönerge esas
- #125: başka bölümün ders kodunda kodun sahibi söylenir
- #127: özel grup belgeleri soru o grubu anmadıkça geride kalır

Sabahki koşudan farkı bu üç PR ile main'e yeni giren #119, #120 ve #126. #126 yalnız mk09'un cevap anahtarını değiştirir.

**Setler:** golden 94, heldout 30, Makine pilotu 25 soru. Canlı ayarlar: hafif arama, reranker kapalı, 20 parça.

**Karşılaştırılacak sonuç (28 Aralık sabahı, koşu 18):**

| Set | qwen | qwen, sıkı istem | Elle |
|---|---|---|---|
| Golden (K2) | 90/94 | 88/94 hatasız, 13 şüpheli | en çok 87/94 |
| Heldout (K3) | 28/30 | 23/30 hatasız | bakılmadı |
| Makine pilotu | 24/25 | 20/25 | 19/25 |

Pilot sınırı 25 soruda 20 doğru.
