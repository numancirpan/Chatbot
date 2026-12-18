# RAG Evaluation Summary

- Generated: 2026-12-06T23:21:00
- Total answers: 118

## Metrics

- clean_answer_rate: 97.46%
- source_coverage_rate: 85.59%
- answerable_source_coverage_rate: 95.28%
- no_direct_answer_rate: 0.0%
- noisy_source_rate: 0.0%
- student_affairs_redirect_rate: 2.54%
- scope_clarification_rate: 0.0%
- expectation_pass_rate: 88.24%

## Group Quality

- Bilgisayar Muhendisligi Staj: 82.35% clean (14/17), flags={"student_affairs_redirect": 3}
- Yaz Okulu: 100.0% clean (12/12), flags={}
- Ders Kaydi ve Add-Drop: 100.0% clean (14/14), flags={}
- Devamsizlik ve Sinavlar: 100.0% clean (16/16), flags={}
- Not Sistemi ve Mezuniyet: 100.0% clean (13/13), flags={}
- Belgeler ve Idari Konular: 100.0% clean (15/15), flags={}
- Karma Orta-Zor Sorular: 100.0% clean (15/15), flags={}
- Staj Hafiza Akisi: 100.0% clean (4/4), flags={}
- Mezuniyet Sonrasi Staj Raporu: 100.0% clean (3/3), flags={}
- Yaz Okulu Baglam Akisi: 100.0% clean (3/3), flags={}
- Belge Islemleri Akisi: 100.0% clean (3/3), flags={}
- Ders Kaydi Akisi: 100.0% clean (3/3), flags={}

## High Risk Items

- No high risk items.

## Factual Expectation Checks

- Passed: 30/34
- [bm_staj_sayisi_iki] Bilgisayar Muhendisligi Staj / Bilgisayar muhendisliginde kac zorunlu staj var? | missing_required=['2']; missing_any_groups=[['Staj 1', 'BM399'], ['Staj 2', 'BM499']]; missing_source_title=True | sources: -
- [bm_staj_gec_teslim_surec] Bilgisayar Muhendisligi Staj / Stajimi zamaninda teslim etmezsem bilgisayar muhendisligi icin surec nasil isler? | missing_any_groups=[['sabit bir son tarih bulunmadigi', 'yaklasik 30 gun'], ['staj komisyonu'], ['gec teslim icin otomatik', 'acikca belirtilmiyor']] | sources: Bilgisayar Mühendisliği - Staj SSS
- [bm_tek_cift_staj_genel] Karma Orta-Zor Sorular / Bilgisayar muhendisligi ogrencisiyim, stajimi yapmadim ve tek dersim kaldi; tek/cift ders sinavina girebilir miyim? | missing_source_title=True | sources: Tek/Çift Ders Sınavları Hakkında SSS, 2025-2026 Akademik Takvim, BUTUNLEME, TEK DERS VE CIFT DERS SINAVLARI
- [mezuniyet_sadece_ders_yeterli_degil] Karma Orta-Zor Sorular / Mezuniyet icin sadece dersleri gecmek neden yeterli olmayabilir? | missing_source_title=True | sources: -
