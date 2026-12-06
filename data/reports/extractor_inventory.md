# Extractor inventory: `core/chatbot.py` direct-answer layer

Read-only analysis, 2026-12-07. Source: `core/chatbot.py` (4336 lines) at branch `rag-yeniden`, plus working-tree edits that were present when this was read.
Hit lists were computed by calling only `asks_*`, `normalize_text`, `infer_query_scope`, `is_program_specific_query`, `is_follow_up_query`, `get_confirmed_day_count` and `is_short_factual_query`. `RAGChatbot` was never instantiated and no model was run.
Labels: **[V]** verified (code read and/or computed), **[I]** inferred (not executed end to end).

## How the layer works

`chat()` → `generate_response(search_query, results)` → `_extract_direct_answer()`. If that returns text, the answer is returned **without the LLM**. `last_answer_context` is set to the retrieved context, or to a chosen support chunk in one case. **[V]**

Dispatch order in `_extract_direct_answer` (lines 3686-3899):

| # | step | gate |
|---|---|---|
| 0 | follow-up rewrite: `working_query = anchor + query` | `is_scope_clarification_query` / `is_follow_up_query` |
| 1 | inline: graduation ranking refusal | `asks_graduation_ranking` |
| 2 | `_extract_graduation_with_internship_answer` | `asks_graduation_with_incomplete_internship` |
| 3 | inline: temporary graduation document | `asks_temporary_graduation_document` |
| 4 | inline: exam schedule location | `asks_exam_schedule_location` |
| 5 | inline: summer school calendar tracking | `asks_yaz_okulu_calendar_tracking` |
| — | **early return None** if `is_program_specific_query(q)` (contains `staj`/`bm399`/... or any department) **and** no scope is resolved | |
| 6 | `_extract_post_upload_graduation_answer` | `asks_post_upload_graduation` |
| 7 | `_extract_post_upload_email_template_answer` | `asks_post_upload_email_template` + previous anchor query |
| 8 | `_extract_practical_course_attendance_answer` | `asks_practical_course_attendance` or `asks_attendance_limit` |
| 9 | `_extract_exam_and_grade_answer` | 9 sub-gates (see table) |
| 10 | `_extract_document_admin_answer` | 8 sub-gates |
| 11 | `_extract_registration_answer` | `asks_registration_date_or_process` / `asks_max_akts` / `asks_upper_course_with_failed_course` |
| 12 | `_extract_graduation_with_internship_answer` **(second call, dead: step 2 already returned)** | |
| 13 | `_extract_graduation_requirements_answer` | `asks_graduation_requirements` |
| 14 | `_extract_yaz_okulu_attendance_answer` | `asks_yaz_okulu_attendance` |
| 15 | `_extract_external_summer_school_answer` | `asks_external_summer_school_course` / `asks_yaz_okulu_equivalence_approval` |
| 16 | `_extract_staj_insurance_answer` | `asks_staj_insurance` |
| 17 | `_extract_yaz_okulu_duration_answer` | `asks_yaz_okulu_duration` |
| 18 | `_extract_yaz_okulu_start_answer` | `asks_yaz_okulu_start` |
| 19 | `_extract_yaz_okulu_final_week_answer` | `asks_yaz_okulu_final_week` |
| 20 | `_extract_yaz_staji_schedule_answer` | `asks_yaz_staji_schedule` |
| 21 | `_extract_disciplinary_scholarship_answer` | `asks_disciplinary_scholarship_loss` |
| 22 | `_extract_makeup_exam_with_missing_internship_answer` | `asks_makeup_exam_with_missing_internship` |
| 23 | `_extract_staj_report_submission_answer` | `asks_staj_report_submission` |
| 24 | `_extract_staj_application_answer` | `asks_staj_application` |
| 25 | `_extract_staj_documents_answer` | `asks_staj_documents` |
| 26 | `_extract_staj_missed_period_answer` | `asks_staj_missed_period` |
| 27 | `_extract_staj_count_answer` | `asks_staj_count` |
| 28 | `_extract_bm_staj_duration_answer` | `asks_staj_duration` + scope == bilgisayar_muhendisligi |
| 29 | `_extract_staj_duration_confirmation_answer` | `get_confirmed_day_count` ("25 gün mü") |
| 30 | `_extract_staj_timing_answer` | `asks_staj_timing` |
| 31 | `_extract_staj_course_registration_answer` | `asks_staj_course_registration` |
| 32 | inline: staj-duration sentence selector | `is_short_factual_query` and `asks_staj_duration` |

### Evidence scope (important)
Many extractors check their evidence against **`self.chunks` and/or `self.raw_records` (the whole corpus)**, not the retrieved `context`. **[V]** Every trigger phrase they look for exists in the corpus; I counted the records for each phrase in `chunks.json` + `knowledge_base.json`. So once their gate fires, these extractors **always** answer, whatever retrieval returned. Their evidence check is effectively "this sentence exists somewhere in the corpus":
corpus-wide: steps 2, 6, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 24, 25, 28, 30.
Retrieved context only: 21, 22, 23, 26 (non-BM branch), 27, 29, 31 (non-"unut" branch), 32.

## Main table

Origin: **H** = hardcoded facts written in code; **T** = fixed template, facts pulled by regex from the source; **S** = selects a sentence from the source; **R** = fixed refusal or deflection text (no facts). Most extractors are H with a trigger-phrase existence check, and the answer text never contains the matched source text.

"Gate hits" = questions in the 551-question pool where the gate fires (golden + variants + manual + follow-ups). "First" = the extractor is the earliest firing gate. Expectations = `regression_expectations.json` ids whose matched questions are routed here (computed).

| # | extractor | origin | hardcoded facts (quoted / summarised) | gate hits / first | dependent expectations |
|---|---|---|---|---|---|
| 1 | inline graduation ranking | R | "...elimde acik ve dogrudan bir resmi kaynak yok" | 1 / 1 | — |
| 2 | graduation_with_internship | **H** (always answers) | "Hayir. ... staj yukumlulugu eksikse gecici mezuniyet belgesi veya diploma islemleri tamamlanmis sayilmaz". Answers even if no supporting sentence is found; then forces `last_answer_context` to a "Diploma ve Mezuniyet" chunk | 4 / 4 | mezuniyet_staj_eksik, gecici_mezuniyet_staj_eksik |
| 3 | inline temporary graduation document | R/H | generic process text | 1 / 1 | — |
| 4 | inline exam schedule location | **H** | "Sinav programlari ... duyurulari, bolum/fakulte web sayfalari veya OBS uzerinden ilan edilir" | 1 / 1 | sinav_programi_yeri |
| 5 | inline yaz okulu calendar tracking | R/H | "akademik takvimi ve resmi duyuru sayfalarindan takip edilmelidir" | 1 / 1 | — |
| 6 | post_upload_graduation | **H** | "Mezun durumundaysaniz ... bolum staj komisyonuna e-posta ile degerlendirme talebinizi iletmeniz gerekir" | 1 / 1 | — |
| 7 | post_upload_email_template | **H** (invented content) | a full sample e-mail ("Konu: Staj raporu degerlendirme talebi ... Ogrenci Numarasi"); says the source has none | 1 / 1 | — (followup flow only) |
| 8 | practical_course_attendance | **H** + R fallback | "teorik bolum icin %70, uygulama bolumu icin %80 devam zorunlulugu ... raporlu olunan surenin de devamsizlik suresinden sayildigi" | 13 / 13 | devamsizlik_teorik_uygulama, raporlu_devamsizlik |
| 9 | exam_and_grade (9 branches) | **H** + R | bütünleme note replaces final; "Mazeret sinavi basvurusu ... 3 is gunu"; "en cok iki dersi kalan ogrenci"; "Staj dersine hic kayitlanmadiysaniz ... YZ notu" (copy of #22's facts); "DVZ alan ... tek/cift ders sinav hakki verilmez"; GANO = credit-weighted average. Branches for final date, course grade, required final and raported absence are pure deflection or H text with no evidence check | 45 / 44 | mazeret_uc_is_gunu, mazeret_rapor_gec_teslim, bm_tek_cift_staj_yz, bm_tek_cift_staj_genel (and raporlu_devamsizlik, where #8 fires first) |
| 10 | document_admin (8 branches) | **H** + R | "e-Devlet Kapisi ... islak imzali/onayli ... Ogrenci Isleri Burosu"; e-mail "ogrenciisleri.ef@duzce.edu.tr"; ÇAP "en az 2,72 ... en ust %20"; "2547 sayili ... 54. maddesi"; "askerlik tecil ... Rektorluk Ogrenci Isleri Dairesi Baskanligi"; yatay geçiş deflection | 63 / 63 | cap_ortalama_siralama, ogrenci_belgesi_e_devlet |
| 11 | registration (~12 branches) | **H** (dated) + R | "ders kayitlari 4 Subat 2026 - 13 Subat 2026 ... Danisman onaylari 4 Subat 2026 - 15 Subat 2026, ekle-sil haftasi 16 Subat 2026 - 18 Subat 2026"; "normal ders yuku icin 30 AKTS"; harç rule for second-shift students and extended-duration students. **The add/drop branch (l.3225) states "16 Subat 2026 - 18 Subat 2026" with no evidence check at all**; several other branches answer without evidence | 68 / 67 | ders_kaydi_tarih_bahar_2026, danisman_onayi, harc_ders_kaydi, danisman_onaysiz_ekle_sil_bitti |
| 13 | graduation_requirements | **H** (collected sentences are discarded) | "Mezuniyet icin temel kosul ... derslerin ve ... diger akademik yukumluluklerin tamamlanmis olmasidir" | 12 / 11 | mezuniyet_sadece_ders_yeterli_degil |
| 14 | yaz_okulu_attendance | **H** (selected sentences discarded) | "basari degerlendirmesinde devam durumu dikkate alinir ... universite disinda ... devam zorunlulugu aranmaz" | 11 / 11 | yaz_okulu_devam |
| 15 | external_summer_school | **H** (selected sentences discarded) | "baska universitelerden yaz okulu dersi alinabilmesi mumkundur ... bolum baskanliginin uygun gormesi ... AKTS farki varsa net karar bolumun..." The equivalence branch answers with no evidence | 14 / 12 | yaz_okulu_baska_universite, yaz_okulu_esdegerlik_onay, yaz_okulu_akts_esdegerlik |
| 16 | staj_insurance | **H** | "Bilgisayar Muhendisligi Staj SSS kaynagina gore zorunlu stajlarda sigorta islemleri okul tarafindan yurutulur ... gonullu staj, staj uzatma ... sigorta yapilmadigi" | 2 / 2 | bm_staj_sigorta_zorunlu, bm_gonullu_staj_sigorta_yok |
| 17 | yaz_okulu_duration | **T** | "5 hafta veya 7 hafta" is a hardcoded special case; week numbers and end dates come from regex | 1 / 1 | — |
| 18 | yaz_okulu_start | **T** | dates from regex; "Mühendislik Fakültesi" wording hardcoded | 2 / 2 | — |
| 19 | yaz_okulu_final_week | **T** | "Evet." + date range by regex | 1 / 1 | — |
| 20 | yaz_staji_schedule | **T** + H | period count and date range by regex; hardcoded caveat text | 2 / 2 | — |
| 21 | disciplinary_scholarship | R (inverse) | refuses when context **lacks** a burs rule; returns None when it finds one | 1 / 1 | — |
| 22 | makeup_exam_with_missing_internship | **H** | "Staj dersine hic kayitlanmadiysaniz ... hakkiniz yoktur", "YZ notu", "sadece dersten girebilir" | 3 / **0** (always shadowed by #9) | — (its expectations are served by #9) |
| 23 | staj_report_submission | **H** | "SBS'ye yüklenir", "sabit bir son tarih bulunmadığı", "yaklaşık 30 gün", "en geç 1 ay", plus the invented generalisation "geç teslim için otomatik burs kesintisi ... açık bir yaptırım yer almamaktadır" | 2 / 2 | bm_staj_gec_teslim_surec |
| 24 | staj_application | **H** | "Bilgisayar Muhendisligi staj basvurusu Staj Bilgi Sistemi uzerinden yapilir ... firmaya imzalatilir ... yuklenir" | 2 / 2 | — |
| 25 | staj_documents | **H** | "FR22 Staj Kabul ve Sozlesme, FR23 Staj Sicil Fisi, isveren degerlendirme anketi ..." | 2 / 1 | — |
| 26 | staj_missed_period | **H** | if "bilgisayar" is in the query: hardcoded answer **with no evidence check**; else "takip eden akademik yillarin staj donemlerinde", "6. yarıyıldan sonra kesintisiz 40 iş günü" | 2 / 2 | — |
| 27 | staj_count | **H** + T | "2 zorunlu staj ... Staj I (BM399) ve Staj II'dir (BM499)"; day count by regex (skips 50) | 2 / 2 | bm_staj_sayisi_iki |
| 28 | bm_staj_duration | **H** | "BM399 ve BM499 ... her zorunlu staj 25 is gunudur" | 6 / 3 | bm_staj_suresi_25_is_gunu |
| 29 | staj_duration_confirmation | **T**/S | numbers from the best-scored sentence; hardcoded "en az 20 iş günü" caveat when the value is 25 | 0 / 0 | — |
| 30 | staj_timing | **H** | "4. ve 6. yarıyılları izleyen yaz dönemlerinde ... 5. ve 7. yarıyıllarda BM399 ve BM499" | 1 / 1 (the manual question "...hangi yariyillardan sonra yapmali?") | — (no expectation covers it) |
| 31 | staj_course_registration | **H** | "unut"+"bilgisayar" branch: hardcoded with **no evidence check**; else "takip eden yarıyılda ... OBS'de alınması gerekir", "tekrar almanız gerekmez", "2. sınıfın yazında ... 3. sınıfın güz" | 3 / 1 | bm_staj_takip_yariyil, bm_staj_dersi_secimi_unutuldu |
| 32 | inline staj duration selector | **S** (closest to legitimate) | picks a sentence by score and reads N or N-M iş günü from it by regex | 6 / 0 (shadowed by #28) | — |

Totals: 551 questions; 254 hit at least one gate; 297 go straight to the LLM path; 46 are unscoped program-specific questions and get blocked after step 5. **[V]**

Note on expectations: the dependency is computed by routing (`question_contains` matched against the question pool, then first gate in order). Expectations whose `required_*` strings are **literally** the hardcoded wording (for example `"diploma islemleri tamamlanmis sayilmaz"`, `"sabit bir son tarih bulunmadigi"`, `"gec teslim icin otomatik"`, `"zorunlu stajlardan ayri"`, `"alinabilmesi mumkundur"`, `"bolum baskanliginin uygun gormesi"`, `"tum resmi sartlari"`, `"net karar"`) will fail with an LLM answer even if it is correct. Those expectations were written against the extractor text. **[V by string comparison]**

## Recommended removal order

Least risky and most memorised first. Each step should be followed by the retrieval and Layer-2 runs.

1. **Already dead or unreachable (zero risk):** the second `_extract_graduation_with_internship_answer` call (step 12); the second `asks_single_course_exam` block in `_extract_exam_and_grade_answer` (l.2993-3006; the first block always returns); `_extract_makeup_exam_with_missing_internship_answer` (first for 0 questions, always shadowed by #9); `_extract_staj_duration_confirmation_answer` (0 hits). Unused constants: `SOURCE_REF_PATTERN`, `SEMESTER_PAIR_PATTERN`, `SUMMER_AFTER_PATTERN`.
2. **Hardcoded facts with no evidence check (wrong-answer risk today):** the registration add/drop branch with fixed 2026 dates, plus the other 2025-2026 date branches (stale facts); the `staj_missed_period` "bilgisayar" branch; the `staj_course_registration` "unut"+"bilgisayar" branch; `post_upload_email_template` (invented content).
3. **BM-specific hardcoded staj answers that misfire for other departments:** `staj_application`, `staj_documents`, `staj_insurance`, `staj_timing`, `staj_count`, `bm_staj_duration`, `staj_report_submission`, `post_upload_graduation`. The gates only require *a* resolved scope, so for example "İnşaat mühendisliği staj başvurusu nasıl yapılır?" passes the early return (scope = insaat_muhendisligi) and gets the Bilgisayar Mühendisliği answer. **[V gate + corpus phrase; I end-to-end]** Dependent expectations: bm_staj_* (7 ids).
4. **General-regulation hardcoded answers:** `graduation_with_internship`, `graduation_requirements`, `yaz_okulu_attendance`, `external_summer_school`, `practical_course_attendance`, the `exam_and_grade` H branches, the `document_admin` H branches (e-Devlet, ÇAP 2,72, 2547/54, askerlik). These are mostly correct today but memorised. Dependent expectations: about 15 ids. Re-word those expectations to fact-level checks (for example `2,72`, `%70`/`%80`, `3 is gunu`, `e-Devlet`) before removing.
5. **Refusal/deflection branches (R):** graduation ranking, temporary graduation document, exam schedule location, calendar tracking, final dates, course grade, required final grade, yatay geçiş dates, disciplinary scholarship. These carry no facts. They exist to stop the LLM inventing an answer, so remove them only once the LLM path's NO_ANSWER behaviour is trusted (Layer-2 grounded rate).

**Worth keeping as legitimate structured extraction (if anything):** the regex-from-source templates for **dates and durations**: `yaz_okulu_duration`, `yaz_okulu_start`, `yaz_okulu_final_week`, `yaz_staji_schedule` and the inline staj-duration selector (#32). They pull numbers and dates from source text instead of memorising them. Even so, they are better turned into evidence-selection hints for the LLM than kept as final-answer generators: all except #32 search the whole corpus (`raw_records`), so they bypass retrieval, and none is currently tied to an expectation.

## Code that becomes dead if all extractors are removed

- **`asks_*` used only by the extractor layer:** `asks_post_upload_email_template`, `asks_yaz_okulu_calendar_tracking`; also `get_confirmed_day_count`. **[V]**
- **Used elsewhere only by soft scoring, not by answering:** `asks_graduation_ranking`, `asks_temporary_graduation_document`, `asks_staj_application` and `asks_staj_documents` survive only through `infer_query_topic`; `asks_period_count` only through `_evidence_focus_type`; `asks_yaz_okulu_final_week` only through `_source_support_score`. These can go, or fold into topic inference.
- **Patterns used only by extractors:** `WORKDAY_RANGE_PATTERN`, `WEEK_ENDING_PATTERN`, `SUMMER_SCHOOL_EXPLICIT_START_PATTERN`, `SUMMER_SCHOOL_RANGE_PATTERN`. **[V]**
- **`_candidate_score`:** its only caller is `_priority_evidence_sources` (l.4137). That method only activates for registration, grade or transfer queries (3 marker groups), so all the staj / yaz okulu / graduation / insurance / document / yaz stajı branches of `_candidate_score` (l.1621-1843) are **already practically dead** whether or not extractors stay. They only run when a query also matches a registration/grade/transfer gate. **[V caller; I practical]** The live part is the token overlap, the tie-break for registration/grade/transfer, and the year bonus.
- **`_priority_evidence_sources`:** not dead. It feeds both `_format_sources` and the LLM evidence (`_select_evidence_context`). It is itself memorised routing: it injects whole-corpus chunks by keyword plus hardcoded URL fragments (`ekle-sil-akts`, `#sinav-not-sistemi`, `#tek-cift-butunleme`, `yatay-gecis-yonergesi#basvuru-takvim`, +200 score). Treat it as a later removal candidate.
- **`_is_noisy_source_for_query`:** called only from `_format_sources` (the sources shown to the user), so no branch becomes unreachable. Its per-intent branches were tuned so the displayed sources match extractor answers (`source_title_any` checks). The global `/duyuru/` filter hides announcement sources unless one of 8 date-related gates fires. Review it after removal rather than delete it.
- **Other dependents that break:** `pipeline/topic_database_audit.py:102` calls `bot._extract_direct_answer`. `_scope_guard_answer`, `_evidence_focus_type`, `_evidence_score`, `_source_support_score`, `infer_query_topic` and `intent_candidate_markers` keep using many `asks_*` predicates, so those predicates are **not** dead.

## Surprises

1. **Corpus-wide evidence.** 18 of the 32 dispatch steps check `self.chunks`/`self.raw_records`, not the retrieved context. They answer regardless of retrieval, and in `tests/eval_answers.py` the judge sees `last_answer_context` (the retrieved chunks). An extractor answer can therefore be correct but judged "ungrounded". **[V code; I effect on scores]**
2. **Department misfire** (see removal step 3): BM-worded staj answers are returned for any named department.
3. **Over-broad markers:** `asks_staj_count` contains `"staj i"`, which is a substring of `"staj icin"`/`"staj ile"`. For example "Bilgisayar mühendisliği staj için hangi belgeler lazım?" fires `staj_count` (it is preempted by `staj_documents` only because that step comes earlier). `asks_staj_course_registration` fires on "staj yerimi unuttum" and then returns the hardcoded "OBS staj dersi" answer. `asks_registration_date_or_process` fires on "Dersi bıraktım". `asks_staj_missed_period` contains `"doneminde"` and `"ne olur"`. **[V by calling the predicates]**
4. **Collected evidence is thrown away:** `graduation_requirements`, `yaz_okulu_attendance` and `external_summer_school` find source sentences, then return fixed text instead of them.
5. **Stale dated facts** in code: Bahar 2026 registration, danışman and ekle-sil dates; one branch has no evidence check.
6. **Mixed encodings:** half the answers are ASCII ("Sayin ogrencimiz"), half Turkish ("Sayın öğrencimiz").
7. **`generate_response` has an unreachable mojibake line** (l.4227, after a `return`).
8. **Coverage is narrow:** 18 of the 32 dispatch steps are reached by only 1-2 of the 551 questions, and one by none. They were written for specific regression questions rather than for intents. Golden staj questions without a department ("Zorunlu staj kaç gün?") never reach any staj extractor because of the program-scope early return. **[V]**

## Appendix A: Hit lists (gate fires, computed)

Question pool: 551 strings = golden `query` + `query_variants` (106 items), manual regression groups, and follow-up flow messages. 46 of them are unscoped program-specific queries (`staj`, `bm399`... with no department named): for those only the five checks before the program-scope early return can run. Follow-up messages are evaluated as `anchor + message` when `is_follow_up_query`/`is_scope_clarification_query` is true. This approximates `_build_search_query` and ignores the topic-label additions (inferred).

`first` = the extractor is the earliest gate in dispatch order for that question. Whether it actually returns text depends on evidence checks; see the origin column in the main table.

### inline_graduation_ranking (1 gate hits, first for 1)
- `manual:Not Sistemi ve Mezuniyet` Mezuniyet basari siralamasi nasil belirlenir?

### graduation_with_internship (4 gate hits, first for 4)
- `golden:mezuniyet_005~v` staj eksikse diploma alınır mı
- `manual:Not Sistemi ve Mezuniyet` Bilgisayar muhendisligi ogrencisi mezuniyet icin staj eksikse diplomasini alabilir mi?
- `manual:Not Sistemi ve Mezuniyet` Stajim eksikse mezun olabilir miyim?
- `manual:Karma Orta-Zor Sorular` Mezuniyet icin tum derslerimi gectim ama zorunlu stajim eksik. Gecici mezuniyet belgesi alabilir miyim?

### inline_temporary_graduation_document (1 gate hits, first for 1)
- `manual:Not Sistemi ve Mezuniyet` Gecici mezuniyet belgesi ne zaman verilir?

### inline_exam_schedule_location (1 gate hits, first for 1)
- `manual:Devamsizlik ve Sinavlar` Sinav programi nerede yayinlanir?

### inline_yaz_okulu_calendar_tracking (1 gate hits, first for 1)
- `manual:Yaz Okulu` Yaz okulunda ders secimi akademik takvimde nereden takip edilir?

### post_upload_graduation (1 gate hits, first for 1)
- `flow:Mezuniyet Sonrasi Staj Raporu~followup` Bilgisayar muhendisligi icin soruyorum.

### post_upload_email_template (1 gate hits, first for 1)
- `flow:Mezuniyet Sonrasi Staj Raporu~followup` Ne yazmaliyim?

### practical_course_attendance (13 gate hits, first for 13)
- `golden:devamsizlik_001` Devamsızlık sınırı nedir?
- `golden:devamsizlik_003` Uygulamalı derslerde devamsızlık nasıl hesaplanır?
- `golden:devamsizlik_003~v` lab derslerinde devam zorunluluğu nasıl
- `golden:devamsizlik_004` Teorik ve uygulamalı derslerde devamsızlık sınırı aynı mı?
- `golden:devamsizlik_004~v` uygulamalı ders devamsızlığı farklı mı
- `manual:Devamsizlik ve Sinavlar` Devamsizlik siniri nedir?
- `manual:Devamsizlik ve Sinavlar` Teorik derslerde devam zorunlulugu kac?
- `manual:Devamsizlik ve Sinavlar` Uygulamali derslerde devam zorunlulugu kactir?
- `manual:Devamsizlik ve Sinavlar` Ilk kez aldigim bir uygulamali derste devam zorunlulugu kactir ve raporlu oldugum gunler devamsizliktan sayilir mi?
- `manual:Devamsizlik ve Sinavlar` Daha once aldigim derste devam zorunlulugundan muaf olur muyum?
- `flow:Yaz Okulu Baglam Akisi~followup` Devam zorunlulugu konusunda neye dikkat etmeliyim?

### exam_and_grade (45 gate hits, first for 44)
- `golden:sinavlar_001` Mazeret sınavına kimler girebilir?
- `golden:sinavlar_001~v` mazeret sınavı hakkı kimlere verilir
- `golden:sinavlar_001~v` hangi durumlarda mazeret sınavına girilir
- `golden:sinavlar_002` Bütünleme sınavı var mı?
- `golden:sinavlar_003` Final tarihleri nereden öğrenilir?
- `golden:sinavlar_003~v` finaller ne zaman başlıyor
- `golden:not_sistemi_ortalama_001` GANO nasıl hesaplanır?
- `golden:devamsizlik_006` Sağlık raporu devamsızlığı siler mi?
- `golden:devamsizlik_006~v` rapor alınca devamsızlık düşer mi
- `golden:devamsizlik_006~v` hastane raporu devamsızlık yerine geçer mi
- `golden:devamsizlik_006~v` mazeret raporu devam şartını kaldırır mı
- `golden:sinavlar_004` Mazeret sınavı için nasıl başvuru yapılır?
- `golden:sinavlar_004~v` mazeret sınav başvurusu nasıl oluyor
- `golden:sinavlar_004~v` mazeret sınavına girmek için ne yapmalıyım
- `golden:sinavlar_004~v` sınav mazereti nereye bildirilir
- `golden:sinavlar_005~v` bütünleme sınavı finali siler mi
- `golden:sinavlar_006` Yaz okulunda bütünleme sınavı olur mu?
- `golden:sinavlar_006~v` yaz okulu derslerinde bütünleme yapılıyor mu
- `golden:not_sistemi_ortalama_004~v` agno ile gano farkı nedir
- `golden:akademik_takvim_duyurular_006` Final ve bütünleme tarihleri akademik takvimde yer alır mı?
- `golden:akademik_takvim_duyurular_006~v` final haftası nereden öğrenilir
- `manual:Bilgisayar Muhendisligi Staj` Bilgisayar muhendisligi ogrencisi tek cift sinavina girmek icin stajini tamamlamis olmak zorunda mi?
- `manual:Bilgisayar Muhendisligi Staj` Bilgisayar muhendisligi ogrencisiyim; staj dersine daha once hic kayitlanmadiysam tek/cift ders sinavina girebilir miyim?
- `manual:Devamsizlik ve Sinavlar` Ilk kez aldigim bir uygulamali derste devam zorunlulugu kactir ve raporlu oldugum gunler devamsizliktan sayilir mi?
- `manual:Devamsizlik ve Sinavlar` Raporlu gunlerim devamsizliktan dusulur mu?
- `manual:Devamsizlik ve Sinavlar` Butunleme sinavi var mi?
- `manual:Devamsizlik ve Sinavlar` But notu ortalamayi etkiler mi?
- `manual:Devamsizlik ve Sinavlar` Final tarihlerini nereden ogrenebilirim?
- `manual:Devamsizlik ve Sinavlar` Mazeret sinavina kimler girebilir?
- `manual:Devamsizlik ve Sinavlar` Mazeret sinavi icin kac gun icinde basvuru yapilmali?
- `manual:Devamsizlik ve Sinavlar` Ara sinava giremezsem mazeret sinavina basvurabilir miyim?
- `manual:Devamsizlik ve Sinavlar` Final sinavi icin mazeret sinavi yapilir mi?
- `manual:Devamsizlik ve Sinavlar` Tek ders sinavina kimler basvurabilir?
- `manual:Devamsizlik ve Sinavlar` Cift ders sinavina kimler basvurabilir?
- `manual:Not Sistemi ve Mezuniyet` GANO nasil hesaplanir?
- `manual:Not Sistemi ve Mezuniyet` Ders basari notu nasil hesaplanir?
- `manual:Not Sistemi ve Mezuniyet` Finalden kac almam gerekir?
- `manual:Karma Orta-Zor Sorular` Bilgisayar muhendisligi ogrencisiyim, stajimi yapmadim ve tek dersim kaldi; tek/cift ders sinavina girebilir miyim?
- `manual:Karma Orta-Zor Sorular` Mazeret sinavina basvuru suresi ile raporlu devamsizlik ayni sey mi?
- `manual:Karma Orta-Zor Sorular` Ders kaydi yapmayan bir ogrenci tek/cift ders sinavina basvurabilir mi?
- `manual:Karma Orta-Zor Sorular` Mazeret sinavina basvururken raporumu 3 is gunu icinde veremedim; yine de sinava girme hakkim olur mu?

### document_admin (63 gate hits, first for 63)
- `golden:cap_yandal_002` ÇAP için ortalama kaç olmalı?
- `golden:cap_yandal_002~v` çap başvuru şartları neler
- `golden:cap_yandal_002~v` çift anadal için gano kaç gerekli
- `golden:yatay_gecis_001` Yatay geçiş başvurusu nasıl yapılır?
- `golden:yatay_gecis_001~v` yatay geçiş için nereye başvurulur
- `golden:ogrenci_belgesi_transkript_001` Öğrenci belgesi nasıl alınır?
- `golden:ogrenci_belgesi_transkript_001~v` öğrenci belgesi nereden alınır
- `golden:ogrenci_belgesi_transkript_002` Transkript nereden alınır?
- `golden:ogrenci_belgesi_transkript_002~v` transkript nasıl çıkarılır
- `golden:ogrenci_belgesi_transkript_003` İngilizce transkript alabilir miyim?
- `golden:ogrenci_belgesi_transkript_003~v` ingilizce not dökümü veriliyor mu
- `golden:ogrenci_belgesi_transkript_003~v` transkriptin ingilizcesi alınır mı
- `golden:askerlik_tecili_001` Askerlik tecili nasıl yapılır?
- `golden:askerlik_tecili_001~v` öğrenci olduğum için askerlik tecili nasıl olur
- `golden:askerlik_tecili_001~v` askerlik erteleme işlemi nasıl yapılır
- `golden:askerlik_tecili_002~v` askerlik tecili evrakları neler
- `golden:askerlik_tecili_003~v` askerlik için öğrenci işleri ne yapıyor
- `golden:yatay_gecis_004` Yatay geçiş başvuruları ne zaman açıklanır?
- `golden:yatay_gecis_004~v` yatay geçiş takvimi ne zaman yayımlanır
- `golden:yatay_gecis_004~v` yatay geçiş tarihleri nerede ilan edilir
- `golden:yatay_gecis_006` Yatay geçiş başvurusu online mı yapılıyor?
- `golden:yatay_gecis_006~v` yatay geçiş başvurusu internetten mi
- `golden:ogrenci_belgesi_transkript_004` Öğrenci belgesini e-Devlet üzerinden alabilir miyim?
- `golden:ogrenci_belgesi_transkript_004~v` öğrenci belgesi e devletten çıkar mı
- `golden:ogrenci_belgesi_transkript_004~v` okula gitmeden öğrenci belgesi alınır mı
- `golden:ogrenci_belgesi_transkript_004~v` online öğrenci belgesi mümkün mü
- `golden:ogrenci_belgesi_transkript_005` İngilizce transkript ücretli mi?
- `golden:ogrenci_belgesi_transkript_005~v` yabancı dilde transkript için ücret ödenir mi
- `golden:ogrenci_belgesi_transkript_005~v` ingilizce transkript paralı mı
- `golden:ogrenci_belgesi_transkript_005~v` transkript alırken ücret istenir mi
- `golden:ogrenci_belgesi_transkript_006` Onaylı transkripti nereden alırım?
- `golden:ogrenci_belgesi_transkript_006~v` imzalı kaşeli transkript nasıl alınır
- `golden:ogrenci_belgesi_transkript_006~v` resmi transkript için nereye başvurulur
- `golden:ogrenci_belgesi_transkript_006~v` onaylı not dökümü öğrenci işlerinden mi alınır
- `golden:askerlik_tecili_004~v` askerlik tecil süresi ne kadar
- `golden:askerlik_tecili_005` Mezun olunca askerlik tecilim hemen bozulur mu?
- `golden:askerlik_tecili_005~v` diploma alınca askerlik ertelenmesi biter mi
- `golden:askerlik_tecili_006` Kaydım silinirse askerlik tecilim ne olur?
- `golden:askerlik_tecili_006~v` üniversite kaydı kapanırsa askerlik ertelenmesi devam eder mi
- `manual:Belgeler ve Idari Konular` Ogrenci belgesi nasil alinir?
- `manual:Belgeler ve Idari Konular` Transkript nereden alinir?
- `manual:Belgeler ve Idari Konular` Ogrenci belgesi veya transkript almam gerekirse once nereden almaliyim, e-Devlet belgesi yeterli olur mu?
- `manual:Belgeler ve Idari Konular` E-Devlet'ten alamadigim belge icin nereye basvurmaliyim?
- `manual:Belgeler ve Idari Konular` Islak imzali ogrenci belgesi gerekiyorsa ne yapmaliyim?
- `manual:Belgeler ve Idari Konular` Askerlik tecili icin ne yapmaliyim?
- `manual:Belgeler ve Idari Konular` CAP basvurusu icin ortalama sarti nedir?
- `manual:Belgeler ve Idari Konular` Cift anadal basvurusu yapmak icin genel not ortalamam kac olmali, ayrica basari siralamasi sarti var mi?
- `manual:Belgeler ve Idari Konular` Yatay gecis basvurulari ne zaman?
- `manual:Belgeler ve Idari Konular` Kurum ici yatay gecis ve kurumlar arasi yatay gecis basvurulari nereden takip edilir?
- `manual:Belgeler ve Idari Konular` Disiplin islemleriyle ilgili mevzuata nereden ulasabilirim?
- `manual:Belgeler ve Idari Konular` Ogrenci isleri ile nasil iletisime gecebilirim?
- `manual:Belgeler ve Idari Konular` Belge basvurularinda hangi birime e-posta atabilirim?
- `manual:Karma Orta-Zor Sorular` Hem ogrenci belgesi hem transkript gerekiyorsa ikisini de e-Devlet'ten almam yeterli mi?
- `manual:Karma Orta-Zor Sorular` Cift anadal icin hem ortalama hem basari siralamasi sartini birlikte saglamam gerekiyor mu?
- `flow:Belge Islemleri Akisi` Ogrenci belgesi nasil alinir?
- `flow:Belge Islemleri Akisi~followup` Transkript icin de ayni yol gecerli mi?
- `flow:Belge Islemleri Akisi~followup` E-Devlet'ten alamazsam nereye basvurayim?

### registration (68 gate hits, first for 67)
- `golden:ders_kaydi_001` Kayıt yenileme nasıl yapılır?
- `golden:ders_kaydi_001~v` ders kaydı nasıl yapılır
- `golden:ders_kaydi_001~v` kayıt yenileme işlemi nasıl oluyor
- `golden:ders_kaydi_002` Ders kaydı ne zaman başlar?
- `golden:ders_kaydi_002~v` Ders kaydı ne zaman başlıyor?
- `golden:ders_kaydi_002~v` kayıt yenileme tarihleri ne zaman
- `golden:add_drop_001` Add-drop haftası ne zaman?
- `golden:add_drop_001~v` ders ekle bırak haftası ne zaman
- `golden:add_drop_001~v` add drop tarihleri ne zaman
- `golden:add_drop_001~v` ekle sil dönemi ne zaman
- `golden:add_drop_002` Add-drop döneminde ders ekleyebilir miyim?
- `golden:add_drop_002~v` ders ekleme nasıl yapılır
- `golden:add_drop_003` Seçtiğim dersi bırakabilir miyim?
- `golden:add_drop_003~v` add drop döneminde ders bırakılır mı
- `golden:harc_ucret_003` Harç yatırmadan ders kaydı yapılır mı?
- `golden:ders_kaydi_004` Ders kaydında danışman onayı gerekiyor mu?
- `golden:ders_kaydi_004~v` ders seçiminden sonra danışman onayı var mı
- `golden:ders_kaydi_004~v` kayıt yenilemede danışman onaylamazsa ne olur
- `golden:ders_kaydi_004~v` ders kaydı danışman onayıyla mı tamamlanır
- `golden:ders_kaydi_005` Mazeretli ders kaydı ne zaman yapılır?
- `golden:ders_kaydi_005~v` ders kaydını kaçırırsam mazeretli kayıt var mı
- `golden:ders_kaydi_005~v` geç kalanlar için ders kaydı ne zaman açılır
- `golden:ders_kaydi_006` Alttan dersim varken üstten ders alabilir miyim?
- `golden:add_drop_004` Add-drop işlemleri hangi gün sona erer?
- `golden:add_drop_004~v` add-drop son gün ne zaman
- `golden:add_drop_004~v` ders ekle sil haftası ne zaman biter
- `golden:add_drop_004~v` add drop son tarihi nedir
- `golden:add_drop_005` Add-drop sırasında danışman onayı gerekiyor mu?
- `golden:add_drop_005~v` ders ekle sil işlemi danışman onaylı mı
- `golden:add_drop_005~v` add-drop yapınca danışman onayı şart mı
- `golden:add_drop_005~v` ders değişikliğinde danışman onayı gerekir mi
- `golden:add_drop_006` Add-drop döneminde kredi sınırını aşabilir miyim?
- `golden:add_drop_006~v` add-drop yaparken maksimum kredi değişir mi
- `golden:add_drop_006~v` ders ekle sil haftasında kredi limiti aşılır mı
- `golden:add_drop_006~v` kredi sınırı add-drop’ta da geçerli mi
- `golden:harc_ucret_006~v` katkı payı yatırmadan obs açılır mı
- `golden:akademik_takvim_duyurular_004` Kayıt yenileme tarihleri akademik takvimde yazar mı?
- `golden:akademik_takvim_duyurular_004~v` ders kaydı tarihleri akademik takvimde olur mu
- `golden:akademik_takvim_duyurular_004~v` kayıt yenileme günleri nerede açıklanır
- `golden:yaz_okulu_005` Yaz okulunda en fazla kaç AKTS alınabilir?
- `golden:yaz_okulu_005~v` yaz okulunda maksimum akts kaç
- `golden:yaz_okulu_005~v` kaç ders yerine kaç akts alınır
- `golden:muafiyet_intibak_005~v` ders saydırma sonucu obs’de görünür mü
- `manual:Ders Kaydi ve Add-Drop` Ders kaydi ne zaman basliyor?
- `manual:Ders Kaydi ve Add-Drop` 2025-2026 bahar doneminde ders kaydimi ne zaman yapmaliyim ve ekle-sil haftasi hangi tarihlerde?
- `manual:Ders Kaydi ve Add-Drop` Kayit yenileme nasil yapilir?
- `manual:Ders Kaydi ve Add-Drop` Ders kaydimi OBS uzerinden mi yapmaliyim?
- `manual:Ders Kaydi ve Add-Drop` Harc yatirmadan ders kaydi yapilabilir mi?
- `manual:Ders Kaydi ve Add-Drop` Katki payi veya ogrenim ucreti odemem gerekiyorsa ders kaydindan once mi odemeliyim?
- `manual:Ders Kaydi ve Add-Drop` Add-drop haftasinda ders ekleyebilir miyim?
- `manual:Ders Kaydi ve Add-Drop` Ekle-sil haftasinda sectigim dersi birakabilir miyim?
- `manual:Ders Kaydi ve Add-Drop` Bir donemde en fazla kac AKTS alabilirim?
- `manual:Ders Kaydi ve Add-Drop` Not ortalamam yuksekse daha fazla AKTS alabilir miyim?
- `manual:Ders Kaydi ve Add-Drop` Alttan dersim varsa ustten ders alabilir miyim?
- `manual:Ders Kaydi ve Add-Drop` Danisman onayi olmadan ders kaydim tamamlanir mi?
- `manual:Ders Kaydi ve Add-Drop` Ders kaydi ve kayit yenileme arasinda fark var mi?
- `manual:Ders Kaydi ve Add-Drop` Ders kaydimi yapmazsam o donem ogrencilik haklarim etkilenir mi?
- `manual:Karma Orta-Zor Sorular` Kayit yenileme ve ekle-sil tarihlerini kacirirsam ders ekleme sansim olur mu?
- `manual:Karma Orta-Zor Sorular` Ders kaydi yapmayan bir ogrenci tek/cift ders sinavina basvurabilir mi?
- `manual:Karma Orta-Zor Sorular` Ders kaydimi yaptim ama danisman onayi verilmeden ekle-sil haftasi bitti. Kaydim gecerli sayilir mi?
- `flow:Ders Kaydi Akisi` 2025-2026 bahar doneminde ders kaydi ne zaman?
- `flow:Ders Kaydi Akisi~followup` Ekle-sil haftasi hangi tarihlerde?
- `flow:Ders Kaydi Akisi~followup` Danisman onayi gerekiyor mu?

### graduation_requirements (12 gate hits, first for 11)
- `golden:mezuniyet_001` Mezuniyet şartları nelerdir?
- `golden:mezuniyet_001~v` mezun olmak için ne gerekiyor
- `golden:mezuniyet_001~v` mezuniyet koşulları neler
- `golden:mezuniyet_007` Bilgisayar mühendisliğinde mezun olabilmek için staj dışında hangi temel şartlar sağlanmalı?
- `golden:mezuniyet_007~v` bilgisayar mühendisliğinde diploma almak için temel mezuniyet şartları neler
- `manual:Not Sistemi ve Mezuniyet` Mezuniyet icin tum dersleri gecmek yeterli mi?
- `manual:Not Sistemi ve Mezuniyet` Bilgisayar muhendisliginde mezun olabilmek icin staj disinda hangi temel sartlar saglanmali?
- `manual:Not Sistemi ve Mezuniyet` Mezuniyet icin GANO sarti var mi?
- `manual:Not Sistemi ve Mezuniyet` Diploma islemleri icin hangi sartlar tamamlanmali?
- `manual:Karma Orta-Zor Sorular` Mezuniyet icin sadece dersleri gecmek neden yeterli olmayabilir?
- `flow:Mezuniyet Sonrasi Staj Raporu~followup` Bilgisayar muhendisligi icin soruyorum.

### yaz_okulu_attendance (11 gate hits, first for 11)
- `golden:yaz_okulu_004` Yaz okulunda devam zorunluluğu var mı?
- `golden:yaz_okulu_004~v` yaz okulunda derse devam şart mı
- `golden:yaz_okulu_004~v` yaz okulu yoklama zorunlu mu
- `golden:yaz_okulu_004~v` yaz okulunda devamsızlık nasıl işler
- `golden:yaz_okulu_007` Bilgisayar mühendisliği yaz okulunda devam zorunluluğu var mı?
- `golden:yaz_okulu_007~v` bilgisayar mühendisliğinde yaz okulunda devam zorunlu mu
- `golden:yaz_okulu_007~v` yaz okulunda devamsızlık kuralı var mı
- `golden:yaz_okulu_007~v` yaz okulu derslerinde yoklama zorunlu mu
- `manual:Yaz Okulu` Bilgisayar muhendisligi yaz okulunda devam zorunlulugu var mi?
- `manual:Yaz Okulu` Universite disinda yaz okulunda ders alirsam devam kosulunu nasil belgelemeliyim?
- `manual:Karma Orta-Zor Sorular` Baska universiteden yaz okulunda ders alirsam hem esdegerlik hem devam acisindan neye dikkat etmeliyim?

### external_summer_school (14 gate hits, first for 12)
- `golden:yaz_okulu_006` Yaz okulunda başka üniversiteden ders alabilir miyim?
- `golden:yaz_okulu_006~v` farklı üniversiteden yaz okulu dersi saydırılır mı
- `golden:yaz_okulu_006~v` misafir öğrenci olarak yaz okulu olur mu
- `golden:yaz_okulu_008` Bilgisayar mühendisliği bölümünde yaz okulunda başka üniversiteden ders alabilir miyim?
- `golden:yaz_okulu_008~v` bilgisayar mühendisliği öğrencisi yaz okulunda başka üniversiteden ders alabilir mi
- `golden:yaz_okulu_008~v` yaz okulunda başka üniversite dersi saydırılır mı
- `manual:Yaz Okulu` Bilgisayar muhendisligi bolumunde yaz okulunda baska universiteden ders alabilir miyim?
- `manual:Yaz Okulu` Baska universiteden alacagim yaz okulu dersinin sayilmasi icin hangi sartlar gerekir?
- `manual:Yaz Okulu` Yaz okulunda aldigim dersin esdeger sayilmasi icin kimin onayi gerekir?
- `manual:Yaz Okulu` Universite disinda yaz okulunda ders alirsam devam kosulunu nasil belgelemeliyim?
- `manual:Karma Orta-Zor Sorular` Baska universiteden yaz okulunda ders alirsam hem esdegerlik hem devam acisindan neye dikkat etmeliyim?
- `manual:Karma Orta-Zor Sorular` Yaz okulunda baska universiteden aldigim dersi saydirmak istiyorum; ders icerikleri benziyor ama AKTS farkliysa ne olur?
- `flow:Yaz Okulu Baglam Akisi` Bilgisayar muhendisligi yaz okulunda baska universiteden ders alabilir miyim?
- `flow:Yaz Okulu Baglam Akisi~followup` Peki sayilmasi icin hangi sartlar gerekiyor?

### staj_insurance (2 gate hits, first for 2)
- `manual:Bilgisayar Muhendisligi Staj` Bilgisayar muhendisligi icin staj sigortasini kim yapiyor?
- `manual:Bilgisayar Muhendisligi Staj` Bilgisayar muhendisligi icin zorunlu staj disinda gonullu staj yaparsam sigortami okul yapar mi?

### yaz_okulu_duration (1 gate hits, first for 1)
- `manual:Yaz Okulu` Yaz okulu kac hafta suruyor?

### yaz_okulu_start (2 gate hits, first for 2)
- `manual:Yaz Okulu` 2026 yilinda yaz okulu ne zaman basliyor?
- `manual:Yaz Okulu` Bilgisayar muhendisligi 2026 yili icin yaz okulu ne zaman basliyor?

### yaz_okulu_final_week (1 gate hits, first for 1)
- `manual:Yaz Okulu` Yaz okulunda final haftasi dahil mi?

### yaz_staji_schedule (2 gate hits, first for 2)
- `manual:Yaz Okulu` Bilgisayar muhendisligi yaz staji 2026 yilinda ne zaman basliyor?
- `manual:Yaz Okulu` Bilgisayar muhendisligi icin yaz stajinda kac donem var?

### disciplinary_scholarship (1 gate hits, first for 1)
- `manual:Belgeler ve Idari Konular` Disiplin cezasi alan ogrenci bursunu kaybeder mi?

### makeup_exam_with_missing_internship (3 gate hits, first for 0)
- `manual:Bilgisayar Muhendisligi Staj` Bilgisayar muhendisligi ogrencisi tek cift sinavina girmek icin stajini tamamlamis olmak zorunda mi?
- `manual:Bilgisayar Muhendisligi Staj` Bilgisayar muhendisligi ogrencisiyim; staj dersine daha once hic kayitlanmadiysam tek/cift ders sinavina girebilir miyim?
- `manual:Karma Orta-Zor Sorular` Bilgisayar muhendisligi ogrencisiyim, stajimi yapmadim ve tek dersim kaldi; tek/cift ders sinavina girebilir miyim?

### staj_report_submission (2 gate hits, first for 2)
- `manual:Bilgisayar Muhendisligi Staj` Bilgisayar muhendisligi staj raporu SBS'ye ne zaman yuklenmeli?
- `manual:Bilgisayar Muhendisligi Staj` Stajimi zamaninda teslim etmezsem bilgisayar muhendisligi icin surec nasil isler?

### staj_application (2 gate hits, first for 2)
- `manual:Bilgisayar Muhendisligi Staj` Bilgisayar muhendisligi staj basvurusu icin hangi belgeler gerekli?
- `flow:Staj Hafiza Akisi~followup` Basvuru nasil oluyor?

### staj_documents (2 gate hits, first for 1)
- `manual:Bilgisayar Muhendisligi Staj` Bilgisayar muhendisligi staj basvurusu icin hangi belgeler gerekli?
- `flow:Staj Hafiza Akisi~followup` Belgeler neler?

### staj_missed_period (2 gate hits, first for 2)
- `golden:staj_007` Bilgisayar mühendisliği öğrencisi döneminde staj yapamazsa daha sonra nasıl saydırır?
- `manual:Bilgisayar Muhendisligi Staj` Bilgisayar muhendisligi ogrencisi doneminde staj yapamazsa daha sonra nasil saydirir?

### staj_count (2 gate hits, first for 2)
- `manual:Bilgisayar Muhendisligi Staj` Bilgisayar muhendisliginde kac zorunlu staj var?
- `flow:Staj Hafiza Akisi~followup` Peki kac kere yapmaliyim?

### bm_staj_duration (6 gate hits, first for 3)
- `golden:staj_001~v` Bilgisayar mühendisliği zorunlu staj kaç gün?
- `manual:Bilgisayar Muhendisligi Staj` Bilgisayar muhendisligi zorunlu staj kac gun?
- `flow:Staj Hafiza Akisi` Bilgisayar muhendisligi zorunlu staj kac gun?
- `flow:Staj Hafiza Akisi~followup` Peki kac kere yapmaliyim?
- `flow:Staj Hafiza Akisi~followup` Basvuru nasil oluyor?
- `flow:Staj Hafiza Akisi~followup` Belgeler neler?

### staj_duration_confirmation (0 gate hits, first for 0)
- (none)

### staj_timing (1 gate hits, first for 1)
- `manual:Bilgisayar Muhendisligi Staj` Bilgisayar muhendisligi ogrencisi stajini hangi yariyillardan sonra yapmali?

### staj_course_registration (3 gate hits, first for 1)
- `golden:staj_007` Bilgisayar mühendisliği öğrencisi döneminde staj yapamazsa daha sonra nasıl saydırır?
- `manual:Bilgisayar Muhendisligi Staj` Bilgisayar muhendisligi ogrencisi doneminde staj yapamazsa daha sonra nasil saydirir?
- `manual:Karma Orta-Zor Sorular` Bilgisayar muhendisligi ogrencisiyim; 2. sinif yazinda staj yaptim ama 3. sinif guzde staj dersini secmeyi unuttum. Bu staji sonra saydirabilir miyim?

### inline_staj_duration_selector (6 gate hits, first for 0)
- `golden:staj_001~v` Bilgisayar mühendisliği zorunlu staj kaç gün?
- `manual:Bilgisayar Muhendisligi Staj` Bilgisayar muhendisligi zorunlu staj kac gun?
- `flow:Staj Hafiza Akisi` Bilgisayar muhendisligi zorunlu staj kac gun?
- `flow:Staj Hafiza Akisi~followup` Peki kac kere yapmaliyim?
- `flow:Staj Hafiza Akisi~followup` Basvuru nasil oluyor?
- `flow:Staj Hafiza Akisi~followup` Belgeler neler?

Questions where no extractor gate fires (LLM path): 297 of 551.
