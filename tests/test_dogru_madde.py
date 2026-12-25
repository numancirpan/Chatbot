"""Dogru madde (26 Ara): ilk siralardaki belgenin, basligi soruyla eslesen maddesi o belgenin yerine gelir."""

from core.chatbot import RAGChatbot, madde_heading_match, madde_query_terms

LAW = "2547 Sayılı Yükseköğretim Kanunun 54. maddesi (Öğrencilerin Disiplin İşleri Hükümleri)"
LAW_URL = "https://content.duzce.edu.tr/file/2547"
OTHER_URL = "https://content.duzce.edu.tr/file/burs"


def _bot(chunks):
    bot = object.__new__(RAGChatbot)  # modeller ve veri yuklenmez; yalniz siralama mantigi denenir
    bot.chunks = chunks
    bot._source_chunk_indexes = {}
    for index, chunk in enumerate(chunks):
        bot._source_chunk_indexes.setdefault(chunk["source_url"], []).append(index)
    return bot


CHUNKS = [
    {"source_url": LAW_URL, "source_title": LAW, "baglam": "Madde 54 – Öğrencilerin disiplin işleri, (8) Disiplin kurullarının çalışma usulü",
     "content": "Diğer disiplin cezalarının verilmesini gerektiren hallerde dosya disiplin kuruluna havale edilir."},
    {"source_url": OTHER_URL, "source_title": "Burs Yönergesi", "baglam": "Madde 6 – Başvuru", "content": "Burs başvurusu."},
    {"source_url": LAW_URL, "source_title": LAW, "baglam": "Madde 54 – Öğrencilerin disiplin işleri, (1) Disiplin cezaları ve disiplin suçları",
     "content": "(1) Disiplin cezaları ve disiplin cezalarını gerektiren disiplin suçları a) Kınama b) Uzaklaştırma"},
    {"source_url": "https://x/c", "source_title": "Başka", "baglam": "", "content": "c"},
]


def test_soru_kaliplari_ve_belge_basligi_madde_ayirt_etmez():
    assert madde_query_terms("Disiplin cezası türleri nelerdir?") == {"disi", "ceza"}
    # "disiplin" belge basliginda var; ayirt eden yalniz "ceza".
    terms = {"ceza"}
    assert madde_heading_match(CHUNKS[2], terms)[0] == 1.0
    assert madde_heading_match(CHUNKS[3], terms) == (0.0, 0)  # basligi olmayan parca


def test_yanlis_madde_dogru_maddeyle_yer_degistirir_belgeler_ayni_kalir():
    bot = _bot(CHUNKS)
    scores = {0: 0.05, 1: 0.04, 3: 0.03, 2: 0.001}  # (8) ilk sirada, (1) havuzun dibinde
    bot._promote_matching_madde(scores, "Disiplin cezası türleri nelerdir?", k=3)
    top = sorted(scores, key=scores.get, reverse=True)[:3]
    assert 2 in top and 0 not in top  # (1) geldi, (8) gitti
    assert {CHUNKS[i]["source_url"] for i in top} == {LAW_URL, OTHER_URL, "https://x/c"}  # baska belge itilmedi


def test_eslesme_yoksa_ya_da_belge_ilk_k_da_degilse_sira_degismez():
    bot = _bot(CHUNKS)
    scores = {0: 0.05, 1: 0.04, 3: 0.03, 2: 0.001}
    before = dict(scores)
    bot._promote_matching_madde(scores, "Burs için başvuru nereye yapılır?", k=3)
    assert scores == before
    scores = {1: 0.05, 3: 0.04, 0: 0.0011, 2: 0.001}  # 2547 ilk 3'te yok
    before = dict(scores)
    bot._promote_matching_madde(scores, "Disiplin cezası türleri nelerdir?", k=2)
    assert scores == before


def test_one_alinacak_madde_baska_belgedeki_bir_metnin_kopyasiysa_secilmez():
    # Ayni madde metni iki belgede (or. yonetmelik ve onu aynen aktaran yonerge). Kopyayi one alirsak
    # unique_chunks yonergedeki parcayi atar ve yonerge ilk k'dan duser; bu yuzden kopya secilmez.
    copy_text = "(1) Disiplin cezaları ve disiplin cezalarını gerektiren disiplin suçları a) Kınama b) Uzaklaştırma"
    chunks = [dict(c) for c in CHUNKS]
    chunks.append({"source_url": "https://content.duzce.edu.tr/file/yonerge", "source_title": "Disiplin Yönergesi",
                   "baglam": "Madde 3 – Tanımlar", "content": copy_text})
    bot = _bot(chunks)
    scores = {0: 0.05, 4: 0.045, 1: 0.04, 3: 0.03, 2: 0.001}  # k=2: kopya (4) ilk 2'de, (1) havuzun dibinde
    before = dict(scores)
    bot._promote_matching_madde(scores, "Disiplin cezası türleri nelerdir?", k=2)
    assert scores == before


def test_kopya_adresleri_tasiyan_parca_yerinden_edilmez():
    # (8) parcasi baska bir belgenin (yonerge) kopya adresini de tasiyor: onu cikarmak yonergeyi de dusurur.
    chunks = [dict(c) for c in CHUNKS]
    chunks[0]["alt_urls"] = ["https://content.duzce.edu.tr/file/yonerge"]
    bot = _bot(chunks)
    scores = {0: 0.05, 1: 0.04, 3: 0.03, 2: 0.001}
    before = dict(scores)
    bot._promote_matching_madde(scores, "Disiplin cezası türleri nelerdir?", k=3)
    assert scores == before
