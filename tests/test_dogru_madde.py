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
