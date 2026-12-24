"""Bolunmus yonetmelik maddelerinde baglam ve bent ozeti (pipeline/smart_chunker.py, modelsiz)."""

from core.retrieval import index_text
from pipeline.smart_chunker import regulation_chunks

META = {"source_url": "https://ornek/yonerge", "kategori": "genel", "source_title": "Örnek Yönerge"}

TEXT = """MADDE 6 - (1) Yaz okulunun başlangıç tarihi Senato tarafından belirlenir.
(2) Dersler verilmeleri gereken dönemde açılmayarak yaz okuluna ertelenemez.
Kayıt işlemleri
MADDE 7 - (1) Yaz okulunda ders alacak öğrenci kesin kayıt işlemlerini akademik takvimde belirlenen
tarihlerde yapar.
"""

LONG_ARTICLE = "Madde 54 – (Değişik:2/2/2023)\n(1) Disiplin cezaları ve disiplin cezalarını gerektiren disiplin suçları\n" + "\n".join(
    f"{letter}) {name}: " + "Öğrenciye bu cezanın yazı ile bildirilmesidir. " * 6 + "Gerektiren eylemler şunlardır: " + "kurallara aykırı davranmak, " * 20 + "sınav düzenini bozmak."
    for letter, name in [("a", "Kınama"), ("b", "Bir haftadan bir aya kadar uzaklaştırma"), ("c", "Bir yarıyıl için uzaklaştırma"), ("ç", "İki yarıyıl için uzaklaştırma"), ("d", "Kurumdan çıkarma")]
) + "\n(2) Disiplin suçunun tekerrürü\nAynı suçun tekrarında bir derece ağır ceza uygulanır."


def test_madde_basligi_kendi_maddesine_tasinir():
    chunks = regulation_chunks(TEXT, dict(META))
    article6 = [c for c in chunks if c["madde_no"] == "6"][0]
    article7 = [c for c in chunks if c["madde_no"] == "7"][0]
    assert "Kayıt işlemleri" not in article6["content"]
    assert article7["content"].startswith("Kayıt işlemleri")
    assert article7["baglam"] == "Madde 7 – Kayıt işlemleri"


def test_devam_parcasi_fikra_basligini_tasir_ve_ozet_eklenir():
    chunks = regulation_chunks(LONG_ARTICLE, dict(META))
    parts = [c for c in chunks if c["chunk_tipi"] == "yonetmelik_maddesi"]
    assert len(parts) > 2
    continuation = [c for c in parts if not c["content"].startswith("Madde 54") and "(1) Disiplin cezaları" not in c["content"]]
    assert continuation and all("(1) Disiplin cezaları" in c["baglam"] for c in continuation if "tekerrür" not in c["content"])
    summary = [c for c in chunks if c["chunk_tipi"] == "madde_ozeti"]
    assert len(summary) == 1
    assert summary[0]["content"].splitlines() == [
        "(1) Disiplin cezaları ve disiplin cezalarını gerektiren disiplin suçları",
        "a) Kınama",
        "b) Bir haftadan bir aya kadar uzaklaştırma",
        "c) Bir yarıyıl için uzaklaştırma",
        "ç) İki yarıyıl için uzaklaştırma",
        "d) Kurumdan çıkarma",
    ]


def test_satira_sigmayan_cumle_fikra_basligi_sayilmaz():
    text = "MADDE 3 - (1) Bu Yönerge kapsamında öğrenciler derslere\nkayıt olur ve devam eder. " + "Ek açıklama cümlesi. " * 80
    chunks = regulation_chunks(text, dict(META))
    assert all(", (" not in c["baglam"] for c in chunks)


def test_aramada_baglam_kullanilir():
    chunk = {"source_title": "Örnek Yönerge", "baglam": "Madde 54, (1) Disiplin cezaları", "content": "c) Bir yarıyıl için uzaklaştırma..."}
    assert index_text(chunk).splitlines()[:2] == ["Örnek Yönerge", "Madde 54, (1) Disiplin cezaları"]
    chunk["content"] = "Madde 54, (1) Disiplin cezaları ve..."
    assert index_text(chunk).splitlines()[0:2] == ["Örnek Yönerge", "Madde 54, (1) Disiplin cezaları ve..."]


def test_cevap_isteminde_bolum_satiri():
    from core.chatbot import RAGChatbot

    item = {"source_title": "Örnek Yönerge", "source_url": "https://ornek/yonerge", "baglam": "Madde 54, (1) Disiplin cezaları", "content": "c) Bir yarıyıl için uzaklaştırma"}
    text = RAGChatbot._format_evidence_text(None, [item])
    assert "Bölüm: Madde 54, (1) Disiplin cezaları\nc) Bir yarıyıl" in text
    item["baglam"] = ""
    assert "Bölüm:" not in RAGChatbot._format_evidence_text(None, [item])
