"""Buyuk harfli bolum basliklari: ayni duyurudaki her tur kendi basligiyla ayri parcalanir (modelsiz)."""

from pipeline.smart_chunker import heading_sections, process_entry

BELGELER = "\n".join(f"{n}. Belge {n} (onaylı bir örneği başvuru sırasında sisteme yüklenecektir)" for n in range(1, 9))


def _duyuru():
    def bolum(baslik, tarih):
        return (
            f"{baslik}\n(Genel Not Ortalaması İle)\nBaşvuru şekli: Başvurular online yapılacaktır.\n"
            f"Başvuru tarihleri: {tarih} tarihleri arasında yapılacaktır.\n"
            "Başvuru İçin Gerekli Belgeler\n" + BELGELER + "\n"
        )

    return (
        bolum("KURUMLAR ARASI VE YURT DIŞI\nYATAY GEÇİŞ BAŞVURULARI", "09-21 Temmuz 2026")
        + bolum("KURUMİÇİ YATAY GEÇİŞ BAŞVURULARI", "09-21 Temmuz 2026")
        + bolum("MERKEZİ YERLEŞTİRME PUANI (EK-1 MADDE) İLE\nYATAY GEÇİŞ BAŞVURULARI", "01-15 Ağustos 2026")
        + "- Merkezi Puan ile (Ek Madde 1) uyarınca yapılacak yatay geçişlerde not ortalaması aranmaz.\n"
    )


def _parcalar(text, kategori="duyurular"):
    return process_entry({"url": "https://example.edu.tr/file/abc", "icerik": text, "icerik_tipi": "pdf", "kategori": kategori})


def test_her_tur_kendi_basligiyla_ayri_parcalanir():
    chunks = _parcalar(_duyuru())
    baglamlar = [chunk.get("baglam") for chunk in chunks]
    assert set(baglamlar) == {
        "KURUMLAR ARASI VE YURT DIŞI YATAY GEÇİŞ BAŞVURULARI",
        "KURUMİÇİ YATAY GEÇİŞ BAŞVURULARI",
        "MERKEZİ YERLEŞTİRME PUANI (EK-1 MADDE) İLE YATAY GEÇİŞ BAŞVURULARI",
    }
    for chunk in chunks:
        assert chunk["content"].startswith(chunk["baglam"].split(" YATAY")[0])  # her parca basligiyla baslar
        assert chunk["content"].count("Başvuru şekli") <= 1  # iki turun metni ayni parcada degil
    assert any("01-15 Ağustos" in c["content"] for c in chunks if c["baglam"].startswith("MERKEZİ"))
    assert not any("01-15 Ağustos" in c["content"] for c in chunks if not c["baglam"].startswith("MERKEZİ"))


def test_metin_icinde_ek_madde_gecmesi_yonetmelik_yapmaz():
    assert all(chunk["chunk_tipi"] != "yonetmelik_maddesi" for chunk in _parcalar(_duyuru()))


def test_satir_basinda_madde_olan_metin_yine_yonetmelik():
    madde = "(1) Bu yönergenin amacı, yatay geçiş başvurularının alınması, değerlendirilmesi ve sonuçlandırılmasına ilişkin esasları belirlemektir."
    text = f"Amaç\nMADDE 1- {madde}\nKapsam\nMADDE 2- {madde}\n"
    assert {chunk["chunk_tipi"] for chunk in _parcalar(text, "merkezi_mevzuat")} == {"yonetmelik_maddesi"}


def test_tekrar_eden_baslik_tablo_basligidir():
    satir = "Bilgisayar Mühendisliği bölümüne başvuracak öğrencilerin bilgileri ayrıca incelenecektir.\n" * 6
    text = ("KURUM İÇİ YATAY GEÇİŞ\n" + satir + "KURUMLARARASI YATAY GEÇİŞ\n" + satir) * 2
    assert heading_sections(text) == []


def test_sayi_agirlikli_bolum_basliksiz_kalir():
    ucretler = "Bilgisayar Mühendisliği 50.400,00 50.400,00 63.000,00 63.000,00 18.900,00\n" * 8
    text = "MÜHENDİSLİK FAKÜLTESİ\n" + ucretler + "EĞİTİM FAKÜLTESİ\n" + ucretler.replace("Bilgisayar Mühendisliği", "İngilizce Öğretmenliği")
    assert heading_sections(text) == []


def test_tek_baslikli_ya_da_kisa_bolumlu_metin_degismez():
    assert heading_sections("NOT ALMA YÖNTEMLERİ\nKısa bir açıklama metni burada yer alır.\n") == []
