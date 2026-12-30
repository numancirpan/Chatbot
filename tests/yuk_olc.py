"""Calisan siteye ayni anda birkac kisi gibi soru sorar, ilk kelime ve toplam sureyi olcer.

Yalniz Python'un kendi kitapliklari gerekir. Sorular deneme olarak gider, panele yazilmaz; ama her soru
Gemini kotasindan bir istek harcar (--kisi 10 --tekli 10: 20 istek).

    python tests/yuk_olc.py https://SITE-ADRESI               # 10 kisi ayni anda
    python tests/yuk_olc.py https://SITE-ADRESI --tekli 10    # once tek tek 10 soru, bir dakika sonra 10 kisi birden
    python tests/yuk_olc.py http://localhost:8000 --onek ""   # yerel API (Caddy'nin /api on eki yok)

Tekli sorularin ilk kelime p90'i G6 kapisidir (docs/plans/ROADMAP.md, 5 sn). Kota ya da hata yuzunden
cevaplanmayan soru varsa cikis kodu 1 olur.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

# Olcum setinden (golden, heldout) alinmadi; burada cevabin dogrulugu degil suresi olculur.
QUESTIONS = (
    "Öğrenci belgemi nereden alabilirim?",
    "Kayıt dondurmak için ne yapmam gerekiyor?",
    "Devamsızlık sınırı yüzde kaç?",
    "Harç iadesi nasıl yapılır?",
    "Yaz okulunda kaç ders alabilirim?",
    "Çift anadal başvurusu ne zaman yapılıyor?",
    "Bütünleme sınavına kimler girebilir?",
    "Tek ders sınavına girmek için şart nedir?",
    "Öğrenci kimliğimi kaybettim, ne yapmalıyım?",
    "Erasmus başvurusu için hangi not ortalaması gerekiyor?",
)


def ask(url: str, question: str, timeout: float) -> dict:
    """Bir soruyu yeni bir sohbette sorar; sureler istegin gonderildigi andan baslar."""
    body = {"query": question, "session_id": f"yuk-{uuid.uuid4()}", "language": "tr", "deneme": True}
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        # Her soru baska bir tarayicidan gelmis gibi: tarayici basina soru siniri bir kisi sanmasin.
        headers={"Content-Type": "application/json", "X-Tarayici": str(uuid.uuid4())},
    )
    started = time.monotonic()
    result = {"arama": None, "bekleme": 0, "ilk": None, "toplam": None, "durum": "yarim kaldi"}
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            event = ""
            for raw in response:
                line = raw.decode("utf-8").rstrip("\r\n")
                if line.startswith("event: "):
                    event = line[len("event: "):]
                    if event == "evidence" and result["arama"] is None:
                        result["arama"] = time.monotonic() - started
                    if event == "token" and result["ilk"] is None:
                        result["ilk"] = time.monotonic() - started
                elif line.startswith("data: ") and event == "status" and "Yoğunluk" in json.loads(line[len("data: "):]):
                    result["bekleme"] += 1  # dakikalik sira ya da yeniden deneme
                elif line.startswith("data: ") and event == "done":
                    result["durum"] = json.loads(line[len("data: "):])["durum"]
                elif line.startswith("data: ") and event == "error":
                    result["durum"] = "hata"
    except urllib.error.HTTPError as exc:
        result["durum"] = f"HTTP {exc.code}"
    except OSError as exc:
        result["durum"] = f"baglanti: {type(exc).__name__}"
    result["toplam"] = time.monotonic() - started
    return result


def one_by_one(url: str, count: int, timeout: float) -> list[dict]:
    """Iki sorunun baslangici arasinda en az 6 sn: botun dakikada 12 isteklik sinirina takilmadan olculur."""
    results = []
    for index in range(count):
        if results:
            time.sleep(max(0.0, 6 - results[-1]["toplam"]))
        results.append(ask(url, QUESTIONS[index % len(QUESTIONS)], timeout))
    return results


def together(url: str, people: int, timeout: float) -> list[dict]:
    results: list[dict] = [{} for _ in range(people)]
    barrier = threading.Barrier(people)

    def person(index: int) -> None:
        barrier.wait()
        results[index] = ask(url, QUESTIONS[index % len(QUESTIONS)], timeout)

    threads = [threading.Thread(target=person, args=(index,)) for index in range(people)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


def percentile(values: list[float], share: float) -> float:
    """En yakin siradaki deger: 10 olcumde p90 dokuzuncudur."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * share) - 1)]


def report(title: str, results: list[dict]) -> bool:
    """Markdown tablosu basar (Actions ozetinde de okunur). Hepsi cevaplandiysa True."""
    seconds = lambda value: "-" if value is None else f"{value:.1f}"
    print(f"### {title}\n\n| Soru | Arama bitti (sn) | Bekleme bildirimi | İlk kelime (sn) | Toplam (sn) | Durum |\n|---|---|---|---|---|---|")
    for number, item in enumerate(sorted(results, key=lambda item: item["toplam"]), 1):
        print(f"| {number} | {seconds(item['arama'])} | {item['bekleme']} | {seconds(item['ilk'])} | {seconds(item['toplam'])} | {item['durum']} |")
    # bolum_gerekli ve kaynak_yok sabit metinle de gelebilir: cevaptir ama ilk kelime suresi yoktur.
    answered = [item for item in results if item["durum"] in {"yanit", "kaynak_yok", "bolum_gerekli"}]
    first = [item["ilk"] for item in answered if item["ilk"] is not None]
    print(f"\nCevaplanan: {len(answered)}/{len(results)}")
    if first:
        print(f"\nİlk kelime: ortanca {percentile(first, 0.5):.1f} sn, p90 {percentile(first, 0.9):.1f} sn, en uzun {max(first):.1f} sn")
        print(f"\nToplam: en uzun {max(item['toplam'] for item in answered):.1f} sn\n")
    return len(answered) == len(results)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolu Turkce harfleri basamayabiliyor
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("site", help="Sitenin adresi, or. https://ornek.sslip.io")
    parser.add_argument("--kisi", type=int, default=10, help="Ayni anda soran kisi sayisi")
    parser.add_argument("--tekli", type=int, default=0, help="Once tek tek sorulacak soru sayisi")
    parser.add_argument("--ara", type=float, default=60, help="Tekli sorularla ayni anda soranlar arasinda beklenen saniye")
    parser.add_argument("--onek", default="/api", help="API'nin sitedeki yolu")
    parser.add_argument("--sure", type=float, default=90, help="Bir soru icin en uzun bekleme (saniye)")
    args = parser.parse_args()
    url = f"{args.site.rstrip('/')}{args.onek}/chat/stream"
    complete = True
    if args.tekli:
        singles = one_by_one(url, args.tekli, args.sure)
        complete = report(f"Tek tek {args.tekli} soru", singles)
        if args.kisi:
            time.sleep(args.ara)  # dakikalik Gemini siniri bosalsin; ikinci olcum onu beklemesin
    if args.kisi:
        complete = report(f"Aynı anda {args.kisi} kişi", together(url, args.kisi, args.sure)) and complete
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
