"""Secili bolumun kendi belgelerine kanitta ayrilmis yer.

Soru bolumu anmiyorsa ("Mezun olunca nerelerde çalışabilirim?", "Hazırlık zorunlu mu?") universitenin uzun yonetmelikleri
ilk 20'nin hepsini dolduruyor, cevabi tasiyan bolum ya da fakulte sayfasi modele hic gitmiyordu (kosu 37, 1 Ocak: on soru
cevapsiz kaldi, birkaci genel yonetmelikten yanlis cevaplandi). Ayni arama bir de yalniz bolumun ve fakultesinin
belgelerinde yapilir; oradaki ilk parcalar listede yoksa sona, listenin en zayif genel parcalarinin yerine girer.
"""
from typing import Dict, List, Set

from core.etiketler import UNIVERSITY, document_labels

SEATS = 4
# Kisa listede (ilk 5) yer ayrilmaz: genel belgeler ilk siralarda kalir, ayrilan yer yalniz uzun kanit listesinin sonundadir.
MIN_RESULTS = 5 * SEATS


def own_unit_indexes(scope: str, chunks: List[Dict]) -> Set[int]:
    """Yalniz bolumun ya da bagli oldugu fakultenin belgeleri (butun universite icin olanlar haric)."""
    chain = set(document_labels().unit_chain(scope)) - {UNIVERSITY}
    return {
        index for index, chunk in enumerate(chunks)
        if chunk.get("etiket") is not None and chunk["etiket"].units & chain and UNIVERSITY not in chunk["etiket"].units
    }


def reserve_seats(ranked: List[int], own_ranked: List[int], own: Set[int], k: int, seats: int = SEATS) -> List[int]:
    """own_ranked'in ilk `seats` parcasi ilk k'da olur. Yerlerini alttaki genel parcalar verir; sira baska degismez."""
    if k < MIN_RESULTS:
        return ranked
    top = ranked[:k]
    missing = [i for i in own_ranked[:seats] if i not in top]
    if not missing:
        return ranked
    if len(top) < k:
        return top + missing
    dropped = [i for i in reversed(top) if i not in own][: len(missing)]
    missing = missing[: len(dropped)]
    kept = [i for i in top if i not in dropped] + missing
    return kept + [i for i in ranked if i not in kept]
