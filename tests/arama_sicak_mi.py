"""Uzun bosluktan sonraki ilk soru yavas mi? Bolum secilmeden sorulan staj sorusu aramayi yapar ama dil modelini
cagirmaz ("hangi bolum?" cevabi sabittir): Gemini kotasi harcanmaz, sure aramanin suresidir."""

import json
import sys
import time
import urllib.request  # yalniz standart kitaplik
import uuid

url = sys.argv[1].rstrip("/") + "/api/chat/stream"
for pause in (0, 0, 0, 0, 0):
    time.sleep(pause)
    body = {"query": "Zorunlu staj kaç iş günü?", "session_id": f"sicak-{uuid.uuid4()}", "language": "tr", "deneme": True}
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "X-Tarayici": str(uuid.uuid4())})
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=90) as response:
        text = response.read().decode()
    state = json.loads(text.split("event: done\ndata: ")[1].split("\n")[0])["durum"]
    print(f"bosluk {pause} sn -> {time.monotonic() - started:.1f} sn ({state})", flush=True)
