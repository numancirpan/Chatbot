#!/usr/bin/env bash
# Sunucuda uygulamayi gunceller: main'deki kodu ceker, GitHub Actions'in derledigi hazir
# imajlari indirir, konteynerleri yeniler ve api hazir olana kadar bekler.
#
# GitHub Actions (.github/workflows/deploy.yml) bunu her birlestirmeden sonra SSH ile calistirir.
# Elle de calistirilabilir:  bash ~/chatbot/deploy/deploy.sh
#
# Imaj sunucuda derlenmez: 1 GB bellekte derleme bir saatten uzun suruyor ve bellegi dolduruyor.
set -euo pipefail

cd "$(dirname "$0")/.."
COMPOSE=(docker compose -f docker-compose.prod.yml)

echo "== Kod guncelleniyor"
git pull --ff-only

echo "== Hazir imajlar indiriliyor"
"${COMPOSE[@]}" pull api web

echo "== Konteynerler yenileniyor"
"${COMPOSE[@]}" up -d --no-build --remove-orphans

# Eski imaj katmanlari diski doldurmasin
docker image prune -f > /dev/null

echo "== api'nin hazir olmasi bekleniyor (en fazla 10 dakika)"
for _ in $(seq 1 120); do
  if "${COMPOSE[@]}" exec -T api python -c \
      "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" \
      > /dev/null 2>&1; then
    echo "api hazir."
    "${COMPOSE[@]}" ps
    exit 0
  fi
  sleep 5
done

echo "api 10 dakikada hazir olmadi. Son kayitlar:"
"${COMPOSE[@]}" logs --tail 60 api
exit 1
