"""Takip sorusu testinin dosyasi ve kosucusu (sahte LLM; Gemini gerekmez)."""

import subprocess
from pathlib import Path

import core.chatbot as chatbot
from tests.conftest import RecordingProvider
from tests.eval_takip import ask_chain, load_chains

ROOT = Path(__file__).resolve().parents[1]


def test_dosya_bicimi():
    data = load_chains()
    chains = data["chains"]
    assert len(chains) == 5
    assert sum(len(c["turns"]) for c in chains) == 24
    assert len({c["id"] for c in chains}) == 5
    for chain in chains:
        for turn in chain["turns"]:
            assert turn["soru"].strip() and turn["beklenen"].strip() and turn["kaynak"].strip()


def test_beklenen_cevaplari_bot_ve_veri_okumaz():
    # Test cevap anahtari koda ya da veriye sizmasin: yalniz test dosyalari adini anar.
    places = [ROOT / name for name in ("core", "pipeline", "web/src", "api.py", "deploy") if (ROOT / name).exists()]
    out = subprocess.run(
        ["grep", "-rl", "takip_questions", *map(str, places)], capture_output=True, text=True, check=False
    ).stdout.split()
    assert out == [], out


def test_zincir_tek_sohbette_sorulur_ve_anahtar_isteme_girmez(no_models, monkeypatch):
    provider = RecordingProvider()
    monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
    bot = chatbot.RAGChatbot()
    chain = load_chains()["chains"][3]  # yaz okulu: bolum secimi istemeyen sorular
    # Beklenen cevaplarin bir kismi belgeden aynen alindigi icin kanitta da gecer; isaretle ayirt edilir.
    for n, turn in enumerate(chain["turns"]):
        turn["beklenen"] = f"BEKLENEN-ISARETI-{n}"
    rows = ask_chain(bot, chain, "davranis")
    assert [r["id"] for r in rows] == [f"takip4_{n}" for n in range(1, 6)]
    # Her satirin turns alani o ana kadarki sorulardir; sohbet sifirlanmadan surer.
    assert rows[-1]["turns"] == [t["soru"] for t in chain["turns"]]
    assert len(bot.message_history.messages) == 10
    prompts = " ".join(call["prompt"] for call in provider.calls)
    assert "BEKLENEN-ISARETI" not in prompts
    assert rows[0]["beklenen"] == "BEKLENEN-ISARETI-0"


def test_takipte_bekleme_istek_sayisina_gore(monkeypatch):
    import tests.eval_takip as runner

    monkeypatch.setattr(runner.settings, "FOLLOW_UP_REWRITE", True, raising=False)
    assert [runner.requests_for_turn(n) for n in (1, 2, 5)] == [1, 2, 2]
    monkeypatch.setattr(runner.settings, "FOLLOW_UP_REWRITE", False, raising=False)
    assert runner.requests_for_turn(2) == 1


def test_otomatik_kosuda_takip_istege_bagli():
    yaml = __import__("pytest").importorskip("yaml")
    text = (ROOT / ".github" / "workflows" / "k2-answers.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    takip = workflow[True]["workflow_dispatch"]["inputs"]["takip"]
    assert takip["type"] == "boolean" and takip["default"] is False
    # Gonderimle baslayan kosuda yalniz commit mesajinda [takip] varsa; varsayilan toplu degismez.
    assert "'[takip]'" in workflow["env"]["TAKIP_EKLE"] and "inputs.takip" in workflow["env"]["TAKIP_EKLE"]
    assert workflow["env"]["CASES"].endswith("|| 'toplu' }}")
    assert 'SETS="golden heldout pilot_makine"' in text
    assert "python tests/eval_takip.py" in text
