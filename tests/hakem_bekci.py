"""Hakem bekcisi: yeni olcum cevaplarini bekler, yerel hakemle puanlar, raporu GitHub'a gonderir.

Baslatma (Windows): hakem.cmd dosyasina cift tikla ya da
  .venv\\Scripts\\python.exe tests\\hakem_bekci.py              # bekle, yeni kosu geldikce puanla (durdurma: Ctrl+C)
  ... tests\\hakem_bekci.py --deneme                            # 27 Aralik cevaplariyla siki istemi dene, bitince cik
  ... tests\\hakem_bekci.py --klasor C:\\...\\k2-cevaplar        # elle indirilen cevaplari puanla, bitince cik

Dogru kosu nasil secilir: k2-answers her kosunun cevaplarini olcum-sonuclari dalinda ayri bir klasore,
kosu numarasiyla yazar. Yalniz cevap isi basariyla bitmis (bilgi.json: cevap_isi = success) ve
rapor/kosu-<numara> dali henuz olmayan kosular, eskiden yeniye puanlanir.

Calisma klasorune dokunmaz: git'ten okur (git show) ve rapor commit'ini gecici bir index ile kurar;
acik dal, degisiklikler ve main oldugu gibi kalir. force-push yapmaz. Ara kararlar var/hakem altinda
saklanir; bilgisayar kapanirsa ayni kosu kaldigi yerden surer.

Veri cekme: ayni pencere, GitHub'da bekleyen bolum listesi varsa (veri-istek/<ad>) onu da ceker ve sonucu
veri/<ad> dalina gonderir; kurallari ve guvenlik sinirlari pipeline/veri_istegi.py'de.

Dosya karsilastirma: ayni pencere, botun elindeki dosyalari yeniden okuyup degisen var mi diye bakar (sinav ve
ders programlari gunde bir, hepsi haftada bir). Sonuc kaynak-dosya dalina gider; pipeline/dosya_karsilastir.py.

Duyuru taramasi: GitHub zamaninda baslatmadiysa bu pencere baslatir (pipeline/sabah_istegi.py).

Uzaktan izleme: durum hakem-durum dalindaki README.md'ye yazilir (is basinda, puanlarken ve beklerken
araliklarla); telefondan GitHub'da acilir. "Son haber" eskidiyse script ya da bilgisayar durmustur.
"""
import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import dosya_karsilastir, sabah_istegi, veri_istegi  # noqa: E402
from tests import hakem_siki  # noqa: E402

RESULT_BRANCH = "olcum-sonuclari"
STATUS_BRANCH = "hakem-durum"
TRIAL_BRANCH = "rapor/k2-2026-12-27-2"
WORK_DIR = ROOT / "var" / "hakem"
RUN_FOLDER = re.compile(r"^\d{4}-\d\d-\d\d_\d{4}_kosu-(\d+)$")
EXPECTED_FILES = {"pilot_makine": "data/pilot_makine_questions.json"}
SCORES_ONLY = {"heldout"}  # Katman 3: soru ve gerekce GitHub'a gitmez, yalniz sayilar
IDENTITY = {
    f"GIT_{who}_{field}": value
    for who in ("AUTHOR", "COMMITTER")
    for field, value in (("NAME", "Numan Çırpan"), ("EMAIL", "196259149+numancirpan@users.noreply.github.com"))
}
MAX_ATTEMPTS = 3
STATUS_WORKING_MINUTES = 10  # puanlarken durum sayfasi en sik bu aralikla yazilir
STATUS_WAITING_MINUTES = 60  # beklerken "hala acigim" haberi
SCAN_RETRY = timedelta(hours=1)  # baslatilan tarama siteleri acamadiysa yeniden istenir
LOCK_PORT = 47653


class HakemError(RuntimeError):
    """Beklenen aksakliklar (Ollama kapali, git hatasi): mesaj yazilir, bekci calismaya devam eder."""


def public_text(text) -> str:
    """Durum sayfasi herkese acik: adres, dosya yolu ve kullanici adi gecen parcalar yazilmaz."""
    return re.sub(r"\S*(?:://|[\\/@])\S*", "...", str(text))


def say(text: str) -> None:
    print(f"[{datetime.now():%H:%M}] {text}", flush=True)


# --- git: calisma klasorune ve acik dala dokunmadan ---

def git(*args, data: bytes | None = None, env: dict | None = None) -> bytes:
    # Sifre penceresi acilip bekciyi kilitlemesin: kayitli giris yoksa hata verir.
    full_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never", **(env or {})}
    done = subprocess.run(["git", *args], cwd=ROOT, input=data, capture_output=True, env=full_env)
    if done.returncode:
        raise HakemError(f"git {args[0]} basarisiz: {done.stderr.decode('utf-8', 'replace').strip()[-300:]}")
    return done.stdout


def show_json(ref: str, path: str):
    return json.loads(git("show", f"{ref}:{path}").decode("utf-8"))


def remote_branches(pattern: str) -> set:
    lines = git("ls-remote", "--heads", "origin", pattern).decode().splitlines()
    return {line.split("refs/heads/", 1)[1] for line in lines if "refs/heads/" in line}


def fetch(branch: str) -> None:
    git("fetch", "-q", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}")


def check_login() -> bool:
    """Puanlama bittikten sonra degil, basta soyle: gonderme girisi yoksa ne yapilacagini yazar."""
    try:
        git("push", "-q", "--dry-run", "origin", f"HEAD:refs/heads/{STATUS_BRANCH}-giris-denemesi")
        return True
    except HakemError as exc:
        say(f"UYARI: GitHub'a gonderilemiyor, puanlama yine de yapilir ve sonuc saklanir. {exc}")
        say("Giris icin baska bir pencerede: git config --global credential.helper manager ; git push --dry-run")
        return False


def push_files(branch: str, base: str | None, files: dict, message: str) -> None:
    """files (yol -> metin) dosyalarini base uzerine tek commit yapip branch'e gonderir (base yoksa bos dal)."""
    index = WORK_DIR / "gecici-index"
    index.unlink(missing_ok=True)
    env = {**IDENTITY, "GIT_INDEX_FILE": str(index)}
    try:
        git("read-tree", base or "--empty", env=env)
        for path, text in files.items():
            blob = git("hash-object", "-w", "--stdin", data=text.encode("utf-8")).decode().strip()
            git("update-index", "--add", "--cacheinfo", f"100644,{blob},{path}", env=env)
        tree = git("write-tree", env=env).decode().strip()
        parent = ["-p", base] if base else []
        commit = git("commit-tree", tree, *parent, "-F", "-", data=message.encode("utf-8"), env=env).decode().strip()
    finally:
        index.unlink(missing_ok=True)
    git("push", "-q", "origin", f"{commit}:refs/heads/{branch}")


def push_report(branch: str, files: dict, message: str) -> None:
    fetch("main")
    push_files(branch, "origin/main", files, message)


class StatusPage:
    """hakem-durum dalindaki README.md. Yazilamazsa puanlama durmaz; uyari bir kez soylenir."""

    def __init__(self, clock=time.monotonic):
        self.clock, self.last, self.warned, self.history = clock, None, False, []

    def due(self, minutes: float) -> bool:
        return self.last is None or self.clock() - self.last >= minutes * 60

    def write(self, state: str, detail: str = "", every: float = 0) -> None:
        """every: son yazmadan bu kadar dakika gecmediyse yazma (0 = hemen; gecmise de eklenir)."""
        if every and not self.due(every):
            return
        now = datetime.now()
        if not every:
            self.history = [f"- {now:%d.%m %H:%M} {state}", *self.history][:15]
        lines = ["# Hakem durumu", "", f"**{state}**", "", f"Son haber: {now:%d.%m.%Y %H:%M}", ""]
        lines += [detail, ""] if detail else []
        lines += ["Puanlarken yaklaşık 10 dakikada bir, beklerken saatte bir yenilenir. Daha eskiyse script ya da bilgisayar durmuştur.",
                  "", "## Son olaylar", "", *self.history, ""]
        self.last = self.clock()
        try:
            base = None
            if remote_branches(STATUS_BRANCH):
                fetch(STATUS_BRANCH)
                base = f"origin/{STATUS_BRANCH}"
            push_files(STATUS_BRANCH, base, {"README.md": "\n".join(lines)}, f"Hakem: {state}\n")
        except HakemError as exc:
            if not self.warned:
                say(f"UYARI: durum sayfasi yazilamadi, puanlama suruyor. {exc}")
            self.warned = True


status = StatusPage()


# --- hangi kosu ---

def pending_runs(folders: list, info_of, scored: set) -> list:
    """Puanlanacak kosular, eskiden yeniye: [(numara, klasor, bilgi)]. Ayni numaranin son klasoru gecerli."""
    latest = {}
    for folder in sorted(folders):
        match = RUN_FOLDER.match(folder)
        if not match or f"rapor/kosu-{match[1]}" in scored:
            continue
        info = info_of(folder)
        if info.get("cevap_isi") == "success":
            latest[int(match[1])] = (folder, info)
    return [(number, *latest[number]) for number in sorted(latest)]


def find_runs() -> list:
    if not remote_branches(RESULT_BRANCH):
        return []
    fetch(RESULT_BRANCH)
    ref = f"origin/{RESULT_BRANCH}"
    folders = [line for line in git("ls-tree", "--name-only", ref).decode().splitlines() if RUN_FOLDER.match(line)]
    return pending_runs(folders, lambda folder: show_json(ref, f"{folder}/bilgi.json"), remote_branches("rapor/kosu-*"))


def run_answers(folder: str) -> list:
    ref = f"origin/{RESULT_BRANCH}"
    names = git("ls-tree", "--name-only", ref, f"{folder}/").decode().splitlines()
    return [show_json(ref, name) for name in names if name.endswith("_answers.json")]


def load_expected(sets: list, info: dict) -> dict:
    """Beklenen cevaplar, kosunun yapildigi commit'ten; o commit alinamazsa yerel dosyadan."""
    expected = {}
    for name in sets:
        path = EXPECTED_FILES.get(name)
        if not path:
            continue
        try:
            fetch(info["dal"])
            data = show_json(info["commit"], path)
        except (HakemError, KeyError):
            say(f"{name}: beklenen cevaplar bu bilgisayardaki dosyadan okunuyor.")
            data = json.loads((ROOT / path).read_text(encoding="utf-8"))
        expected.update({case["id"]: case.get("beklenen", "") for case in data["cases"]})
    return expected


# --- Ollama ---

def ollama_models(base_url: str) -> list | None:
    """Kurulu modeller; Ollama cevap vermiyorsa None."""
    import requests

    try:
        reply = requests.get(f"{base_url}/api/tags", timeout=5)
        reply.raise_for_status()
        return [model["name"] for model in reply.json().get("models", [])]
    except (requests.RequestException, ValueError):
        return None


def ollama_command() -> list | None:
    # Once uygulama: modellerin yeri uygulamanin ayarinda olabilir, "ollama serve" onu bilmez.
    app = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama app.exe"
    if os.name == "nt" and app.is_file():
        return [str(app)]
    found = shutil.which("ollama")
    return [found, "serve"] if found else None


def ensure_ollama(base_url: str, model: str, wait: int = 120) -> None:
    models = ollama_models(base_url)
    if models is None:
        command = ollama_command()
        if not command:
            raise HakemError("Ollama bulunamadi. Ollama'yi elle ac; bekci kendisi devam eder.")
        say("Ollama kapali, baslatiliyor...")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
        deadline = time.monotonic() + wait
        while models is None and time.monotonic() < deadline:
            time.sleep(3)
            models = ollama_models(base_url)
        if models is None:
            raise HakemError("Ollama acilamadi, puanlama yapilmadi. Ollama'yi elle ac; bekci kendisi devam eder.")
    if model not in models and f"{model}:latest" not in models:
        raise HakemError(f"Hakem modeli kurulu degil: once `ollama pull {model}` calistir.")


# --- puanlama ---

def too_many_errors(errors: int, total: int) -> bool:
    return errors > max(1, total * 0.02)


def judge_all(rows: list, judge_one, store: Path, label: str, check_judge) -> list:
    """Her satiri puanlar; kararlar aninda store'a yazilir, hatali olanlar sonraki denemede yeniden sorulur."""
    done = {}
    if store.exists():
        for line in store.read_text(encoding="utf-8").splitlines():
            try:
                saved = json.loads(line)
            except json.JSONDecodeError:  # yazarken kapanmis satir
                continue
            if "judge_error" not in saved:
                done[saved["id"]] = saved
    store.parent.mkdir(parents=True, exist_ok=True)
    with store.open("a", encoding="utf-8") as fh:
        for n, row in enumerate(rows, 1):
            if row["id"] in done:
                continue
            verdict = judge_one(row)
            if "judge_error" in verdict:
                check_judge()  # Ollama kapandiysa yeniden acar; acilmazsa burada durulur, karar uydurulmaz
                verdict = judge_one(row)
            done[row["id"]] = verdict
            fh.write("\n" + json.dumps(verdict, ensure_ascii=False))
            fh.flush()
            say(f"{label} {n}/{len(rows)} {row['id']}" + (" HATA" if "judge_error" in verdict else ""))
            status.write("Puanlıyor", f"{label}: {n}/{len(rows)}", every=STATUS_WORKING_MINUTES)
    return [done[row["id"]] for row in rows]


def score(answer_sets: list, expected: dict, prompts: list, folder: Path, info: dict) -> tuple[dict, list]:
    """Butun setleri puanlar. Donen: (rapor dosyalari, ozet satirlari). Hata coksa HakemError."""
    from core import settings
    from core.llm import OllamaProvider
    from tests import eval_answers

    provider = OllamaProvider(settings.OLLAMA_BASE_URL)  # .env'de baska saglayici secili olsa da yerel model
    model = settings.JUDGE_MODEL

    def check_judge():
        ensure_ollama(settings.OLLAMA_BASE_URL, model)

    def ask(prompt, schema):
        options = {"temperature": 0, "num_ctx": settings.JUDGE_NUM_CTX}
        return provider.generate_json(model, prompt, schema, options=options, timeout=900, chat=True)

    def judge_old(row):
        prompt = eval_answers.JUDGE_PROMPT.format(
            history=" | ".join(row["turns"][:-1]) or "-", question=row["question"],
            behavior=row["behavior_text"], evidence=row["evidence"], answer=row["answer"],
        )
        try:
            return {"id": row["id"], **json.loads(ask(prompt, eval_answers.JUDGE_SCHEMA))}
        except Exception as exc:
            return {"id": row["id"], "judge_error": str(exc)}

    check_judge()
    files, lines, comparison, suspects = {}, [], [], {}
    reference = json.loads((ROOT / "data" / "hakem_kiyas.json").read_text(encoding="utf-8"))["kararlar"]
    started = time.monotonic()
    for answers in answer_sets:
        name, rows, program = answers["report_name"], answers["rows"], answers.get("program_scope", "")
        old_ok = {row["id"]: row["double_verified"] for row in rows if "double_verified" in row}
        for prompt in prompts:
            if prompt == "eski":
                verdicts = judge_all(rows, judge_old, folder / f"{name}-eski.jsonl", f"{name} (eski istem)", check_judge)
            else:
                verdicts = judge_all(
                    rows, lambda row: hakem_siki.judge(ask, row, program, expected.get(row["id"], "")),
                    folder / f"{name}-{hakem_siki.PROMPT_VERSION}.jsonl", f"{name} (siki istem)", check_judge,
                )
            errors = sum("judge_error" in verdict for verdict in verdicts)
            if too_many_errors(errors, len(rows)):
                raise HakemError(f"{name}: {errors}/{len(rows)} soruda hakem hata verdi, sonuc gecersiz sayildi ve gonderilmedi.")
            if prompt == "eski":
                blank = {"grounded": False, "answers_question": False, "behavior_ok": False, "unsupported": []}
                merged = [{**row, **blank, **verdict} for row, verdict in zip(rows, verdicts)]
                for row in merged:
                    row["double_verified"] = eval_answers.is_double_verified(row)
                old_ok = {row["id"]: row["double_verified"] for row in merged}
                summary = eval_answers.summarize(merged, rows[0]["bot_model"], model, program, answers.get("search_setup", {}))
                report, target = {"summary": summary, "rows": merged}, f"{name}_eval_latest.json"
                lines.append(f"{name}, eski istem: {sum(old_ok.values())}/{len(rows)}")
            else:
                summary = {**hakem_siki.summarize(verdicts), "judge_model": model}
                texts = {row["id"]: row["answer"] for row in rows}
                report = {"summary": summary, "rows": [{**v, "answer": texts[v["id"]]} for v in verdicts]}
                target = f"{name}_siki_latest.json"
                lines.append(f"{name}, siki istem: hatasiz {summary['hatasiz']}/{len(rows)}, tam dogru {summary['tam_dogru']}, eksik {summary['eksik']}, supheli {summary['supheli']}")
                if name not in SCORES_ONLY:
                    suspects[name] = sorted(row["id"] for row in verdicts if hakem_siki.is_suspect(row))
                result = hakem_siki.compare(verdicts, reference, old_ok)
                if result:
                    comparison.append({"set": name, **result})
                    lines.append(
                        f"{name}, 27 Aralik okumasiyla: bilinen {result['bilinen_yanlis']} yanlisin {result['bilinen_yanlisi_yakaladi']}'ini "
                        f"yakaladi, {result['bilinen_dogru']} dogrunun {result['dogruya_yanlis_dedi']}'ine yanlis dedi; "
                        f"supheli listesinde yanlislarin {result['bilinen_yanlisi_isaretledi']}'i, dogrularin {result['dogruyu_isaretledi']}'i var"
                    )
            if name in SCORES_ONLY:
                report.pop("rows")
            files[f"data/reports/{target}"] = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    details = {**info, "hakem": model, "istemler": prompts, "siki_istem": hakem_siki.PROMPT_VERSION,
               "sure_dakika": round((time.monotonic() - started) / 60), "ozet": lines, "kiyas": comparison, "kontrol_edilecek": suspects}
    files["data/reports/kosu_bilgisi.json"] = json.dumps(details, ensure_ascii=False, indent=2) + "\n"
    return files, lines


def process(branch: str, title: str, info: dict, answer_sets: list, prompts: list) -> None:
    """Puanla, once diske yaz, sonra gonder. Gonderilemezse rapor diskte kalir ve sonra yeniden denenir."""
    folder = WORK_DIR / branch.replace("/", "_")
    ready = folder / "gonderilecek.json"
    if remote_branches(branch):  # gonderilmis: yeniden puanlama, var olan rapora da dokunma
        say(f"{branch} zaten GitHub'da, yapilacak is yok. Yeniden puanlamak icin once o dali sil.")
        return
    if ready.exists():
        package = json.loads(ready.read_text(encoding="utf-8"))
    else:
        expected = load_expected([answers["report_name"] for answers in answer_sets], info)
        status.write(f"Puanlama başladı: {title}")
        files, lines = score(answer_sets, expected, prompts, folder, info)
        package = {"files": files, "message": f"Rapor: {title}\n\n" + "\n".join(lines) + "\n", "lines": lines}
        folder.mkdir(parents=True, exist_ok=True)
        ready.with_suffix(".tmp").write_text(json.dumps(package, ensure_ascii=False), encoding="utf-8")
        ready.with_suffix(".tmp").replace(ready)
    for line in package["lines"]:
        say(line)
    try:
        push_report(branch, package["files"], package["message"])
    except HakemError as exc:
        raise HakemError(f"Rapor hazir ama gonderilemedi, yeniden denenecek ({ready}). {exc}") from exc
    ready.unlink()  # dal sonradan silinirse eski sonuc degil, yeniden puanlama gonderilsin
    for store in folder.glob("*.jsonl"):
        store.replace(store.with_suffix(".gonderildi"))
    say(f"Gonderildi: {branch}")
    status.write(f"Bitti: {title}", f"Rapor dalı: `{branch}`\n\n" + "\n".join(f"- {line}" for line in package["lines"]))


# --- calistirma ---

def local_sets(folder: Path) -> list:
    paths = sorted(folder.glob("*_answers.json"))
    if not paths:
        raise HakemError(f"{folder} icinde *_answers.json yok.")
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def trial_sets() -> list:
    fetch(TRIAL_BRANCH)
    ref = f"origin/{TRIAL_BRANCH}"
    golden = show_json(ref, "data/reports/answer_eval_latest.json")
    pilot = show_json(ref, "pilot_makine_answers.json")
    return [
        {"report_name": "answer", "program_scope": golden["summary"]["program_scope"], "rows": golden["rows"]},
        {**pilot, "report_name": "pilot_makine"},
    ]


def fetch_requested_data(attempts: dict) -> None:
    """Bekleyen veri isteklerini yapar. Hata bekciyi durdurmaz; istek MAX_ATTEMPTS kez denenir."""
    for branch in veri_istegi.waiting(remote_branches(f"{veri_istegi.REQUEST_PREFIX}*"), remote_branches(f"{veri_istegi.RESULT_PREFIX}*")):
        if attempts.get(branch, 0) >= MAX_ATTEMPTS:
            continue
        attempts[branch] = attempts.get(branch, 0) + 1
        name = branch.removeprefix(veri_istegi.REQUEST_PREFIX)
        say(f"Veri istegi: {name}. Universite sitesinden yavas yavas cekiliyor, uzun surebilir.")
        status.write(f"Veri çekiliyor: {name}")
        try:
            counts = veri_istegi.run_request(branch, git, WORK_DIR, push_files)
        except (HakemError, ValueError, OSError, subprocess.SubprocessError) as exc:
            say(f"UYARI veri istegi {name}: {exc}")
            status.write(f"Sorun: veri {name}", public_text(exc))
            continue
        summary = ", ".join(f"{unit}: {count} kaynak" for unit, count in counts.items())
        say(f"Veri gonderildi: {veri_istegi.RESULT_PREFIX}{name} ({summary})")
        status.write(f"Veri geldi: {name}", summary)


def compare_files() -> None:
    """Sirasi geldiyse dosyalari eldeki veriyle karsilastirir. Hata bekciyi durdurmaz; iki saat sonra yeniden denenir."""
    scope = dosya_karsilastir.due(WORK_DIR, datetime.now())
    if not scope:
        return
    label = "Butun dosyalar" if scope == dosya_karsilastir.ALL else "Sinav ve ders programi dosyalari"
    say(f"{label} eldeki veriyle karsilastiriliyor; uzun surebilir.")
    status.write("Dosyalar karşılaştırılıyor")
    try:
        exists = bool(remote_branches(dosya_karsilastir.RESULT_BRANCH))
        counts = dosya_karsilastir.run(scope, git, WORK_DIR, push_files, exists, datetime.now())
    except (HakemError, ValueError, OSError, subprocess.SubprocessError) as exc:
        say(f"UYARI karsilastirma: {exc}")
        status.write("Sorun: dosya karşılaştırma", public_text(exc))
        return
    summary = ", ".join(f"{name} {count}" for name, count in sorted(counts.items()))
    say(f"Karsilastirma bitti: {summary}")
    status.write("Dosyalar karşılaştırıldı", summary)


def start_late_scan(asked: dict) -> None:
    """GitHub taramayi zamaninda baslatmadiysa baslatir. Bittigi gorulunce sonraki tura kadar bakilmaz."""
    now = datetime.now().astimezone()
    if asked.get("bitti") == sabah_istegi.round_start(now) or now - asked.get("son", now - SCAN_RETRY) < SCAN_RETRY:
        return
    result = sabah_istegi.request_scan(git, push_files, remote_branches(sabah_istegi.START_BRANCH), now)
    if result == sabah_istegi.DONE:
        asked["bitti"] = sabah_istegi.round_start(now)
    elif result == sabah_istegi.SENT:
        asked["son"] = now
        say("Duyuru taramasi zamaninda baslamamis; GitHub'da baslatildi.")


def watch(prompts: list, minutes: float) -> None:
    say(f"Bekliyor: {RESULT_BRANCH} dalina {minutes:g} dakikada bir bakiliyor. Durdurmak icin Ctrl+C.")
    status.write("Açıldı, yeni koşu bekliyor")
    attempts: dict = {}
    data_attempts: dict = {}
    scan_asked: dict = {}
    announced = None
    while True:
        try:
            start_late_scan(scan_asked)
        except (HakemError, ValueError, OSError) as exc:
            say(f"UYARI duyuru taramasi: {exc}")
        try:
            runs = [run for run in find_runs() if attempts.get(run[0], 0) < MAX_ATTEMPTS]
            state = [number for number, *_ in runs]
            if state != announced:
                say(f"Puanlanacak kosu: {', '.join(map(str, state))}" if state else "Yeni kosu yok.")
                announced = state
            for number, folder, info in runs:
                attempts[number] = attempts.get(number, 0) + 1
                title = f"koşu {number} ({info['dal']}, {info['commit'][:7]})"
                say(f"Kosu {number} basliyor: dal {info['dal']}, commit {info['commit'][:7]}, model {info['model']}")
                try:
                    process(f"rapor/kosu-{number}", title, {"kosu": number, "klasor": folder, **info}, run_answers(folder), prompts)
                except HakemError as exc:
                    say(f"UYARI kosu {number}: {exc}")
                    status.write(f"Sorun: koşu {number}", public_text(exc))
                    ready = WORK_DIR / f"rapor_kosu-{number}" / "gonderilecek.json"
                    if ready.exists() or "Ollama" in str(exc) or "ollama pull" in str(exc):
                        attempts[number] = 0  # gecici engel (ag, Ollama): duzelene kadar denenir
                    elif attempts[number] >= MAX_ATTEMPTS:
                        say(f"Kosu {number} {MAX_ATTEMPTS} kez denendi, bekci yeniden acilana kadar atlaniyor.")
            fetch_requested_data(data_attempts)  # once puanlama, sonra veri, en son karsilastirma
            compare_files()
        except HakemError as exc:
            say(f"UYARI: {exc}")
        status.write("Bekliyor, yeni koşu yok", every=STATUS_WAITING_MINUTES)
        time.sleep(minutes * 60)


def main(argv: list | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Yeni olcum cevaplarini bekler, yerel hakemle puanlar, raporu gonderir.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--klasor", type=Path, help="Elle indirilen *_answers.json klasoru; puanla ve cik")
    mode.add_argument("--deneme", action="store_true", help="27 Aralik cevaplariyla siki istemi dene ve cik")
    parser.add_argument("--istem", choices=["ikisi", "siki", "eski"], default="ikisi", help="Hangi hakem istemi (varsayilan: ikisi)")
    parser.add_argument("--dakika", type=float, default=5, help="Kac dakikada bir bakilsin")
    args = parser.parse_args(argv)
    prompts = ["eski", "siki"] if args.istem == "ikisi" else [args.istem]

    lock = socket.socket()
    try:
        lock.bind(("127.0.0.1", LOCK_PORT))  # ikinci bekci ayni kosuyu puanlamasin
    except OSError:
        print("Hakem bekcisi zaten acik; bu pencereyi kapatabilirsin.")
        return 1
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    try:
        check_login()
        if args.deneme:
            info = {"dal": TRIAL_BRANCH, "commit": git("ls-remote", "origin", f"refs/heads/{TRIAL_BRANCH}").decode()[:40]}
            process(f"rapor/hakem-deneme-{hakem_siki.PROMPT_VERSION}", "sıkı istem denemesi, 27 Aralık cevapları", info, trial_sets(), ["siki"])
        elif args.klasor:
            sets = local_sets(args.klasor)
            stamp = hakem_siki.answer_hash("".join(row["answer"] for answers in sets for row in answers["rows"]))[:8]
            process(f"rapor/elle-{stamp}", f"elle verilen cevaplar ({stamp})", {"klasor": args.klasor.name}, sets, prompts)
        else:
            watch(prompts, args.dakika)
    except HakemError as exc:
        say(f"DURDU: {exc}")
        status.write("Durdu", public_text(exc))
        return 1
    except KeyboardInterrupt:
        say("Durduruldu. Yarim kalan kosu bir sonraki acilista kaldigi yerden surer.")
        status.write("Elle durduruldu")
    finally:
        lock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
