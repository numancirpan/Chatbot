import { page, shot, S, URL, MOB, DESK, check, close, failures } from "./ortak.mjs";
const Q = "Zorunlu staj kaç iş günü?";
const day = 864e5, now = Date.now();
// main'deki eski sürümün kayıt biçimi
const old = (id, q, ago, a = "25 iş günü. [Kaynak 1]") => ({ id, title: q, updatedAt: now - ago, messages: [
  { id: id + "u", role: "user", text: q, createdAt: now - ago },
  { id: id + "a", role: "assistant", text: a, sources: [{ title: "Bilgisayar Mühendisliği - Staj", url: "https://bm.mf.duzce.edu.tr/sayfa/4a82/staj", number: 1 }], kind: "answer", createdAt: now - ago, language: "tr", program: "bilgisayar_muhendisligi", status: "done" }] });
const LONG = "Süreler: [Kaynak 1]\n\n| Ders | Süre | Dönem | Açıklama |\n|---|---|---|---|\n| BM399 | 25 iş günü | 5. yarıyıl | Yaz döneminde yapılır |\n| BM499 | 25 iş günü | 7. yarıyıl | Yaz döneminde yapılır |\n\n" + "Raporunuzu zamanında yükleyin. ".repeat(40);
const store = { "asistan.sohbetler": JSON.stringify([old("e1", "Staj raporunu ne zamana kadar yüklemeliyim?", day), old("e2", "Ders kaydında danışman onayı gerekiyor mu?", 4 * day, LONG), old("e3", "Yaz okulunda en fazla kaç AKTS alabilirim?", 20 * day)]) };
const overflow = (p) => p.evaluate(() => document.documentElement.scrollWidth <= innerWidth);
const idle = (p) => p.evaluate(() => document.getAnimations().filter((a) => a.playState === "running").length);
const top = (p, s) => p.evaluate((s) => document.querySelector(s)?.getBoundingClientRect().top, s);
const ask = async (p, q = Q) => { await p.fill("#soru", q); await p.keyboard.press("Enter"); };
const guard = (name, fn) => fn().catch((e) => check(name + " (test kırıldı)", false, String(e).split("\n")[0]));

const matrix = [];
for (const [v, vp] of [["masaustu", DESK], ["mobil", MOB]]) for (const [tema, dark] of [["acik", false], ["koyu", true]]) matrix.push([`${v}-${tema}`, { vp, dark, store }]);
matrix.push(["masaustu-en", { lang: "en-US", store }], ["mobil-en", { vp: MOB, lang: "en-US", dark: true, store }]);

const jobs = matrix.map(([n, o]) => () => guard(n, async () => {
  const p = await page(o), en = n.endsWith("en");
  await p.goto(URL); await S(1300); await shot(p, `${n}-1-ana`);
  check(`${n}: ana ekran yana taşmıyor`, await overflow(p));
  check(`${n}: ana ekran tam sığıyor, manzaranın altında boşluk yok`, await p.evaluate(() => { const m = document.querySelector("main"); return m.scrollHeight === m.firstElementChild.offsetHeight && m.scrollHeight === m.clientHeight; }), await p.evaluate(() => { const m = document.querySelector("main"); return [m.scrollHeight, m.firstElementChild.offsetHeight, m.clientHeight].join(); }));
  await p.fill("#soru", en ? "How many days of" : "Zorunlu staj kaç"); await S(300); await shot(p, `${n}-2-yazarken`);
  await ask(p, en ? "How many working days is the compulsory internship?" : Q); await S(1500); await shot(p, `${n}-3-aranirken`);
  await p.getByText(en ? "Sources" : "Kaynaklar", { exact: true }).waitFor(); await S(900); await shot(p, `${n}-4-yanit`);
  check(`${n}: sohbet yana taşmıyor`, await overflow(p));
  if (o.vp === MOB) { await p.getByRole("button", { name: en ? "Chat history" : "Sohbet geçmişi" }).click(); await S(400); await shot(p, `${n}-5-gecmis`); await p.keyboard.press("Escape"); await S(300); }
  await ask(p, "HATA dene"); await p.getByRole("alert").waitFor(); await S(600); await shot(p, `${n}-6-hata`);
  check(`${n}: hatada tekrar dene var`, await p.getByRole("button", { name: en ? "Try again" : "Tekrar dene" }).isVisible());
  check(`${n}: konsol temiz`, p.errs.filter((e) => !/500/.test(e)).length === 0, JSON.stringify(p.errs));
  await p.context().close();
}));

jobs.push(() => guard("geçiş", async () => {
  for (const [v, vp] of [["masaustu", DESK], ["mobil", MOB]]) {
    const p = await page({ vp }); await p.goto(URL); await S(1300);
    const home = await top(p, "[data-composer]"), houseTop = await top(p, "[data-house]");
    await p.getByRole("button", { name: Q }).click();
    await S(60); await shot(p, `gecis-${v}-0`);
    await p.waitForFunction(() => document.querySelector("[data-log]"));
    // Kareler zamanlamaya kalmasın diye animasyonlar durdurulup istenen ana getirilir.
    const at = (ms) => p.evaluate((ms) => document.getAnimations().forEach((a) => { if (a.effect.getTiming().iterations === Infinity) return; a.pause(); a.currentTime = Math.min(ms, a.effect.getComputedTiming().endTime); }), ms);
    const props = await p.evaluate(() => [...new Set(document.getAnimations().flatMap((a) => a.effect.getKeyframes().flatMap((k) => Object.keys(k))))].filter((k) => !["offset", "computedOffset", "easing", "composite"].includes(k)));
    check(`${v}: geçişte yalnız transform ve opacity oynuyor`, props.every((k) => ["transform", "opacity"].includes(k)), props.join());
    for (const ms of [60, 180, 280, 380]) { await at(ms); await shot(p, `gecis-${v}-${ms}`); }
    await p.evaluate(() => document.getAnimations().forEach((a) => a.effect.getTiming().iterations !== Infinity && a.finish()));
    await p.getByText("Kaynaklar", { exact: true }).waitFor(); await S(700);
    check(`${v}: kutu aşağıda`, (await top(p, "[data-composer]")) > home + 100);
    await p.getByRole("button", { name: "Yeni sohbet" }).last().click();
    for (const ms of [60, 200, 340]) { await at(ms); await shot(p, `donus-${v}-${ms}`); }
    await p.evaluate(() => document.getAnimations().forEach((a) => a.effect.getTiming().iterations !== Infinity && a.finish())); await S(200);
    check(`${v}: yeni sohbette kutu ve bina yerine döndü`, Math.abs((await top(p, "[data-composer]")) - home) < 2 && Math.abs((await top(p, "[data-house]")) - houseTop) < 2);
    check(`${v}: geçiş sonrası çalışan animasyon kalmadı`, (await idle(p)) === 0);
    await p.context().close();
  }
}));

for (const ms of [30, 100, 200, 400]) jobs.push(() => guard(`hızlı ${ms}`, async () => {
  const p = await page(); await p.goto(URL); await S(1200);
  const home = await top(p, "[data-composer]");
  await ask(p); await S(ms); await p.getByRole("button", { name: "Yeni sohbet" }).first().click(); await S(900);
  check(`soru + ${ms} ms sonra yeni sohbet: soru ekranı düzgün`, Math.abs((await top(p, "[data-composer]")) - home) < 2 && (await p.locator("h1").innerText()).startsWith("Ne öğrenmek") && (await idle(p)) === 0);
  const seen = await p.evaluate(() => [...document.querySelectorAll("[data-fade],[data-sky],[data-house],[data-composer]")].every((e) => getComputedStyle(e).opacity === "1"));
  check(`soru + ${ms} ms: hiçbir parça sönük kalmadı`, seen);
  await S(3500); await p.getByRole("button", { name: Q, exact: true }).first().click(); await S(900);
  check(`soru + ${ms} ms: yanıt arkada tamamlandı, geçmişten açılıyor`, await p.getByText("Kaynaklar", { exact: true }).isVisible());
  check(`soru + ${ms} ms: konsol temiz`, !p.errs.length, JSON.stringify(p.errs)); await p.context().close();
}));

for (const ms of [40, 250]) jobs.push(() => guard(`durdur ${ms}`, async () => {
  const p = await page({ vp: MOB }); await p.goto(URL); await S(1200);
  await ask(p, "YAVAS soru"); await S(ms); await p.getByRole("button", { name: "Yanıtı durdur" }).click(); await S(900);
  check(`geçişin ${ms}. ms'sinde durdurma çalışıyor`, (await p.getByText("Yanıt durduruldu.").isVisible()) && (await p.getByRole("button", { name: "Tekrar dene" }).isVisible()));
  if (ms === 40) await shot(p, "mobil-durduruldu"); await p.context().close();
}));

jobs.push(() => guard("hareketi azalt", async () => {
  const p = await page({ reduced: true }); await p.goto(URL); await S(800);
  await ask(p, "YAVAS soru"); await S(60);
  check("hareketi azalt: sohbet hemen geldi", await p.locator("[data-log]").isVisible());
  await S(200);
  const s = await p.evaluate(() => ({ n: document.getAnimations().filter((a) => a.playState === "running").length, lit: [...document.querySelectorAll("[data-avatar] [data-lit]")].every((e) => getComputedStyle(e).opacity === "1") }));
  check("hareketi azalt: animasyon yok, pencereler yanık", s.n === 0 && s.lit, JSON.stringify(s)); await p.context().close();
}));

jobs.push(() => guard("geçmiş", async () => {
  const p = await page({ store }); await p.goto(URL); await S(1200);
  check("eski kayıtlar tarih gruplarında", (await p.locator("nav h2").allInnerTexts()).join() === "Dün,Son 7 gün,Daha eski", (await p.locator("nav h2").allInnerTexts()).join());
  await p.getByRole("button", { name: "Ders kaydında danışman onayı gerekiyor mu?", exact: true }).first().click(); await S(900); await shot(p, "eski-sohbet-tablo");
  check("eski sohbet açılıyor", await p.getByRole("cell", { name: "BM399" }).isVisible());
  await p.getByRole("button", { name: "Yaz okulunda en fazla kaç AKTS alabilirim?" }).first().click(); await S(500);
  check("sohbetten sohbete geçiş", await p.getByRole("heading", { level: 1 }).innerText().then((x) => x.startsWith("Yaz okulunda")));
  await p.getByRole("button", { name: /^Sohbeti sil: Yaz/ }).hover(); await p.getByRole("button", { name: /^Sohbeti sil: Yaz/ }).click(); await S(700); await shot(p, "geri-al");
  check("silince liste kısalıyor", (await p.locator("nav li").count()) === 2);
  await p.getByRole("button", { name: "Geri al" }).click(); await S(900);
  check("geri alınca sohbet yeniden açık", (await p.locator("nav li").count()) === 3 && (await p.locator("[data-log]").isVisible()));
  await p.getByRole("button", { name: /^Sohbeti sil: Yaz/ }).click(); await S(8600);
  check("8 sn sonra geri al kapanıyor", !(await p.getByRole("button", { name: "Geri al" }).isVisible()));
  await p.getByRole("button", { name: "Sohbet geçmişi" }).click(); await S(500); await shot(p, "panel-gizli");
  await p.reload(); await S(900);
  check("gizli panel hatırlanıyor", (await p.locator("aside").evaluate((e) => getComputedStyle(e).visibility)) === "hidden" && (await p.locator("nav li").count()) === 2);
  await p.selectOption("select", "makine_muhendisligi"); await S(500); await shot(p, "makine-sorulari");
  check("örnek sorular bölüme göre", await p.getByRole("button", { name: "Dönem içinde staj yapabilir miyim?" }).isVisible());
  check("geçmiş: konsol temiz", !p.errs.length, JSON.stringify(p.errs)); await p.context().close();
}));

jobs.push(() => guard("diğer", async () => {
  const p = await page({ vp: { width: 380, height: 560 } }); await p.goto(URL); await S(1200); await shot(p, "mobil-kisa-ekran");
  await p.evaluate(() => document.querySelector("main").scrollTo(0, 9999)); await S(100); await shot(p, "mobil-kisa-ekran-alt");
  check("kısa ekran: manzaranın altında boşluk yok", await p.evaluate(() => { const m = document.querySelector("main"); return m.scrollHeight === m.firstElementChild.offsetHeight; }));
  await ask(p, "Yemekhane açık mı?"); await p.getByText("Kaynak bulunamadı").waitFor(); await S(500); await shot(p, "mobil-bulunamadi");
  check("kısa ekran: taşma yok", await overflow(p)); await p.context().close();
  const js = []; const q = await page(); q.on("response", async (r) => /\.js$/.test(r.url()) && js.push(r.url().split("/").pop()));
  await q.goto(URL, { waitUntil: "load" }); const first = [...js]; await S(1500);
  check("ilk açılışta sohbet kodu beklenmiyor, sonra arkadan iniyor", !first.some((x) => x.startsWith("Conversation")) && js.some((x) => x.startsWith("Conversation")), first.join());
  const icon = await q.request.get(URL + "favicon.svg"); check("sekme ikonu", icon.ok() && icon.headers()["content-type"].includes("svg"));
  await q.goto(URL + "#/yonetim"); await q.reload(); await S(800); check("yönetim sayfası açılıyor", await q.getByLabel("Yönetici şifresi").isVisible()); await q.context().close();
  const r = await page(); await r.route(/Conversation.*js/, (x) => x.abort()); await r.goto(URL); await S(800); await ask(r); await S(700);
  check("sohbet kodu inmezse açıklama ve yenile düğmesi", await r.getByRole("button", { name: "Sayfayı yenile" }).isVisible()); await r.context().close();
}));

const run = async () => { while (jobs.length) await jobs.shift()(); };
await Promise.all([run(), run(), run()]);
console.log(failures() ? `${failures()} KALDI` : "HEPSI GECTI");
await close();
