import { createRequire } from "node:module";
import { mkdirSync } from "node:fs";
const { chromium } = createRequire("/tmp/pw/")("playwright");
const URL = "http://localhost:4174/", OUT = process.argv[2];
mkdirSync(OUT, { recursive: true });
const S = (ms) => new Promise((r) => setTimeout(r, ms));
const DESK = { width: 1280, height: 900 }, MOB = { width: 380, height: 800 };
const browser = await chromium.launch();
let bad = 0;
const check = (name, ok, extra = "") => { if (!ok) bad++; console.log(ok ? "GECTI" : "KALDI", name, ok ? "" : extra); };
const guard = (name, fn) => fn().catch((e) => check(name + " (test kırıldı)", false, String(e).split("\n").slice(0, 3).join(" ")));

async function page({ vp = DESK, lang = "tr-TR", dark, reduced, store } = {}) {
  const touch = vp.width < 700;
  const c = await browser.newContext({ viewport: vp, locale: lang, colorScheme: dark ? "dark" : "light", reducedMotion: reduced ? "reduce" : "no-preference", hasTouch: touch, isMobile: touch, deviceScaleFactor: 1 });
  if (store) await c.addInitScript((s) => { for (const [k, v] of Object.entries(s)) if (!localStorage.getItem(k)) localStorage.setItem(k, v); }, store);
  const p = await c.newPage();
  p.errs = [];
  p.on("pageerror", (e) => p.errs.push("PAGEERROR " + e.message));
  p.on("console", (m) => ["error", "warning"].includes(m.type()) && p.errs.push(m.text()));
  p.sent = [];
  p.on("request", (r) => r.method() === "POST" && p.sent.push([r.url().split("/api")[1], r.postDataJSON()]));
  await p.goto(URL); await S(900);
  return p;
}
const shot = (p, n) => p.screenshot({ path: `${OUT}/${n}.png` });
const overflow = (p) => p.evaluate(() => document.documentElement.scrollWidth <= innerWidth);
const ask = async (p, q, en) => { await p.getByLabel(en ? "Your question" : "Sorunuz").fill(q); await p.keyboard.press("Enter"); };
/** 44 px'ten kısa düğme, bağlantı ve seçenekler (cevap içindeki [n] etiketi metnin parçasıdır, sayılmaz). */
const small = (p) => p.evaluate(() => [...document.querySelectorAll("section button, section a:not(p a), form label:has(input), form button")].filter((e) => e.offsetParent && e.getBoundingClientRect().height < 43.5).map((e) => `${e.textContent.slice(0, 30)}=${e.getBoundingClientRect().height}`));
/** Metnin zeminle kontrastı; en düşüğü döner. */
const contrast = (p) => p.evaluate(() => {
  const ctx = Object.assign(document.createElement("canvas"), { width: 1, height: 1 }).getContext("2d", { willReadFrequently: true });
  const rgb = (c) => { ctx.clearRect(0, 0, 1, 1); ctx.fillStyle = c; ctx.fillRect(0, 0, 1, 1); return [...ctx.getImageData(0, 0, 1, 1).data]; };
  const lum = (c) => { const [r, g, b] = c.map((v) => (v /= 255) <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
  const under = (e) => { for (; e; e = e.parentElement) { const c = rgb(getComputedStyle(e).backgroundColor); if (c[3] > 250) return c.slice(0, 3); } return rgb("canvas").slice(0, 3); };
  let worst = [99, ""];
  for (const e of document.querySelectorAll("section *, form *")) {
    if (!e.offsetParent || e.matches(":disabled, .sr-only, .sr-only *") || ![...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())) continue;
    const [a, b] = [lum(rgb(getComputedStyle(e).color).slice(0, 3)), lum(under(e))], r = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
    if (r < worst[0]) worst = [r, e.textContent.slice(0, 40)];
  }
  return worst;
});

const T = {
  tr: { q: "Zorunlu staj kaç iş günü?", none: "Yaz okulunda yemekhane açık mı?", src: "Kaynaklar", next: "Bunları da sorabilirsiniz", near: "Şunlardan biri işinize yarayabilir", open: "Belgeyi aç", down: "Beğenmedim", why: "Sorun neydi?", old: "Eski bilgi", send: "Gönder", thanks: /geri bildiriminiz kaydedildi/, unit: "Bilgisayar Mühendisliği Bölüm Sekreterliği" },
  en: { q: "How many working days is the compulsory internship (staj)?", none: "Is the cafeteria open in summer school?", src: "Sources", next: "You can also ask", near: "One of these may help", open: "Open the document", down: "Not helpful", why: "What was wrong?", old: "Out of date", send: "Send", thanks: /thank/i, unit: "Computer Engineering Department Office" },
};
const jobs = [];
for (const [v, vp] of [["masaustu", DESK], ["mobil", MOB]])
  for (const [tema, dark, dil] of [["acik", false, "tr"], ["koyu", true, "tr"], ["en", v === "mobil", "en"]]) {
    const n = `${v}-${tema}`, t = T[dil], en = dil === "en";
    jobs.push(() => guard(n, async () => {
      const p = await page({ vp, dark, lang: en ? "en-US" : "tr-TR" });
      await ask(p, t.q, en);
      await p.getByRole("heading", { name: t.src }).waitFor(); await S(1000);
      await shot(p, `${n}-1-yanit`);
      check(`${n}: devam soruları var`, await p.getByRole("heading", { name: t.next }).isVisible());
      const card = p.locator("button[data-numbers]").first();
      check(`${n}: kart kapalı geliyor`, (await card.getAttribute("aria-expanded")) === "false");
      await p.locator(".answer button").first().click(); await S(500);
      check(`${n}: [n] etiketi kartı açıp odaklıyor`, (await p.locator("button[data-numbers][aria-expanded=true]:focus").count()) === 1);
      check(`${n}: belgedeki cümle görünüyor`, (await p.locator("blockquote:visible").first().innerText()).length > 20);
      const doc = p.getByRole("link", { name: t.open }).first();
      check(`${n}: belge yeni sekmede, gerçek adreste`, /^https:\/\/[\w.]+\.duzce\.edu\.tr\//.test(await doc.getAttribute("href")) && (await doc.getAttribute("target")) === "_blank");
      await p.locator("button[data-numbers][aria-expanded=true]").scrollIntoViewIfNeeded(); await shot(p, `${n}-2-kaynak`);
      check(`${n}: açık kartta taşma yok`, await overflow(p));
      const box = (await contrast(p)); check(`${n}: kontrast ≥ 4.5`, box[0] >= 4.5, box.join(" "));
      await p.getByRole("button", { name: t.down, exact: true }).click(); await S(300);
      const form = p.locator("form", { has: p.locator("fieldset") });
      check(`${n}: neden formunda odak ilk nedende`, await form.locator("input").first().evaluate((e) => e === document.activeElement));
      await form.getByText(t.old, { exact: true }).click(); await form.scrollIntoViewIfNeeded(); await S(250); await shot(p, `${n}-3-neden`);
      const c2 = await contrast(p); check(`${n}: neden formunda kontrast ≥ 4.5`, c2[0] >= 4.5, c2.join(" "));
      const low = await small(p); check(`${n}: dokunma alanları ≥ 44 px`, !low.length, low.join(" | "));
      await form.getByRole("textbox").fill(`${n} notu`);
      await form.getByRole("button", { name: t.send, exact: true }).click(); await p.getByText(t.thanks).waitFor();
      check(`${n}: neden API'ye gitti`, p.sent.some(([u, b]) => u === "/feedback" && b.user_reason === "eski" && b.rating === "down"), JSON.stringify(p.sent.at(-1)));
      const next = p.locator("section", { has: p.getByRole("heading", { name: t.next }) }).getByRole("button").first(), text = await next.innerText();
      await next.click(); await S(2500);
      check(`${n}: hazır soru gönderildi`, p.sent.filter(([u]) => u === "/chat/stream").at(-1)[1].query === text);
      check(`${n}: öneriler yalnız son yanıtta`, (await p.getByRole("heading", { name: t.next }).count()) <= 1);
      await ask(p, t.none, en); await p.getByRole("region", { name: t.unit }).waitFor(); await S(900);
      await p.getByRole("region", { name: t.unit }).scrollIntoViewIfNeeded(); await shot(p, `${n}-4-bulunamadi`);
      check(`${n}: bulunamayınca yakın sorular`, await p.getByRole("heading", { name: t.near }).isVisible());
      check(`${n}: telefon ve e-posta bağlantı`, (await p.locator('a[href="tel:+903805421036"]').count()) === 1 && (await p.locator('a[href="mailto:mf@duzce.edu.tr"]').count()) === 1);
      const c3 = await contrast(p); check(`${n}: iletişim kartında kontrast ≥ 4.5`, c3[0] >= 4.5, c3.join(" "));
      const low2 = await small(p); check(`${n}: iletişim kartında dokunma alanları`, !low2.length, low2.join(" | "));
      check(`${n}: yana taşma yok`, await overflow(p));
      check(`${n}: konsol temiz`, !p.errs.length, JSON.stringify(p.errs));
      await p.context().close();
    }));
  }

const old = [{ id: "e", title: "Eski soru?", updatedAt: Date.now() - 864e5, messages: [
  { id: "u1", role: "user", text: "Eski soru?", createdAt: 1 },
  { id: "a1", role: "assistant", text: "25 iş günü. [Kaynak 1]", sources: [{ title: "Bilgisayar Mühendisliği - Staj", url: "https://bm.mf.duzce.edu.tr/sayfa/4a82/staj", number: 1 }], kind: "answer", createdAt: 1, language: "tr", program: "bilgisayar_muhendisligi", status: "done" },
  { id: "u2", role: "user", text: "Bulunamayan?", createdAt: 1 },
  { id: "a2", role: "assistant", text: "Bilgiye ulaşılamadı.", sources: [], kind: "noSource", createdAt: 1, language: "tr", program: "bilgisayar_muhendisligi", status: "done" }] }];
jobs.push(() => guard("eski sohbet", async () => {
  const p = await page({ store: { "asistan.sohbetler": JSON.stringify(old) } });
  await p.getByRole("button", { name: "Eski soru?", exact: true }).first().click(); await S(900); await shot(p, "eski-sohbet");
  check("eski sohbet: kaynak bağlantısı ve eski açıklama duruyor", (await p.getByRole("link", { name: /Bilgisayar Mühendisliği - Staj/ }).isVisible()) && (await p.getByText("Kaynak bulunamadı").isVisible()));
  check("eski sohbet: konsol temiz", !p.errs.length, JSON.stringify(p.errs)); await p.context().close();
}));
for (const [n, vp, dark] of [["masaustu", DESK, true], ["mobil", MOB, false]]) jobs.push(() => guard(`madde ${n}`, async () => {
  const p = await page({ vp, dark }); await ask(p, "Yaz okulunda en fazla kaç AKTS ders alabilirim?"); await p.getByRole("heading", { name: "Kaynaklar" }).waitFor(); await S(800);
  const card = p.locator("button[data-numbers]", { hasText: /Madde \d+/ }).first(); await card.click(); await S(500); await card.scrollIntoViewIfNeeded(); await shot(p, `madde-${n}`);
  check(`madde ${n}: açılan kartta madde ve cümle var`, await p.locator("figure:visible", { hasText: /Madde \d+/ }).first().isVisible()); await p.context().close();
}));
jobs.push(() => guard("selam ve kriz", async () => {
  const p = await page();
  for (const q of ["merhaba", "yaşamak istemiyorum"]) {
    await ask(p, q); await S(2000);
    check(`"${q}": öneri ve iletişim kartı yok`, !(await p.getByText("Bunları da sorabilirsiniz").count()) && !(await p.locator('a[href^="tel:+90380"]').count()));
  }
  await p.context().close();
}));
jobs.push(() => guard("hareketi azalt", async () => {
  const p = await page({ reduced: true }); await ask(p, T.tr.q); await p.getByRole("heading", { name: "Kaynaklar" }).waitFor(); await S(800);
  await p.locator("button[data-numbers]").first().click(); await S(30);
  check("hareketi azalt: kart animasyonsuz açılıyor", (await p.evaluate(() => document.getAnimations().filter((a) => a.playState === "running" && a.effect.getComputedTiming().duration > 20).length)) === 0);
  await p.context().close();
}));

const run = async () => { while (jobs.length) await jobs.shift()(); };
await Promise.all([run(), run(), run()]);
// En sonda: yukarıda gönderilen geri bildirimler panelde görünmeli.
await guard("panel", async () => {
  for (const [n, vp, dark] of [["masaustu", DESK, false], ["mobil", MOB, true]]) {
    const p = await page({ vp, dark }); await p.goto(URL + "#/yonetim"); await p.reload(); await S(700);
    await p.getByLabel("Yönetici şifresi").fill("ekran-testi-12"); await p.keyboard.press("Enter");
    await p.getByRole("tab", { name: "Geri bildirimler" }).or(p.getByRole("button", { name: "Geri bildirimler" })).first().click(); await S(900);
    check(`panel ${n}: öğrencinin nedeni görünüyor`, (await p.getByText(/^Kullanıcının nedeni: Eski bilgi$/).count()) >= 6);
    await shot(p, `panel-${n}`);
    await p.getByLabel("Kullanıcının nedeni").selectOption({ label: "Yanlış" }); await S(700);
    check(`panel ${n}: nedene göre süzüyor`, (await p.getByText(/Kullanıcının nedeni: /).count()) === 0);
    check(`panel ${n}: taşma yok, konsol temiz`, (await overflow(p)) && !p.errs.length, JSON.stringify(p.errs)); await p.context().close();
  }
});
console.log(bad ? `${bad} KALDI` : "HEPSI GECTI");
await browser.close();
process.exit(bad ? 1 : 0);
