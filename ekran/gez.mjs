// Gecici: Duyurular sekmesinin goruntuleri ve olculeri. Yalniz yerel derlemeyi acar; veri 30 Aralik taramasindan.
import { mkdirSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
const { chromium } = createRequire("/tmp/pw/")("playwright-core");
const DATA = JSON.parse(readFileSync("ekran/veri.json")), OUT = process.argv[2];
mkdirSync(OUT, { recursive: true });
const browser = await chromium.launch({ channel: "chrome" });
let bad = 0;
const check = (name, ok, extra = "") => { if (!ok) bad++; console.log(ok ? "GECTI" : "KALDI", name, ok ? "" : extra); };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
async function open({ width, height, dark, lang = "tr-TR", program = "insaat_muhendisligi", answer }) {
  const phone = width < 700;
  const c = await browser.newContext({ viewport: { width, height }, locale: lang, colorScheme: dark ? "dark" : "light", isMobile: phone, hasTouch: phone });
  await c.addInitScript((p) => localStorage.setItem("asistan.bolum", p), program);
  const p = await c.newPage();
  p.errs = [];
  p.on("pageerror", (e) => p.errs.push(e.message));
  p.on("console", (m) => m.type() === "error" && !answer && p.errs.push(m.text()));
  await p.route("**/api/**", (r) => {
    const u = new URL(r.request().url());
    if (!u.pathname.endsWith("/announcements")) return r.fulfill({ json: {} });
    if (answer === "hata") return r.fulfill({ status: 502, body: "" });
    if (answer === "bekle") return;
    return r.fulfill({ json: answer ?? DATA[u.searchParams.get("program")] });
  });
  await p.goto("http://localhost:4174/"); await wait(900);
  return p;
}
const news = (p) => p.getByRole("tab").nth(1).click();
const measure = (p) => p.evaluate(() => {
  const ctx = Object.assign(document.createElement("canvas"), { width: 1, height: 1 }).getContext("2d", { willReadFrequently: true });
  const rgb = (c) => { ctx.clearRect(0, 0, 1, 1); ctx.fillStyle = c; ctx.fillRect(0, 0, 1, 1); return [...ctx.getImageData(0, 0, 1, 1).data]; };
  const lum = (c) => { const [r, g, b] = c.map((v) => (v /= 255) <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
  const under = (e) => { for (; e; e = e.parentElement) { const c = rgb(getComputedStyle(e).backgroundColor); if (c[3] > 250) return c.slice(0, 3); } return [255, 255, 255]; };
  let worst = [99, ""];
  for (const e of document.querySelectorAll("[role=tablist] *, #panel-announcements *")) {
    if (!e.offsetParent || e.closest(".sr-only") || ![...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())) continue;
    const a = lum(rgb(getComputedStyle(e).color).slice(0, 3)), b = lum(under(e)), r = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
    if (r < worst[0]) worst = [r, e.textContent.slice(0, 40)];
  }
  const low = [...document.querySelectorAll("[role=tab], #panel-announcements button, #panel-announcements a:not(h3 a)")].filter((e) => e.offsetParent && e.getBoundingClientRect().height < 43.5).map((e) => e.textContent.slice(0, 30));
  return { tall: document.documentElement.scrollHeight <= innerHeight + 1, heights: [document.documentElement.scrollHeight, innerHeight], wide: document.documentElement.scrollWidth <= innerWidth, worst, low };
});
const PHONE = { width: 375, height: 800 }, DESK = { width: 1280, height: 900 };
for (const [name, size] of [["telefon", PHONE], ["masaustu", DESK]]) {
  for (const dark of [false, true]) {
    const n = `${name}-${dark ? "koyu" : "acik"}`, p = await open({ ...size, dark, lang: dark && name === "telefon" ? "en-US" : "tr-TR" });
    if (!dark) await p.screenshot({ path: `${OUT}/${n}-soru.png` });
    await news(p); await p.locator("#panel-announcements h3").first().waitFor(); await wait(300);
    await p.screenshot({ path: `${OUT}/${n}.png` });
    const m = await measure(p);
    check(`${n}: tek kaydirma cubugu`, m.tall, m.heights.join('/')); check(`${n}: yana tasma yok`, m.wide); check(`${n}: kontrast >= 4.5`, m.worst[0] >= 4.5, m.worst.join(" ")); check(`${n}: dokunma >= 44`, !m.low.length, m.low.join("|"));
    if (!dark) { // duzeltme kaldirilinca kusur geri geliyor mu (olcum gercekten kusuru goruyor mu)
      await p.locator("#panel-announcements").evaluate((e) => (e.style.position = "static")); const old = await measure(p);
      console.log(`BILGI ${n}: duzeltmesiz sayfa/pencere yuksekligi ${old.heights.join("/")}`);
      await p.locator("#panel-announcements").evaluate((e) => (e.style.position = ""));
    }
    await p.locator("#panel-announcements").evaluate((e) => e.scrollTo(0, e.scrollHeight)); await wait(200);
    if (!dark) await p.screenshot({ path: `${OUT}/${n}-son.png` });
    check(`${n}: konsol temiz`, !p.errs.length, JSON.stringify(p.errs));
    await p.context().close();
  }
}
for (const [n, options] of [
  ["hal-yok", { program: "orman_muhendisligi" }], ["hal-bolumsuz", { program: "" }], ["hal-hata", { answer: "hata" }], ["hal-yukleniyor", { answer: "bekle" }],
  ["hal-eski", { answer: { ...DATA.makine_muhendisligi, durum: "eski", son_tarama: "2026-12-28T03:20:00+00:00" } }],
]) {
  const p = await open({ ...PHONE, ...options }); await news(p); await wait(500);
  await p.screenshot({ path: `${OUT}/${n}.png` }); const m = await measure(p);
  check(`${n}: tasma ve kontrast`, m.wide && m.worst[0] >= 4.5, m.worst.join(" ")); await p.context().close();
}
console.log(bad ? `${bad} KALDI` : "HEPSI GECTI");
await browser.close();
process.exit(bad ? 1 : 0);
