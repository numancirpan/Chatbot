import { page, shot, S, URL, MOB, DESK, check, close, failures } from "./ortak.mjs";
const now = Date.now(), P = "Raporunuzu zamanında yükleyin; her sayfada imza ve kaşe bulunmalı. ";
const src = [{ title: "Bilgisayar Mühendisliği - Staj", url: "https://bm.mf.duzce.edu.tr/sayfa/4a82/staj", number: 1 }];
const pair = (i, n) => [{ id: `u${i}`, role: "user", text: `${i}. soru: staj raporu nasıl hazırlanır?`, createdAt: now - 9e5 }, { id: `a${i}`, role: "assistant", text: P.repeat(n) + "[Kaynak 1]", sources: src, kind: "answer", createdAt: now - 9e5, language: "tr", program: "bilgisayar_muhendisligi", status: "done" }];
const store = { "asistan.sohbetler": JSON.stringify([{ id: "s", title: "Staj raporu", updatedAt: now - 9e5, messages: [...pair(1, 12), ...pair(2, 12)] }]) };
const ESKI = "http://localhost:4175/";
const arrow = (p) => p.getByRole("button", { name: "En alta in" });
// Düğmenin ortasına basılınca gerçekten o düğme mi basılıyor, yoksa üstünde başka bir şey mi var?
const free = (l) => l.evaluate((e) => { const r = e.getBoundingClientRect(); return [0.15, 0.5, 0.85].every((k) => { const t = document.elementFromPoint(r.left + r.width * k, r.top + r.height / 2); return t === e || e.contains(t); }); });
// Yazı kutusu yerinde mi: sayfa yukarı itilirse kutu ortada ya da ekran dışında kalır.
const inPlace = (p) => p.evaluate(() => { const r = document.querySelector("[data-composer]").getBoundingClientRect(); return innerHeight - r.bottom > 20 && innerHeight - r.bottom < 90 && ["main", "main > div", "#root > div", "html"].every((q) => document.querySelector(q).scrollTop === 0); });
const open = async (o, url) => {
  const p = await page({ ...o, store }); await p.goto(url); await S(1200);
  if (o.vp === MOB) { await p.getByRole("button", { name: "Sohbet geçmişi" }).click(); await S(400); }
  await p.getByRole("button", { name: "Staj raporu", exact: true }).last().click(); await S(1200); return p;
};
const jobs = [];
for (const [v, vp] of [["mobil", MOB], ["masaustu", DESK]]) for (const [t, dark] of [["acik", false], ["koyu", true]]) for (const [h, url] of [["once", ESKI], ["sonra", URL]]) jobs.push(async () => {
  const n = `ok-${v}-${t}-${h}`, p = await open({ vp, dark }, url);
  try {
    const down = p.getByRole("button", { name: "Beğenmedim" }).last();
    await down.click(); await S(700); await shot(p, n);
    const cancel = p.getByRole("button", { name: "Vazgeç" }), send = p.locator("form").getByRole("button", { name: "Gönder" }).first();
    const ok = (await free(cancel)) && (await free(send)), inView = await send.evaluate((e) => { const r = e.getBoundingClientRect(); return r.bottom <= document.querySelector("[data-composer]").getBoundingClientRect().top; });
    if (h === "once") { console.log("ESKI  ", n, "düğmeler açıkta:", ok, "form tam görünür:", inView, "sayfa yerinde:", await inPlace(p)); return; }
    check(`${n}: Vazgeç ve Gönder basılabilir`, ok); check(`${n}: form düğmeleriyle görünür`, inView); check(`${n}: sayfa yukarı itilmiyor`, await inPlace(p)); check(`${n}: ok gizli`, !(await arrow(p).isVisible()));
    await cancel.click(); await S(400);
    const view = p.locator("[data-log] .overflow-y-auto");
    await view.evaluate((e) => e.scrollTo(0, 0)); await S(600);
    check(`${n}: form kapalıyken yukarıda ok çıkıyor`, await arrow(p).isVisible());
    if (v === "mobil") await shot(p, `${n}-form-kapali`);
    await arrow(p).click(); await S(1500);
    check(`${n}: ok en alta indiriyor ve kayboluyor`, (await view.evaluate((e) => e.scrollHeight - e.scrollTop - e.clientHeight)) < 4 && !(await arrow(p).isVisible()));
    // Üstteki yanıtın formu: sayfa en alttan yukarıdayken de düğmeler açıkta olmalı.
    await p.getByRole("button", { name: "Beğenmedim" }).first().scrollIntoViewIfNeeded(); await p.getByRole("button", { name: "Beğenmedim" }).first().click(); await S(600);
    check(`${n}: önceki yanıtın formunda da düğmeler açıkta`, (await free(cancel)) && (await free(send))); 
    check(`${n}: önceki yanıtta sayfa yerinde`, await inPlace(p));
    if (v === "mobil") await shot(p, `${n}-onceki-yanit`);
    await p.getByText("Yanlış", { exact: true }).click(); await send.click(); await p.getByText(/geri bildiriminiz kaydedildi/).waitFor({ timeout: 4000 });
    await S(300); check(`${n}: gönderince ok geri geliyor`, await arrow(p).isVisible());
    check(`${n}: sonda sayfa yerinde`, await inPlace(p));
    check(`${n}: konsol temiz`, !p.errs.length, JSON.stringify(p.errs));
  } catch (e) { check(n + " (test kırıldı)", false, String(e).split("\n")[0]); await shot(p, n + "-kirik"); }
  await p.context().close();
});
const run = async () => { while (jobs.length) await jobs.shift()(); };
await Promise.all([run(), run(), run(), run()]);
console.log(failures() ? `${failures()} KALDI` : "HEPSI GECTI"); await close();
