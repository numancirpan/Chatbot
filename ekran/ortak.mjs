import { createRequire } from "node:module";
const { chromium } = createRequire("/tmp/pw/")("playwright");
export const URL = "http://localhost:4174/";
export const S = (ms) => new Promise((r) => setTimeout(r, ms));
const browser = await chromium.launch();
export const close = () => browser.close();
export const DESK = { width: 1280, height: 800 };
export const MOB = { width: 380, height: 760 };
export async function page({ vp = DESK, lang = "tr-TR", dark, reduced, store } = {}) {
  const touch = vp.width < 700;
  const c = await browser.newContext({ viewport: vp, locale: lang, colorScheme: dark ? "dark" : "light", reducedMotion: reduced ? "reduce" : "no-preference", hasTouch: touch, isMobile: touch });
  if (store) await c.addInitScript((s) => { for (const [k, v] of Object.entries(s)) if (!localStorage.getItem(k)) localStorage.setItem(k, v); }, store);
  const p = await c.newPage();
  p.errs = [];
  p.on("pageerror", (e) => p.errs.push("PAGEERROR " + e.message));
  p.on("console", (m) => ["error", "warning"].includes(m.type()) && p.errs.push(m.type() + " " + m.text()));
  return p;
}
export const shot = (p, n) => p.screenshot({ path: `ekran/sonuc/${n}.png` });
let bad = 0;
export const check = (name, ok, extra = "") => { if (!ok) bad++; console.log(ok ? "GECTI " : "KALDI ", name, extra); };
export const failures = () => bad;
