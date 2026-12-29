import { page, shot, S, URL, MOB, DESK, check, close } from "./ortak.mjs";
for (const [n, o] of [["m-acik", {}], ["t-acik", { vp: MOB }]]) {
  const p = await page(o);
  await p.goto(URL); await S(1500); await shot(p, `${n}-ana`);
  await p.fill("#soru", "Zorunlu staj kaç"); await S(400); await shot(p, `${n}-yaz`);
  await p.fill("#soru", "Zorunlu staj kaç iş günü?"); await p.keyboard.press("Enter");
  for (let i = 0; i < 6; i++) { await S(i ? 20 : 100); await shot(p, `${n}-g${i}`); }
  await S(900); await shot(p, `${n}-ara`);
  await S(3500); await shot(p, `${n}-cevap`);
  console.log(n, JSON.stringify(p.errs));
  await p.context().close();
}
await close();
