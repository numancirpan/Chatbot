/** Kullanıcı "hareketi azalt" dediyse ya da tarayıcı desteklemiyorsa geçişler oynatılmaz, ekran doğrudan değişir. */
export const canAnimate = () =>
  typeof Element.prototype.animate === "function" && !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
