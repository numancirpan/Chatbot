import type { Reason } from "@/admin/api";
import type { StringKey } from "@/i18n/strings";

/** Botun neden yetersiz kaldığı; her biri başka bir düzeltme ister (belge ekle, aramayı ya da yönergeyi düzelt). */
export const REASON_LABELS: Record<Reason, StringKey> = {
  "": "reason.none",
  belge_yok: "reason.noDocument",
  arama_bulamadi: "reason.search",
  model_kacindi: "reason.model",
  cevap_yanlis: "reason.wrong",
  kapsam_disi: "reason.outOfScope",
};
export const REASONS = Object.keys(REASON_LABELS) as Reason[];
