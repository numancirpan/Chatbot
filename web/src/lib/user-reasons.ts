import type { StringKey } from "@/i18n/strings";
import type { UserReason } from "@/lib/api";

/** Öğrencinin "beğenmedim" derken seçtiği nedenler; sohbette ve yönetim panelinde aynı adla görünür. */
export const USER_REASONS: [Exclude<UserReason, "">, StringKey][] = [
  ["yanlis", "why.wrong"],
  ["eksik", "why.incomplete"],
  ["eski", "why.outdated"],
];
