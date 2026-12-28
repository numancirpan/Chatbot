import type { QuestionStatus } from "@/admin/api";
import type { StringKey } from "@/i18n/strings";

/** Sunucudaki durum değerlerinin paneldeki adları (core/chatbot.py last_status ve api.py "hata"). */
export const STATUS_LABELS: Record<QuestionStatus, StringKey> = {
  yanit: "status.answer",
  kaynak_yok: "status.noSource",
  bolum_gerekli: "status.clarify",
  kota: "status.quota",
  kesinti: "status.busy",
  hata: "status.error",
  sohbet: "status.plain",
};
