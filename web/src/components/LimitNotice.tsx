import { ClockIcon } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { useI18n } from "@/i18n";
import { remaining, type QuestionLimit } from "@/lib/question-limit";

const TITLES = { minute: "limit.minute", day: "limit.day", network: "limit.network" } as const;
const TIMES = { seconds: "limit.seconds", minutes: "limit.minutes", hours: "limit.hours" } as const;

/** Soru sınırına takılan öğrencinin gördüğü kutu: neden ve kalan süre. Süre bitince yeniden dene düğmesi (children) gelir. */
export function LimitNotice({ limit, children }: { limit: QuestionLimit; children: ReactNode }) {
  const { t } = useI18n();
  const [now, setNow] = useState(Date.now);
  const left = limit.until - now;
  const waiting = left > 0;

  useEffect(() => {
    if (!waiting) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [waiting]);

  const { unit, n, minutes } = remaining(left);
  return (
    <div className="flex gap-2.5 rounded-xl border bg-card px-4 py-3">
      <ClockIcon className="mt-0.5 size-5 shrink-0 text-muted-foreground" aria-hidden />
      <div>
        {/* Yalnız başlık duyurulur; her saniye değişen süre ekran okuyucuyu susturmazdı. */}
        <p role="alert" className="font-semibold">
          {t(TITLES[limit.reason])}
        </p>
        <p className="text-muted-foreground">
          {waiting ? t("limit.wait", { time: t(TIMES[unit], { n, minutes }) }) : t("limit.over")}
        </p>
        {waiting ? null : children}
      </div>
    </div>
  );
}
