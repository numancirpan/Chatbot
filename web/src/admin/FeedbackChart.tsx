import { useId, useState } from "react";
import { axisMax, lastDays, total, type Day } from "@/admin/daily";
import { useI18n } from "@/i18n";
import { cn } from "@/lib/utils";

const HEIGHT = 168;
const ZERO = HEIGHT / 2;
const REACH = ZERO - 10; // en uzun sütun; üstte ve altta eksen yazısına yer kalır

/**
 * Son 30 gün: beğeni sıfır çizgisinin üstünde, beğenmeme altında. Yön de anlam taşıdığı için grafik
 * yalnız renge dayanmaz. Kütüphane yok; SVG genişliği yüzdeyle, yüksekliği pikselle çizilir, böylece
 * telefonda sütunlar daralır ama yazılar ve köşeler bozulmaz.
 */
export function FeedbackChart({ daily }: { daily: Day[] }) {
  const { t, language } = useI18n();
  const id = useId();
  const [active, setActive] = useState<number | null>(null);
  const days = lastDays(daily);
  const sum = total(days);
  const max = axisMax(days);
  // Gün metni UTC gün başıdır; yerel saate çevrilirse batıdaki tarayıcıda bir gün kayar.
  const date = (day: string) => new Date(day).toLocaleDateString(language, { day: "numeric", month: "short", timeZone: "UTC" });
  const shown = active === null ? null : days[active];
  const slot = 100 / days.length;
  const bar = (value: number) => (value ? Math.max(3, (value / max) * REACH) : 0);

  return (
    <figure aria-labelledby={id} className="rounded-xl border bg-card px-4 py-3">
      <figcaption className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <span id={id} className="text-sm text-muted-foreground">
          {t("admin.month")}
          {shown ? `, ${date(shown.day)}` : ""}
        </span>
        <span className="font-semibold">{t("admin.monthValue", shown ?? sum)}</span>
      </figcaption>
      {sum.up + sum.down === 0 ? (
        <p className="py-6 text-muted-foreground">{t("admin.monthEmpty")}</p>
      ) : (
        <>
          <div className="mt-3 flex gap-2">
            <div aria-hidden className="relative w-6 shrink-0 text-right text-[0.8125rem] leading-none text-muted-foreground tabular-nums">
              <span className="absolute top-1 right-0">{max}</span>
              <span className="absolute top-1/2 right-0 -translate-y-1/2">0</span>
              <span className="absolute right-0 bottom-1">{max}</span>
            </div>
            <svg
              width="100%"
              height={HEIGHT}
              role="img"
              aria-label={`${t("admin.month")}: ${t("admin.monthValue", sum)}`}
              onPointerLeave={() => setActive(null)}
              className="min-w-0 flex-1"
            >
              {[ZERO - REACH, ZERO + REACH].map((y) => (
                <line key={y} x1="0" x2="100%" y1={y} y2={y} className="stroke-border" />
              ))}
              {days.map((day, index) => {
                const x = `${index * slot + slot * 0.15}%`;
                const width = `${slot * 0.7}%`;
                return (
                  <g key={day.day} data-day={day.day} onPointerEnter={() => setActive(index)} onPointerDown={() => setActive(index)}>
                    {/* Dokunma alanı sütunun kendisi değil, günün bütün şerididir. */}
                    <rect
                      x={`${index * slot}%`}
                      width={`${slot}%`}
                      height={HEIGHT}
                      className={active === index ? "fill-user-bubble" : "fill-transparent"}
                    />
                    {day.up ? <Bar x={x} width={width} y={ZERO - bar(day.up)} height={bar(day.up)} className="fill-link" /> : null}
                    {day.down ? <Bar x={x} width={width} y={ZERO} height={bar(day.down)} className="fill-destructive" /> : null}
                  </g>
                );
              })}
              <line x1="0" x2="100%" y1={ZERO} y2={ZERO} className="stroke-muted-foreground" />
            </svg>
          </div>
          <div aria-hidden className="flex justify-between pl-8 text-[0.8125rem] text-muted-foreground">
            <span>{date(days[0]!.day)}</span>
            <span>{date(days.at(-1)!.day)}</span>
          </div>
          <p aria-hidden className="mt-2 flex flex-wrap gap-x-5 text-sm">
            <Key className="bg-link">{t("admin.up")}</Key>
            <Key className="bg-destructive">{t("admin.down")}</Key>
          </p>
          <details>
            <summary className="flex min-h-11 cursor-pointer items-center text-link underline underline-offset-4">
              {t("admin.showTable")}
            </summary>
            <table className="w-full max-w-md text-left tabular-nums">
              <thead className="text-sm text-muted-foreground">
                <tr>
                  <th className="py-1 font-semibold">{t("admin.day")}</th>
                  <th className="py-1 font-semibold">{t("admin.up")}</th>
                  <th className="py-1 font-semibold">{t("admin.down")}</th>
                </tr>
              </thead>
              <tbody className="divide-y">
                {days
                  .filter((day) => day.up + day.down > 0)
                  .reverse()
                  .map((day) => (
                    <tr key={day.day}>
                      <th scope="row" className="py-1.5 font-normal">
                        {date(day.day)}
                      </th>
                      <td>{day.up}</td>
                      <td>{day.down}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </details>
        </>
      )}
    </figure>
  );
}

/** Dış ucu yuvarlak, sıfır çizgisine değen ucu düz sütun: dikdörtgen çizginin 3 px ötesine uzar, iç svg o parçayı kırpar. */
function Bar({ x, width, y, height, className }: { x: string; width: string; y: number; height: number; className: string }) {
  return (
    <svg x={x} width={width} y={y} height={height} className={cn("pointer-events-none overflow-hidden", className)}>
      <rect width="100%" y={y >= ZERO ? -3 : 0} height={height + 3} rx={3} />
    </svg>
  );
}

function Key({ className, children }: { className: string; children: string }) {
  return (
    <span className="inline-flex items-center gap-2">
      <span className={cn("size-3 rounded-[3px]", className)} />
      {children}
    </span>
  );
}
