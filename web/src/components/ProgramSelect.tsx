import { ChevronDownIcon } from "lucide-react";
import { openPrograms, site, type Program } from "@/config/site";
import { useI18n } from "@/i18n";
import { useProgram } from "@/lib/program";
import { cn } from "@/lib/utils";

/**
 * Üst çubuktaki bölüm seçimi. Görünen yazının üstünde saydam, gerçek bir <select> durur: telefonda
 * cihazın kendi seçim listesi açılır, klavye ve ekran okuyucu ek kod istemeden çalışır, dokunma
 * alanı da üniversite adıyla birlikte bütün bloktur.
 */
export function ProgramSelect({ panelOpen }: { panelOpen: boolean }) {
  const { t, pick } = useI18n();
  const { program, setProgram } = useProgram();
  const current = openPrograms.find((item) => item.value === program);
  const option = ({ value, label }: Program) => (
    <option key={value} value={value} className="bg-background text-foreground">
      {pick(label)}
    </option>
  );

  return (
    <div className="relative flex min-h-11 w-fit max-w-full min-w-0 flex-col justify-center rounded-xl leading-tight has-focus-visible:ring-3 has-focus-visible:ring-ring px-1.5">
      {/* Masaüstünde ad yan panelde yazar; panel gizliyse burada. */}
      <p className={cn("truncate font-heading text-base font-bold", panelOpen && "md:hidden")}>{pick(site.university)}</p>
      <p
        aria-hidden
        className={cn(
          "flex min-w-0 items-center gap-1 text-[0.8125rem] text-hero-muted",
          panelOpen && "md:text-base md:font-semibold md:text-hero-foreground",
        )}
      >
        <span className="truncate">{current ? pick(current.label) : null}</span>
        <ChevronDownIcon className="size-4 shrink-0" />
      </p>
      <select
        value={program}
        onChange={(change) => setProgram(change.target.value)}
        aria-label={t("program.label")}
        className="absolute inset-0 w-full cursor-pointer appearance-none text-base opacity-0"
      >
        {Object.entries(site.faculties).map(([faculty, name]) => (
          <optgroup key={faculty} label={pick(name)} className="bg-background text-foreground">
            {openPrograms.filter((item) => item.faculty === faculty).map(option)}
          </optgroup>
        ))}
        {openPrograms.filter((item) => !item.faculty).map(option)}
      </select>
    </div>
  );
}
