import { site } from "@/config/site";
import { useI18n } from "@/i18n";
import { cn } from "@/lib/utils";

/** Ayar dosyasında logo yoksa kesik çizgili bir yer tutucu gösterir. */
export function Logo({ className }: { className?: string }) {
  const { t, pick } = useI18n();
  if (site.logoUrl)
    return <img src={site.logoUrl} alt={pick(site.university)} className={cn("size-9 shrink-0 object-contain", className)} />;
  return (
    <div
      role="img"
      aria-label={t("logo.placeholder")}
      className={cn(
        "grid size-9 shrink-0 place-items-center rounded-lg border-[1.5px] border-dashed border-current text-[0.6875rem] font-semibold",
        className,
      )}
    >
      Logo
    </div>
  );
}
