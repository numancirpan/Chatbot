import { BuildingIcon } from "@/components/Building";
import { site } from "@/config/site";
import { useI18n } from "@/i18n";
import { cn } from "@/lib/utils";

/** Ayar dosyasında logo yoksa karşılama ekranındaki bina simge olur. */
export function Logo({ className }: { className?: string }) {
  const { pick } = useI18n();
  if (!site.logoUrl) return <BuildingIcon className={className} />;
  return <img src={site.logoUrl} alt={pick(site.university)} className={cn("size-9.5 shrink-0 object-contain", className)} />;
}
