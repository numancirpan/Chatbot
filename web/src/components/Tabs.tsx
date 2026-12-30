import { MegaphoneIcon, MessageCircleQuestionIcon } from "lucide-react";
import type { KeyboardEvent } from "react";
import { useI18n } from "@/i18n";
import { cn } from "@/lib/utils";

export type View = "chat" | "announcements";

const TABS = [
  { view: "chat", label: "tab.chat", Icon: MessageCircleQuestionIcon },
  { view: "announcements", label: "tab.announcements", Icon: MegaphoneIcon },
] as const;

export const tabId = (view: View) => `sekme-${view}`;
export const panelId = (view: View) => `panel-${view}`;

/** Üst çubuğun altındaki iki sekme: soru sormak ve seçili bölümün duyuruları. */
export function Tabs({ view, onChange }: { view: View; onChange: (view: View) => void }) {
  const { t } = useI18n();
  // Sekmeler arasında ok tuşlarıyla geçilir; Tab tuşu doğrudan içeriğe iner.
  const move = (event: KeyboardEvent) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    const next = view === "chat" ? "announcements" : "chat";
    onChange(next);
    document.getElementById(tabId(next))?.focus();
  };

  return (
    <div role="tablist" aria-label={t("tab.label")} onKeyDown={move} className="on-hero relative z-20 flex shrink-0 gap-1 bg-hero px-2 md:px-3">
      {TABS.map(({ view: value, label, Icon }) => {
        const selected = value === view;
        return (
          <button
            key={value}
            type="button"
            role="tab"
            id={tabId(value)}
            aria-selected={selected}
            aria-controls={panelId(value)}
            tabIndex={selected ? 0 : -1}
            onClick={() => onChange(value)}
            className={cn(
              "flex min-h-11 items-center gap-2 border-b-3 px-3 text-[0.9375rem] font-semibold transition-colors",
              selected ? "border-hero-accent text-hero-foreground" : "border-transparent text-hero-muted hover:text-hero-foreground",
            )}
          >
            <Icon className="size-4.5" aria-hidden />
            {t(label)}
          </button>
        );
      })}
    </div>
  );
}
