import { ArrowLeftIcon } from "lucide-react";
import { Button, buttonVariants } from "@/components/ui/button";
import { IS_DRAFT, OPEN_DETAILS, PRIVACY_SECTIONS } from "@/config/privacy";
import { site } from "@/config/site";
import { useI18n } from "@/i18n";

/** Gizlilik ve KVKK metni (#/gizlilik). Metnin kendisi config/privacy.ts dosyasında. */
export default function PrivacyPage() {
  const { t, pick, language, setLanguage } = useI18n();
  return (
    <div className="h-dvh overflow-y-auto">
      <header className="border-b">
        <div className="mx-auto flex max-w-3xl items-center gap-2 px-4 py-2">
          <a href="#/" className={buttonVariants({ variant: "ghost", size: "icon" })} aria-label={t("privacy.back")} title={t("privacy.back")}>
            <ArrowLeftIcon />
          </a>
          <div className="min-w-0 flex-1 leading-tight">
            <h1 className="font-bold">{t("privacy.title")}</h1>
            <p className="truncate text-sm text-muted-foreground">
              {pick(site.university)} · {pick(site.assistantName)}
            </p>
          </div>
          <Button variant="ghost" onClick={() => setLanguage(language === "tr" ? "en" : "tr")} aria-label={t("language.switch")}>
            {language === "tr" ? "EN" : "TR"}
          </Button>
        </div>
      </header>
      <main className="mx-auto max-w-3xl space-y-8 px-4 py-6">
        {IS_DRAFT ? (
          <div role="note" className="rounded-xl border border-notice-border bg-notice px-4 py-3 text-notice-foreground">
            <p className="font-semibold">{t("privacy.draft")}</p>
            <p>{t("privacy.draftBody")}</p>
          </div>
        ) : null}
        {PRIVACY_SECTIONS.map(({ title, body }) => (
          <section key={title.tr} className="space-y-3">
            <h2 className="text-lg font-bold">{pick(title)}</h2>
            {body.map((part) =>
              Array.isArray(part) ? (
                <ul key={part[0]!.tr} className="list-disc space-y-2 pl-5">
                  {part.map((item) => (
                    <li key={item.tr}>{pick(item)}</li>
                  ))}
                </ul>
              ) : (
                <p key={part.tr}>{pick(part)}</p>
              ),
            )}
          </section>
        ))}
        <section className="space-y-3">
          <h2 className="text-lg font-bold">{t("privacy.contact")}</h2>
          <dl className="grid gap-px overflow-hidden rounded-xl border bg-border sm:grid-cols-2">
            {OPEN_DETAILS.map(({ label, value }) => (
              <div key={label.tr} className="bg-card px-4 py-3">
                <dt className="text-sm text-muted-foreground">{pick(label)}</dt>
                <dd className={value ? "font-semibold break-words" : "font-semibold text-destructive"}>{value ? pick(value) : t("privacy.open")}</dd>
              </div>
            ))}
          </dl>
        </section>
      </main>
    </div>
  );
}
