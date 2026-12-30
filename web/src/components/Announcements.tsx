import { ExternalLinkIcon, PaperclipIcon } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { openPrograms } from "@/config/site";
import { useI18n } from "@/i18n";
import { fetchAnnouncements, isRecent, type Announcement, type AnnouncementPage } from "@/lib/announcements";
import { useProgram } from "@/lib/program";

const STEP = 10;
const SHOWN_ATTACHMENTS = 3;
// Sitelerde bağlantıların çoğunun adı yalnızca "TIKLAYINIZ."; tek başına bir şey anlatmaz, yerine genel ad yazılır.
const EMPTY_NAME = /^[( ]*(buraya |buradan )?(tıklayınız|tıklayın|ulaşabilirsiniz|link|bağlantı)?[).: ]*$/;
const CLICK_HERE = /\s+(için )?tıklayınız\.?$/;

type Load = { state: "loading" } | { state: "failed" } | { state: "ready"; page: AnnouncementPage };

/** Seçili bölümün duyuruları; bölüm değişince ya da yeniden denenince baştan yüklenir. */
function useAnnouncements(program: string): [Load, () => void] {
  const [load, setLoad] = useState<Load>({ state: "loading" });
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setLoad({ state: "loading" });
    fetchAnnouncements(program, controller.signal).then(
      (page) => setLoad({ state: "ready", page }),
      () => !controller.signal.aborted && setLoad({ state: "failed" }),
    );
    return () => controller.abort();
  }, [program, attempt]);
  return [load, () => setAttempt((count) => count + 1)];
}

function useDates() {
  const { language } = useI18n();
  const locale = language === "tr" ? "tr-TR" : "en-GB";
  return {
    /** "28 Aralık 2026". Gün UTC'de kurulur ki tarayıcının saat dilimi günü kaydırmasın. */
    day: (value: string) =>
      new Date(`${value}T00:00:00Z`).toLocaleDateString(locale, { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" }),
    moment: (value: string) =>
      new Date(value).toLocaleString(locale, { day: "numeric", month: "long", hour: "2-digit", minute: "2-digit", timeZone: "Europe/Istanbul" }),
  };
}

function OutLink({ href, children, className }: { href: string; children: ReactNode; className?: string }) {
  const { t } = useI18n();
  return (
    <a href={href} target="_blank" rel="noopener noreferrer" className={className}>
      {children}
      <span className="sr-only"> ({t("sources.newTab")})</span>
    </a>
  );
}

function Card({ item, own }: { item: Announcement; own: boolean }) {
  const { t } = useI18n();
  const { day } = useDates();
  return (
    <li className="rounded-2xl border bg-card p-4 md:p-5">
      <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm text-muted-foreground">
        {isRecent(item) ? (
          <span className="rounded-md bg-tag px-1.5 font-semibold text-tag-foreground">{t(item.updated ? "news.updated" : "news.new")}</span>
        ) : null}
        <time dateTime={item.published}>{day(item.published)}</time>
        {item.updated ? <span>{t("news.updatedOn", { date: day(item.updated) })}</span> : null}
        {own ? null : <span>{item.unit}</span>}
      </p>
      <h3 lang="tr" className="mt-1 text-[1.0625rem] leading-snug font-bold wrap-anywhere">
        <OutLink href={item.url} className="text-link hover:underline">
          {item.title}
          {"\u00a0"}
          <ExternalLinkIcon className="ml-0.5 inline size-4 align-[-0.125em]" aria-hidden />
        </OutLink>
      </h3>
      {item.text ? (
        <p lang="tr" className="mt-1.5 line-clamp-3 text-[0.9375rem] wrap-anywhere">
          {item.text}
        </p>
      ) : null}
      {item.attachments.length ? (
        <ul aria-label={t("news.attachments")} className="mt-1">
          {item.attachments.slice(0, SHOWN_ATTACHMENTS).map((file) => (
            <li key={file.url}>
              <OutLink href={file.url} className="flex min-h-11 items-center gap-2 text-[0.9375rem] text-link hover:underline">
                <PaperclipIcon className="size-4 shrink-0" aria-hidden />
                <span className="line-clamp-2 wrap-anywhere">
                  {EMPTY_NAME.test(file.name.toLocaleLowerCase("tr")) ? t("news.file") : file.name.replace(CLICK_HERE, "")}
                </span>
              </OutLink>
            </li>
          ))}
        </ul>
      ) : null}
    </li>
  );
}

function Skeleton() {
  const { t } = useI18n();
  return (
    <div role="status">
      <span className="sr-only">{t("news.loading")}</span>
      <div aria-hidden className="animate-pulse space-y-3">
        {[1, 2, 3].map((row) => (
          <div key={row} className="space-y-2.5 rounded-2xl border bg-card p-5">
            <div className="h-3.5 w-32 rounded bg-border" />
            <div className="h-4.5 w-4/5 rounded bg-border" />
            <div className="h-3.5 w-full rounded bg-border" />
          </div>
        ))}
      </div>
    </div>
  );
}

function Message({ title, body, children }: { title: string; body: string; children?: ReactNode }) {
  return (
    <div className="rounded-2xl border bg-card px-5 py-8 text-center">
      <p className="font-heading text-lg font-bold">{title}</p>
      <p className="mx-auto mt-1 max-w-[46ch] text-muted-foreground">{body}</p>
      {children ? <div className="mt-4 flex flex-wrap justify-center gap-2">{children}</div> : null}
    </div>
  );
}

function OfficialPages({ page }: { page: AnnouncementPage }) {
  const { t } = useI18n();
  return page.pages.map(({ name, url }) => (
    <Button key={url} asChild variant="outline" className="h-auto min-h-11 max-w-full py-2 whitespace-normal">
      <OutLink href={url}>{t("news.officialPage", { name })}</OutLink>
    </Button>
  ));
}

function List({ page, program }: { page: AnnouncementPage; program: string }) {
  const { t } = useI18n();
  const { moment } = useDates();
  const [shown, setShown] = useState(STEP);
  const own = page.pages[0]?.name;

  if (page.status === "none") {
    return <Message title={t(program ? "news.noneTitle" : "news.pickTitle")} body={t(program ? "news.noneBody" : "news.pickBody")} />;
  }
  if (!page.items.length) {
    const waiting = page.status === "pending";
    return (
      <Message title={t(waiting ? "news.pendingTitle" : "news.emptyTitle")} body={t(waiting ? "news.pendingBody" : "news.emptyBody")}>
        <OfficialPages page={page} />
      </Message>
    );
  }
  return (
    <>
      {page.status === "stale" && page.checkedAt ? (
        <p role="alert" className="mb-3 rounded-2xl border border-notice-border bg-notice px-4 py-3 text-[0.9375rem] text-notice-foreground">
          {t("news.stale", { date: moment(page.checkedAt) })}
        </p>
      ) : null}
      <ul className="space-y-3">
        {page.items.slice(0, shown).map((item) => (
          <Card key={item.id} item={item} own={item.unit === own} />
        ))}
      </ul>
      {page.items.length > shown ? (
        <Button variant="outline" className="mt-3 w-full" onClick={() => setShown(shown + STEP)}>
          {t("news.more", { n: page.items.length - shown })}
        </Button>
      ) : null}
      <div className="mt-6 flex flex-wrap gap-2">
        <OfficialPages page={page} />
      </div>
      {page.checkedAt ? <p className="mt-3 text-sm text-muted-foreground">{t("news.checked", { date: moment(page.checkedAt) })}</p> : null}
    </>
  );
}

/** Duyurular sekmesi: seçili bölümün ve fakültesinin duyuruları, güncellenen önce. */
export function Announcements() {
  const { t, pick } = useI18n();
  const { program } = useProgram();
  const [load, retry] = useAnnouncements(program);
  const label = openPrograms.find((item) => item.value === program && item.value)?.label;

  return (
    <div className="mx-auto w-full max-w-180 px-3.5 py-6 pb-[max(1.5rem,env(safe-area-inset-bottom))]">
      <h2 className="mb-4 px-1 text-2xl font-bold">{label ? t("news.title", { program: pick(label) }) : t("tab.announcements")}</h2>
      {load.state === "loading" ? <Skeleton /> : null}
      {load.state === "failed" ? (
        <div role="alert">
          <Message title={t("news.failedTitle")} body={t("news.failedBody")}>
            <Button onClick={retry}>{t("error.retry")}</Button>
          </Message>
        </div>
      ) : null}
      {load.state === "ready" ? <List key={program} page={load.page} program={program} /> : null}
    </div>
  );
}
