import { ChevronDownIcon, ExternalLinkIcon } from "lucide-react";
import { useId, useState } from "react";
import { useI18n } from "@/i18n";
import type { Source } from "@/lib/api";
import { cn } from "@/lib/utils";

export function SourceNumber({ number, className }: { number: number; className?: string }) {
  return (
    <span
      className={cn(
        "inline-grid h-5 min-w-5 place-items-center rounded-md bg-tag px-1 text-[0.8125rem] leading-none font-bold text-tag-foreground",
        className,
      )}
    >
      {number}
    </span>
  );
}

// Adres sunucudan gelir; yalnızca http(s) bağlantı olur, başka bir şey düz metin kalır.
function parse(url: string): URL | null {
  const parsed = URL.canParse(url) ? new URL(url) : null;
  return parsed && /^https?:$/.test(parsed.protocol) ? parsed : null;
}

const listId = (messageId: string) => `kaynaklar-${messageId}`;

/** Cevaptaki [n] etiketinden kaynağına gider. Alıntısı olan kaynak kapalıysa açılır. */
export function showSource(messageId: string, number: number): void {
  const row = document.getElementById(listId(messageId))?.querySelector<HTMLElement>(`[data-numbers~="${number}"]`);
  row?.focus();
  if (row?.getAttribute("aria-expanded") === "false") row.click();
}

/** Kaynağın cevapta geçen numaraları; aynı belgenin iki maddesine atıf yapıldıysa iki numara. */
const numbersOf = (source: Source) => [...new Set([source.number, ...(source.passages ?? []).map((passage) => passage.number)])];

/** Cevabın dayandığı belgeler. Belgedeki cümlesi bilinen kaynak açılır, ötekiler doğrudan belgeye gider. */
export function Sources({ messageId, sources }: { messageId: string; sources: Source[] }) {
  const { t } = useI18n();
  if (!sources.length) return null;
  return (
    <section>
      <h2 className="mb-1.5 font-sans text-sm font-semibold text-muted-foreground">{t("sources.title")}</h2>
      <ol id={listId(messageId)} className="divide-y rounded-xl border bg-card">
        {sources.map((source) => (
          <li key={`${source.number}-${source.url}`}>
            <SourceRow source={source} />
          </li>
        ))}
      </ol>
    </section>
  );
}

const ROW = "flex min-h-12 w-full items-center gap-3 rounded-xl px-3 py-2 text-left";

function SourceRow({ source }: { source: Source }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const panel = useId();
  const url = parse(source.url);
  const numbers = numbersOf(source);
  const quoted = (source.passages ?? []).filter((passage) => passage.quote);
  const articles = [...new Set((source.passages ?? []).flatMap((passage) => passage.article ?? []))];
  const place = [...articles.map((n) => t("sources.article", { n })), ...(url ? [url.hostname] : [])].join(" · ");
  const row = { "data-numbers": numbers.join(" ") };
  const content = (
    <>
      <span className="flex shrink-0 gap-1">
        {numbers.map((number) => (
          <SourceNumber key={number} number={number} />
        ))}
      </span>
      <span className="min-w-0 flex-1">
        <span className="block text-[0.9375rem] leading-snug font-semibold break-words">{source.title}</span>
        {place ? <span className="block truncate text-[0.8125rem] text-muted-foreground">{place}</span> : null}
      </span>
    </>
  );

  if (quoted.length) {
    return (
      <>
        <button
          type="button"
          {...row}
          aria-expanded={open}
          aria-controls={panel}
          onClick={() => setOpen(!open)}
          className={cn(ROW, "hover:bg-user-bubble/50")}
        >
          {content}
          <ChevronDownIcon className={cn("size-5 shrink-0 text-link transition-transform", open && "rotate-180")} aria-hidden />
        </button>
        <div id={panel} hidden={!open} className="space-y-3 px-3 pt-1 pb-3 motion-safe:animate-in motion-safe:fade-in motion-safe:slide-in-from-top-1">
          {quoted.map((passage) => (
            <figure key={`${passage.number}-${passage.quote}`}>
              {passage.article || numbers.length > 1 ? (
                <figcaption className="mb-1 flex items-center gap-2 text-sm font-semibold">
                  {numbers.length > 1 ? <SourceNumber number={passage.number} /> : null}
                  {passage.article ? t("sources.article", { n: passage.article }) : null}
                </figcaption>
              ) : null}
              {/* Belgeler Türkçedir; İngilizce arayüzde de cümle belgedeki haliyle kalır. */}
              <blockquote lang="tr" className="border-l-[3px] border-tag-foreground/50 pl-3 text-[0.9375rem] leading-snug break-words">
                {passage.quote}
              </blockquote>
            </figure>
          ))}
          {url ? (
            <a
              href={url.href}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex min-h-11 items-center gap-2 font-semibold text-link underline underline-offset-4"
            >
              {t("sources.open")}
              <ExternalLinkIcon className="size-4.5 shrink-0" aria-hidden />
              <span className="sr-only">
                {source.title} ({t("sources.newTab")})
              </span>
            </a>
          ) : null}
        </div>
      </>
    );
  }

  return url ? (
    <a href={url.href} {...row} target="_blank" rel="noopener noreferrer" className={cn(ROW, "hover:bg-user-bubble/50")}>
      {content}
      <ExternalLinkIcon className="size-4.5 shrink-0 text-link" aria-hidden />
      <span className="sr-only">({t("sources.newTab")})</span>
    </a>
  ) : (
    <div {...row} tabIndex={-1} className={ROW}>
      {content}
    </div>
  );
}
