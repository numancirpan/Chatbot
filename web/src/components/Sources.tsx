import { ExternalLinkIcon } from "lucide-react";
import { useI18n } from "@/i18n";
import type { Source } from "@/lib/api";
import { cn } from "@/lib/utils";

export const sourceId = (messageId: string, number: number) => `kaynak-${messageId}-${number}`;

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

/** Cevabın dayandığı belgeler: numara, belge adı, sitesi ve bağlantısı. */
export function Sources({ messageId, sources }: { messageId: string; sources: Source[] }) {
  const { t } = useI18n();
  if (!sources.length) return null;
  return (
    <section>
      <h2 className="mb-1.5 font-sans text-sm font-semibold text-muted-foreground">{t("sources.title")}</h2>
      <ol className="divide-y rounded-xl border bg-card">
        {sources.map((source) => {
          const url = parse(source.url);
          const content = (
            <>
              <SourceNumber number={source.number} />
              <span className="min-w-0 flex-1">
                <span className="block text-[0.9375rem] leading-snug font-semibold break-words">{source.title}</span>
                {url ? <span className="block truncate text-[0.8125rem] text-muted-foreground">{url.hostname}</span> : null}
              </span>
            </>
          );
          return (
            <li key={`${source.number}-${source.url}`}>
              {url ? (
                <a
                  id={sourceId(messageId, source.number)}
                  href={url.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="flex min-h-12 items-center gap-3 rounded-xl px-3 py-2 hover:bg-user-bubble/50"
                >
                  {content}
                  <ExternalLinkIcon className="size-4.5 shrink-0 text-link" aria-hidden />
                  <span className="sr-only">({t("sources.newTab")})</span>
                </a>
              ) : (
                <div id={sourceId(messageId, source.number)} tabIndex={-1} className="flex min-h-12 items-center gap-3 px-3 py-2">
                  {content}
                </div>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
