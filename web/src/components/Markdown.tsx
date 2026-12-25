import { useAuiState } from "@assistant-ui/react";
import { MarkdownTextPrimitive } from "@assistant-ui/react-markdown";
import type { ComponentProps } from "react";
import remarkGfm from "remark-gfm";
import { SourceNumber, sourceId } from "@/components/Sources";
import { useI18n } from "@/i18n";
import { linkCitations } from "@/lib/answer";

/** Cevaptaki [1] etiketi, altındaki kaynağa gider ve odağı oraya taşır. */
function Link({ href = "", children }: ComponentProps<"a">) {
  const { t } = useI18n();
  const messageId = useAuiState((state) => state.message.id);
  const number = /^#kaynak-(\d+)$/.exec(href)?.[1];
  if (!number) {
    return (
      <a href={href} target="_blank" rel="noopener noreferrer" className="text-link underline underline-offset-2">
        {children}
      </a>
    );
  }
  return (
    <button
      type="button"
      aria-label={t("sources.go", { n: number })}
      onClick={() => document.getElementById(sourceId(messageId, Number(number)))?.focus()}
      className="ml-1 inline-flex rounded-md align-[1px]"
    >
      <SourceNumber number={Number(number)} />
    </button>
  );
}

// Tablo dar ekranda kendi içinde kayar; sayfa yana taşmaz.
const Table = (props: ComponentProps<"table">) => (
  <div className="overflow-x-auto" tabIndex={0} role="group">
    <table {...props} />
  </div>
);

const components = { a: Link, table: Table };

export function Markdown() {
  // Etiketler yazı açıldıktan sonra çevrilir; önce çevrilse bağlantının yarısı ("[3](#k") bir an görünürdü.
  return <MarkdownTextPrimitive remarkPlugins={[remarkGfm]} components={components} preprocess={linkCitations} className="answer" />;
}
