import { useState } from "react";
import FeedbackBar from "./FeedbackBar.jsx";
import { useI18n } from "../i18n.jsx";

const NO_ANSWER_TERMS = [
  "kesin cevap veremiyorum",
  "net cevap veremiyorum",
  "kaynak bulamadım",
  "resmi kaynak bulamadım",
  "yanlış yönlendirmemek",
];

function normalizeText(value) {
  return value.toLocaleLowerCase("tr-TR");
}

function isNoAnswerMessage(message) {
  if (message.role !== "assistant") return false;
  const content = normalizeText(message.content || "");
  return NO_ANSWER_TERMS.some((term) => content.includes(term));
}

function confidenceMeta(source, t) {
  const rawScore = Number(source.guven_skoru ?? source.confidence ?? source.score);
  // Sunucu güven puanı göndermiyor; puan yoksa rozet hiç gösterilmez ("Güven bilgisi yok" yazmaz).
  if (!Number.isFinite(rawScore)) return null;

  if (rawScore >= 75) return { label: t("confidence.high"), tone: "high" };
  if (rawScore >= 45) return { label: t("confidence.medium"), tone: "medium" };
  return { label: t("confidence.low"), tone: "low" };
}

function SourceList({ sources }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(true);
  const uniqueSources = [];
  const seen = new Set();

  for (const source of sources || []) {
    const key = source.url || `${source.baslik}-${source.kategori}`;
    if (!seen.has(key)) {
      seen.add(key);
      uniqueSources.push(source);
    }
  }

  if (!uniqueSources.length) return null;

  return (
    <div className={`sources ${open ? "sources-open" : ""}`}>
      <button
        className="sources-header"
        type="button"
        onClick={() => setOpen((current) => !current)}
        aria-expanded={open}
      >
        <span>{t("sources.title")}</span>
        <small>{uniqueSources.length}</small>
        <span className="sources-caret">⌄</span>
      </button>
      {open ? (
        <div className="source-list">
          {uniqueSources.map((source, index) => {
            const label = source.baslik || source.kategori || t("sources.item", { n: index + 1 });
            const meta = source.kategori || t("sources.fallback");
            const confidence = confidenceMeta(source, t);
            const content = (
              <>
                <span className="source-badge">{t("sources.badge")}</span>
                <span className="source-title">{label}</span>
                <span className="source-meta">{meta}</span>
                {confidence ? (
                  <span className={`source-confidence ${confidence.tone}`}>{confidence.label}</span>
                ) : null}
                {source.url?.startsWith("http") ? <span className="source-open">{t("sources.open")}</span> : null}
              </>
            );

            return source.url?.startsWith("http") ? (
              <a
                className="source-item"
                key={`${source.url}-${index}`}
                href={source.url}
                target="_blank"
                rel="noreferrer"
              >
                {content}
              </a>
            ) : (
              <div className="source-item" key={`${label}-${index}`}>
                {content}
              </div>
            );
          })}
        </div>
      ) : null}
    </div>
  );
}

function NoAnswerNotice() {
  const { t } = useI18n();
  return (
    <div className="no-answer-notice" role="note">
      <strong>{t("noAnswer.title")}</strong>
      <span>{t("noAnswer.body")}</span>
    </div>
  );
}

function formatTime(value, locale) {
  if (!value) return "";
  return new Intl.DateTimeFormat(locale, {
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date(value));
}

export default function MessageBubble({ message, onFeedback }) {
  const { t, locale } = useI18n();
  const isUser = message.role === "user";
  const noAnswer = isNoAnswerMessage(message);

  return (
    <article className={`message-row ${isUser ? "user" : "assistant"}`}>
      <div className={`message-bubble ${noAnswer ? "no-answer" : ""}`}>
        <div className="message-author">
          <span>{isUser ? t("message.you") : t("message.assistant")}</span>
          <time>{formatTime(message.createdAt, locale)}</time>
        </div>
        {noAnswer ? <NoAnswerNotice /> : null}
        <p>{message.content}</p>
        <SourceList sources={message.sources} />
        {!isUser && !message.streaming && onFeedback ? (
          <FeedbackBar message={message} onFeedback={onFeedback} />
        ) : null}
      </div>
    </article>
  );
}
