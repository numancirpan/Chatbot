import { useMemo, useState } from "react";
import { translate, useI18n } from "../i18n.jsx";

function formatDate(value, locale) {
  return new Intl.DateTimeFormat(locale, {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date(value));
}

function sessionMatches(session, query) {
  const normalized = query.trim().toLocaleLowerCase("tr-TR");
  if (!normalized) return true;

  const title = session.title.toLocaleLowerCase("tr-TR");
  const messages = session.messages
    .map((message) => message.content)
    .join(" ")
    .toLocaleLowerCase("tr-TR");
  return title.includes(normalized) || messages.includes(normalized);
}

export default function ChatHistory({
  sessions,
  activeSessionId,
  onSelectSession,
  onDeleteSession,
}) {
  const { t, locale } = useI18n();
  const [query, setQuery] = useState("");
  const filteredSessions = useMemo(
    () => sessions.filter((session) => sessionMatches(session, query)),
    [query, sessions],
  );

  return (
    <div className="history-panel">
      <label className="history-search">
        <span>{t("history.search")}</span>
        <input
          type="search"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder={t("history.placeholder")}
        />
      </label>
      <nav className="chat-history" aria-label={t("history.aria")}>
        {filteredSessions.map((session) => {
          const active = session.id === activeSessionId;
          // "Yeni sohbet" kayıtlı başlıktır; ekranda seçili dilde gösterilir.
          const title = session.title === translate("tr", "chat.new") ? t("chat.new") : session.title;

          return (
            <div className={`history-item ${active ? "active" : ""}`} key={session.id}>
              <button
                className="history-main"
                type="button"
                onClick={() => onSelectSession(session.id)}
                aria-current={active ? "page" : undefined}
              >
                <span className="history-title">{title}</span>
                <span className="history-meta">
                  {session.messages.length ? t("history.messages", { n: session.messages.length }) : t("history.empty")}
                  {" · "}
                  {formatDate(session.updatedAt, locale)}
                </span>
              </button>
              <button
                className="history-delete"
                type="button"
                onClick={() => onDeleteSession(session.id)}
                aria-label={t("history.deleteAria", { title })}
                title={t("history.delete")}
              >
                x
              </button>
            </div>
          );
        })}
        {!filteredSessions.length ? (
          <div className="history-empty">{t("history.noMatch")}</div>
        ) : null}
      </nav>
    </div>
  );
}
