import { useState } from "react";
import ErrorState from "./ErrorState.jsx";
import LoadingState from "./LoadingState.jsx";
import MessageInput from "./MessageInput.jsx";
import MessageList from "./MessageList.jsx";
import { LANGUAGES, SUGGESTED_QUESTIONS, translate, useI18n } from "../i18n.jsx";


export default function ChatWindow({
  session,
  health,
  programOptions,
  onSend,
  onFeedback,
  onClearSession,
  onProgramScopeChange,
  onToggleSidebar,
}) {
  const { t, language, setLanguage } = useI18n();
  const [confirmClear, setConfirmClear] = useState(false);
  const hasMessages = Boolean(session?.messages?.length);

  const handleClear = () => {
    setConfirmClear(false);
    onClearSession();
  };

  return (
    <main className="chat-window">
      <header className="topbar">
        <button
          className="icon-button mobile-menu"
          type="button"
          onClick={onToggleSidebar}
          aria-label={t("sidebar.open")}
          title={t("sidebar.list")}
        >
          ☰
        </button>
        <div className="topbar-title">
          <h1>{!session?.title || session.title === translate("tr", "chat.new") ? t("chat.new") : session.title}</h1>
          <p className={`health ${health.status}`}>{health.message}</p>
        </div>
        <div className="topbar-controls" aria-label={t("topbar.controls")}>
          <label className="scope-select">
            <span>{t("topbar.language")}</span>
            <select value={language} onChange={(event) => setLanguage(event.target.value)}>
              {LANGUAGES.map((code) => (
                <option key={code} value={code}>
                  {code === "tr" ? "Türkçe" : "English"}
                </option>
              ))}
            </select>
          </label>
          <label className="scope-select">
            <span>{t("topbar.program")}</span>
            <select
              value={session?.programScope || ""}
              onChange={(event) => onProgramScopeChange(event.target.value)}
              disabled={session?.loading}
            >
              {programOptions.map((option) => (
                <option key={option.value || "general"} value={option.value}>
                  {t(`program.${option.value || "general"}`)}
                </option>
              ))}
            </select>
          </label>
          <div className="clear-control">
            <button
              className="clear-button"
              type="button"
              onClick={() => setConfirmClear((current) => !current)}
              disabled={session?.loading || !hasMessages}
              aria-expanded={confirmClear}
            >
              {t("clear.button")}
            </button>
            {confirmClear ? (
              <div className="clear-confirm" role="dialog" aria-label={t("clear.dialog")}>
                <span>{t("clear.question")}</span>
                <div>
                  <button
                    type="button"
                    className="confirm-cancel"
                    onClick={() => setConfirmClear(false)}
                  >
                    {t("clear.cancel")}
                  </button>
                  <button type="button" className="confirm-danger" onClick={handleClear}>
                    {t("clear.button")}
                  </button>
                </div>
              </div>
            ) : null}
          </div>
        </div>
      </header>

      <section className="conversation" aria-live="polite">
        <MessageList messages={session?.messages || []} onFeedback={onFeedback} />
        {!hasMessages ? (
          <div className="prompt-groups" aria-label={t("prompts.aria")}>
            {SUGGESTED_QUESTIONS[language].map((group) => (
              <section className="prompt-group" key={group.category}>
                <h3>{group.category}</h3>
                <div className="prompt-grid">
                  {group.items.map((question) => (
                    <button
                      key={question}
                      type="button"
                      onClick={() => onSend(question)}
                      disabled={session?.loading}
                    >
                      <strong>{question}</strong>
                    </button>
                  ))}
                </div>
              </section>
            ))}
          </div>
        ) : null}
        {session?.loading && !session?.stage?.typing ? <LoadingState stage={session?.stage} /> : null}
        {session?.error ? <ErrorState message={session.error} /> : null}
      </section>

      <MessageInput disabled={session?.loading} onSend={onSend} />
    </main>
  );
}
