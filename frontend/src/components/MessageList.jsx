import MessageBubble from "./MessageBubble.jsx";
import { useI18n } from "../i18n.jsx";

export default function MessageList({ messages, onFeedback }) {
  const { t } = useI18n();

  if (!messages.length) {
    return (
      <div className="empty-state">
        <p className="eyebrow">{t("empty.eyebrow")}</p>
        <h2>{t("empty.title")}</h2>
        <p>{t("empty.body")}</p>
      </div>
    );
  }

  return (
    <div className="message-list">
      {messages.map((message) => (
        <MessageBubble
          key={message.id}
          message={message}
          onFeedback={onFeedback ? (msg, rating, note, language) => onFeedback(msg, rating, note, language, messages) : null}
        />
      ))}
    </div>
  );
}
