import { useState } from "react";
import { useI18n } from "../i18n.jsx";

// Asistan cevabının altında: beğendim / beğenmedim ve isteğe bağlı kısa not.
// Beğendim hemen gönderilir; beğenmedim önce not kutusunu açar (not boş da gönderilebilir).
export default function FeedbackBar({ message, onFeedback }) {
  const { t, language } = useI18n();
  const [noteOpen, setNoteOpen] = useState(false);
  const [note, setNote] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");

  if (message.feedback) {
    return (
      <div className="feedback-bar done" role="status">
        {t("feedback.thanks")}
      </div>
    );
  }

  const submit = async (rating, text = "") => {
    setSending(true);
    setError("");
    try {
      await onFeedback(message, rating, text, language);
    } catch {
      setError(t("feedback.failed"));
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="feedback-bar">
      {!noteOpen ? (
        <>
          <span>{t("feedback.ask")}</span>
          <button type="button" onClick={() => submit("up")} disabled={sending} aria-label={t("feedback.up")} title={t("feedback.up")}>
            👍
          </button>
          <button type="button" onClick={() => setNoteOpen(true)} disabled={sending} aria-label={t("feedback.down")} title={t("feedback.down")}>
            👎
          </button>
        </>
      ) : (
        <form
          className="feedback-note"
          onSubmit={(event) => {
            event.preventDefault();
            submit("down", note);
          }}
        >
          <label htmlFor={`note-${message.id}`}>{t("feedback.noteLabel")}</label>
          <textarea
            id={`note-${message.id}`}
            value={note}
            maxLength={1000}
            rows={2}
            onChange={(event) => setNote(event.target.value)}
          />
          <div>
            <button type="button" onClick={() => setNoteOpen(false)} disabled={sending}>
              {t("feedback.cancel")}
            </button>
            <button type="submit" disabled={sending}>
              {t("feedback.send")}
            </button>
          </div>
        </form>
      )}
      {error ? <span className="feedback-error">{error}</span> : null}
      <small className="feedback-privacy">
        {t("feedback.privacy")}
      </small>
    </div>
  );
}
