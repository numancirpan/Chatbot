import { useState } from "react";

// Asistan cevabının altında: beğendim / beğenmedim ve isteğe bağlı kısa not.
// Beğendim hemen gönderilir; beğenmedim önce not kutusunu açar (not boş da gönderilebilir).
export default function FeedbackBar({ message, onFeedback }) {
  const [noteOpen, setNoteOpen] = useState(false);
  const [note, setNote] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");

  if (message.feedback) {
    return (
      <div className="feedback-bar done" role="status">
        Geri bildiriminiz için teşekkürler.
      </div>
    );
  }

  const submit = async (rating, text = "") => {
    setSending(true);
    setError("");
    try {
      await onFeedback(message, rating, text);
    } catch {
      setError("Gönderilemedi, tekrar deneyin.");
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="feedback-bar">
      {!noteOpen ? (
        <>
          <span>Cevap işinize yaradı mı?</span>
          <button type="button" onClick={() => submit("up")} disabled={sending} aria-label="Beğendim">
            👍
          </button>
          <button type="button" onClick={() => setNoteOpen(true)} disabled={sending} aria-label="Beğenmedim">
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
          <label htmlFor={`note-${message.id}`}>Ne eksik ya da yanlıştı? (isteğe bağlı)</label>
          <textarea
            id={`note-${message.id}`}
            value={note}
            maxLength={1000}
            rows={2}
            onChange={(event) => setNote(event.target.value)}
          />
          <div>
            <button type="button" onClick={() => setNoteOpen(false)} disabled={sending}>
              Vazgeç
            </button>
            <button type="submit" disabled={sending}>
              Gönder
            </button>
          </div>
        </form>
      )}
      {error ? <span className="feedback-error">{error}</span> : null}
      <small className="feedback-privacy">
        Geri bildirim, soru ve cevapla birlikte kaydedilir. IP adresiniz saklanmaz.
      </small>
    </div>
  );
}
