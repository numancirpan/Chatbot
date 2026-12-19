export default function LoadingState({ stage }) {
  const sources = stage?.sources || [];

  return (
    <div className="loading-state" role="status" aria-live="polite">
      <div className="loading-copy">
        <span>{stage?.text || "Asistan yanıt hazırlıyor"}</span>
        <small>
          {sources.length
            ? `İncelenen kaynaklar: ${sources.slice(0, 3).join(" · ")}${sources.length > 3 ? " …" : ""}`
            : "Resmi kaynaklar kontrol ediliyor"}
        </small>
      </div>
      <div className="loading-dots" aria-hidden="true">
        <span />
        <span />
        <span />
      </div>
    </div>
  );
}
