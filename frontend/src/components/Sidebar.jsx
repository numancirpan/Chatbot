import ChatHistory from "./ChatHistory.jsx";
import NewChatButton from "./NewChatButton.jsx";
import duzceLogo from "../assets/duzce-university-logo.png";
import { useI18n } from "../i18n.jsx";

export default function Sidebar({
  sessions,
  activeSessionId,
  onSelectSession,
  onNewSession,
  onDeleteSession,
  onClose,
  open,
}) {
  const { t } = useI18n();

  return (
    <aside className={`sidebar ${open ? "sidebar-open" : ""}`}>
      <div className="sidebar-head">
        <div className="brand">
          <img className="brand-logo" src={duzceLogo} alt={t("brand.university")} />
          <div className="brand-copy">
            <p>{t("brand.university")}</p>
            <span>{t("brand.assistant")}</span>
          </div>
        </div>
        <button
          className="sidebar-close"
          type="button"
          onClick={onClose}
          aria-label={t("sidebar.collapseAria")}
          title={t("sidebar.collapse")}
        >
          ‹
        </button>
      </div>
      <NewChatButton onClick={onNewSession} />
      <ChatHistory
        sessions={sessions}
        activeSessionId={activeSessionId}
        onSelectSession={onSelectSession}
        onDeleteSession={onDeleteSession}
      />
    </aside>
  );
}
