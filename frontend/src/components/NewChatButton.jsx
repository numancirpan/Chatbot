import { useI18n } from "../i18n.jsx";

export default function NewChatButton({ onClick }) {
  const { t } = useI18n();
  return (
    <button className="new-chat-button" type="button" onClick={onClick}>
      <span aria-hidden="true">+</span>
      {t("chat.new")}
    </button>
  );
}
