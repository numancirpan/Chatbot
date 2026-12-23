import { useEffect, useState } from "react";
import ChatLayout from "./components/ChatLayout.jsx";
import { useChatSessions } from "./hooks/useChatSessions.js";
import {
  checkHealth,
  resetSessionMemory,
  sendFeedback,
  sendChatMessage,
  streamChatMessage,
} from "./services/chatApi.js";

export default function App() {
  const chat = useChatSessions();
  const [health, setHealth] = useState({ status: "checking", message: "" });
  const [toast, setToast] = useState(null);

  useEffect(() => {
    let isMounted = true;

    checkHealth()
      .then((data) => {
        if (isMounted) {
          setHealth({
            status: "ok",
            message: `${data.chunk_count ?? 0} chunk hazır`,
          });
        }
      })
      .catch(() => {
        if (isMounted) {
          setHealth({
            status: "error",
            message: "Backend bağlantısı bekleniyor",
          });
        }
      });

    return () => {
      isMounted = false;
    };
  }, []);

  useEffect(() => {
    if (!toast) return undefined;

    const timeoutId = window.setTimeout(() => setToast(null), 2800);
    return () => window.clearTimeout(timeoutId);
  }, [toast]);

  const handleSend = async (text) => {
    const session = chat.activeSession;
    if (!session) return;

    chat.appendMessage(session.id, {
      id: crypto.randomUUID(),
      role: "user",
      content: text,
      sources: [],
      createdAt: new Date().toISOString(),
    });
    chat.setSessionLoading(session.id, true);
    chat.setSessionError(session.id, "");
    chat.renameSessionFromMessage(session.id, text);

    const request = {
      query: text,
      sessionId: session.id,
      programScope: session.programScope || null,
    };
    // Asistan mesajı ilk cevap parçası gelince eklenir; o zamana kadar yükleme ekranı görünür.
    const assistantId = crypto.randomUUID();
    let streamedText = "";
    let gotToken = false;

    const onEvent = (kind, data) => {
      if (kind === "status") chat.setSessionStage(session.id, { text: data });
      if (kind === "evidence") chat.setSessionStage(session.id, { text: "Kaynaklar inceleniyor", sources: data });
      if (kind === "token") {
        streamedText += data;
        if (!gotToken) {
          gotToken = true;
          // Yükleme ekranı kalkar, ama mesaj kutusu cevap bitene kadar kilitli kalır.
          chat.setSessionStage(session.id, { typing: true });
          chat.appendMessage(session.id, {
            id: assistantId,
            role: "assistant",
            content: streamedText,
            sources: [],
            streaming: true,
            createdAt: new Date().toISOString(),
          });
        } else {
          chat.updateMessage(session.id, assistantId, { content: streamedText });
        }
      }
    };

    try {
      let response;
      try {
        response = await streamChatMessage({ ...request, onEvent });
      } catch (streamError) {
        // Akış hiç başlamadıysa (ör. eski API) normal isteğe düşülür.
        if (gotToken) throw streamError;
        response = await sendChatMessage(request);
      }

      const finalMessage = {
        content: response.cevap,
        sources: response.kaynaklar || [],
        streaming: false,
      };
      if (gotToken) {
        chat.updateMessage(session.id, assistantId, finalMessage);
      } else {
        chat.appendMessage(session.id, {
          id: assistantId,
          role: "assistant",
          createdAt: new Date().toISOString(),
          ...finalMessage,
        });
      }
    } catch (error) {
      chat.setSessionError(
        session.id,
        error.message || "Mesaj gönderilirken bir hata oluştu.",
      );
    } finally {
      chat.setSessionLoading(session.id, false);
      chat.setSessionStage(session.id, null);
    }
  };

  // Cevabın sorusu, mesaj listesinde ondan önceki son kullanıcı mesajıdır.
  const handleFeedback = async (message, rating, note, messages) => {
    const session = chat.activeSession;
    if (!session) return;
    const index = messages.findIndex((item) => item.id === message.id);
    const question = messages
      .slice(0, index)
      .reverse()
      .find((item) => item.role === "user");

    await sendFeedback({
      rating,
      query: question?.content || "(soru bulunamadı)",
      answer: message.content,
      note,
      sources: message.sources,
    });
    chat.updateMessage(session.id, message.id, { feedback: rating });
  };

  const handleClearSession = async () => {
    const session = chat.activeSession;
    if (!session) return;

    chat.clearSessionMessages(session.id);
    try {
      await resetSessionMemory(session.id);
      setToast({ type: "success", message: "Sohbet temizlendi." });
    } catch {
      const message = "Sohbet temizlendi, ancak backend hafızası sıfırlanamadı.";
      chat.setSessionError(session.id, message);
      setToast({ type: "warning", message });
    }
  };

  return (
    <>
      <ChatLayout
        chat={chat}
        health={health}
        onSend={handleSend}
        onFeedback={handleFeedback}
        onClearSession={handleClearSession}
      />
      {toast ? (
        <div className={`toast ${toast.type}`} role="status">
          <span>{toast.message}</span>
          <button type="button" onClick={() => setToast(null)} aria-label="Bildirimi kapat">
            x
          </button>
        </div>
      ) : null}
    </>
  );
}
