const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

async function parseResponse(response) {
  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    const detail = data.detail || "API isteği başarısız oldu.";
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }

  return data;
}

export async function checkHealth() {
  const response = await fetch(`${API_BASE_URL}/health`);
  return parseResponse(response);
}

// language: arayüz dili ("tr" | "en"); cevap bu dilde gelir.
export async function sendChatMessage({ query, sessionId, programScope, language }) {
  const response = await fetch(`${API_BASE_URL}/chat`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      query,
      program_scope: programScope || null,
      session_id: sessionId,
      language: language || "tr",
    }),
  });

  return parseResponse(response);
}

// Bir cevaba beğendim/beğenmedim ve isteğe bağlı not gönderir (sunucu IP saklamaz).
export async function sendFeedback({ rating, query, answer, note, sources, language }) {
  const response = await fetch(`${API_BASE_URL}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      rating,
      query,
      answer,
      note: note || "",
      sources: (sources || []).map((source) => source.url).filter(Boolean).slice(0, 10),
      language: language || "tr",
    }),
  });

  return parseResponse(response);
}

export async function resetSessionMemory(sessionId) {
  const response = await fetch(`${API_BASE_URL}/reset-memory`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ session_id: sessionId }),
  });

  return parseResponse(response);
}

// /chat/stream: cevabı Server-Sent Events olarak adım adım alır.
// onEvent(tur, veri) her olayda çağrılır: "status", "evidence", "token"; sonunda "done" sonucu döner.
export async function streamChatMessage({ query, sessionId, programScope, language, onEvent }) {
  const response = await fetch(`${API_BASE_URL}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, program_scope: programScope || null, session_id: sessionId, language: language || "tr" }),
  });

  if (!response.ok || !response.body) {
    await parseResponse(response);
    throw new Error("Akış başlatılamadı.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let result = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      const event = block.match(/^event: (.*)$/m)?.[1];
      const dataLine = block.match(/^data: (.*)$/m)?.[1];
      if (!event || dataLine === undefined) continue;
      const data = JSON.parse(dataLine);

      if (event === "done") result = data;
      else if (event === "error") throw new Error(data.detail || "Cevap üretilirken hata oluştu.");
      else onEvent?.(event, data);
    }
  }

  if (!result) throw new Error("Akış beklenmedik şekilde bitti.");
  return result;
}
