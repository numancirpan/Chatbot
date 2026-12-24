import { createContext, useContext, useEffect, useMemo, useState } from "react";

// Arayüz metinleri: Türkçe (varsayılan) ve İngilizce. Seçilen dil sohbet isteğinde "language"
// alanıyla sunucuya da gider (services/chatApi.js); cevabı sunucu o dilde yazar.
const STORAGE_KEY = "duzce-rag-language";
export const LANGUAGES = ["tr", "en"];

const MESSAGES = {
  tr: {
    "brand.university": "Düzce Üniversitesi",
    "brand.assistant": "Öğrenci İşleri Asistanı",
    "sidebar.collapse": "Menüyü küçült",
    "sidebar.collapseAria": "Geçmiş sohbet menüsünü küçült",
    "sidebar.open": "Sohbet listesini aç",
    "sidebar.list": "Sohbet listesi",
    "sidebar.closeOverlay": "Sohbet menüsünü kapat",
    "chat.new": "Yeni sohbet",
    "history.search": "Sohbet ara",
    "history.placeholder": "Başlık veya mesaj",
    "history.aria": "Sohbet geçmişi",
    "history.messages": "{n} mesaj",
    "history.empty": "Boş sohbet",
    "history.noMatch": "Aramanızla eşleşen sohbet yok.",
    "history.delete": "Sohbeti sil",
    "history.deleteAria": "{title} sohbetini sil",
    "topbar.controls": "Sohbet kontrolleri",
    "topbar.program": "Program",
    "topbar.language": "Dil",
    "clear.button": "Temizle",
    "clear.question": "Bu sohbet temizlensin mi?",
    "clear.dialog": "Sohbeti temizle",
    "clear.cancel": "Vazgeç",
    "clear.done": "Sohbet temizlendi.",
    "clear.memoryFailed": "Sohbet temizlendi, ancak backend hafızası sıfırlanamadı.",
    "health.ready": "{n} chunk hazır",
    "health.waiting": "Backend bağlantısı bekleniyor",
    "empty.eyebrow": "Düzce Üniversitesi Öğrenci İşleri",
    "empty.title": "Resmi kaynaklara dayalı soru-cevap asistanı",
    "empty.body":
      "Staj, ders kaydı, sınavlar, yaz okulu ve belge işlemleri için konu başlığı seçebilir ya da doğrudan sorunuzu yazabilirsiniz.",
    "prompts.aria": "Örnek sorular",
    "input.placeholder": "Sorunuzu yazın...",
    "input.send": "Gönder",
    "loading.default": "Asistan yanıt hazırlıyor",
    "loading.checking": "Resmi kaynaklar kontrol ediliyor",
    "loading.reviewed": "İncelenen kaynaklar: {list}",
    "loading.sources": "Kaynaklar inceleniyor",
    "message.you": "Siz",
    "message.assistant": "Asistan",
    "sources.title": "Resmi kaynaklar",
    "sources.badge": "Resmi",
    "sources.fallback": "Resmi kaynak",
    "sources.item": "Kaynak {n}",
    "sources.open": "Aç ↗",
    "confidence.none": "Güven bilgisi yok",
    "confidence.high": "Güven yüksek",
    "confidence.medium": "Güven orta",
    "confidence.low": "Güven düşük",
    "noAnswer.title": "Yeterli resmi kanıt bulunamadı",
    "noAnswer.body":
      "Bu cevapta model tahmin yürütmek yerine kaynak eksikliğini bildiriyor. Daha net sonuç için soruyu program, dönem veya işlem adıyla daraltabilirsiniz.",
    "feedback.ask": "Cevap işinize yaradı mı?",
    "feedback.up": "Beğendim",
    "feedback.down": "Beğenmedim",
    "feedback.noteLabel": "Ne eksik ya da yanlıştı? (isteğe bağlı)",
    "feedback.cancel": "Vazgeç",
    "feedback.send": "Gönder",
    "feedback.thanks": "Geri bildiriminiz için teşekkürler.",
    "feedback.failed": "Gönderilemedi, tekrar deneyin.",
    "feedback.privacy": "Geri bildirim, soru ve cevapla birlikte kaydedilir. IP adresiniz saklanmaz.",
    "error.send": "Mesaj gönderilirken bir hata oluştu.",
    "toast.close": "Bildirimi kapat",
    "program.general": "Genel",
    "program.bilgisayar_muhendisligi": "Bilgisayar Mühendisliği",
    "program.orman_muhendisligi": "Orman Mühendisliği",
    "program.insaat_muhendisligi": "İnşaat Mühendisliği",
    "program.mimarlik": "Mimarlık",
    "program.isletme": "İşletme",
  },
  en: {
    "brand.university": "Düzce University",
    "brand.assistant": "Student Affairs Assistant",
    "sidebar.collapse": "Collapse menu",
    "sidebar.collapseAria": "Collapse the chat history menu",
    "sidebar.open": "Open the chat list",
    "sidebar.list": "Chat list",
    "sidebar.closeOverlay": "Close the chat menu",
    "chat.new": "New chat",
    "history.search": "Search chats",
    "history.placeholder": "Title or message",
    "history.aria": "Chat history",
    "history.messages": "{n} messages",
    "history.empty": "Empty chat",
    "history.noMatch": "No chats match your search.",
    "history.delete": "Delete chat",
    "history.deleteAria": "Delete the chat {title}",
    "topbar.controls": "Chat controls",
    "topbar.program": "Program",
    "topbar.language": "Language",
    "clear.button": "Clear",
    "clear.question": "Clear this chat?",
    "clear.dialog": "Clear chat",
    "clear.cancel": "Cancel",
    "clear.done": "Chat cleared.",
    "clear.memoryFailed": "Chat cleared, but the server memory could not be reset.",
    "health.ready": "{n} chunks ready",
    "health.waiting": "Waiting for the server",
    "empty.eyebrow": "Düzce University Student Affairs",
    "empty.title": "A Q&A assistant based on official sources",
    "empty.body":
      "Pick a topic for internships, course registration, exams, summer school and documents, or type your question directly.",
    "prompts.aria": "Sample questions",
    "input.placeholder": "Type your question...",
    "input.send": "Send",
    "loading.default": "The assistant is preparing an answer",
    "loading.checking": "Checking official sources",
    "loading.reviewed": "Sources reviewed: {list}",
    "loading.sources": "Reviewing sources",
    "message.you": "You",
    "message.assistant": "Assistant",
    "sources.title": "Official sources",
    "sources.badge": "Official",
    "sources.fallback": "Official source",
    "sources.item": "Source {n}",
    "sources.open": "Open ↗",
    "confidence.none": "No confidence score",
    "confidence.high": "High confidence",
    "confidence.medium": "Medium confidence",
    "confidence.low": "Low confidence",
    "noAnswer.title": "Not enough official evidence",
    "noAnswer.body":
      "Instead of guessing, the model reports that the sources are missing. For a clearer result, narrow the question with a program, term or procedure name.",
    "feedback.ask": "Was this answer helpful?",
    "feedback.up": "Helpful",
    "feedback.down": "Not helpful",
    "feedback.noteLabel": "What was missing or wrong? (optional)",
    "feedback.cancel": "Cancel",
    "feedback.send": "Send",
    "feedback.thanks": "Thank you for your feedback.",
    "feedback.failed": "Could not send, please try again.",
    "feedback.privacy": "Feedback is stored with the question and the answer. Your IP address is not stored.",
    "error.send": "Something went wrong while sending the message.",
    "toast.close": "Close notification",
    "program.general": "General",
    "program.bilgisayar_muhendisligi": "Computer Engineering",
    "program.orman_muhendisligi": "Forest Engineering",
    "program.insaat_muhendisligi": "Civil Engineering",
    "program.mimarlik": "Architecture",
    "program.isletme": "Business Administration",
  },
};

export const SUGGESTED_QUESTIONS = {
  tr: [
    { category: "Staj", items: ["Zorunlu staj kaç iş günü?", "Staj defteri ne zaman teslim edilir?", "Staj için hangi belgeler gerekir?"] },
    { category: "Ders Kaydı", items: ["Ders kaydında danışman onayı gerekiyor mu?", "Kayıt yenileme ne zaman tamamlanır?", "Üstten ders alma şartı nedir?"] },
    { category: "Yaz Okulu", items: ["Yaz okulunda en fazla kaç AKTS alınabilir?", "Yaz okulu dersleri nasıl onaylanır?", "Başka üniversiteden yaz okulu alınabilir mi?"] },
    { category: "Belgeler", items: ["Transkript nereden alınır?", "Öğrenci belgesi nasıl alınır?", "Askerlik tecil belgesi için ne gerekir?"] },
  ],
  en: [
    { category: "Internship", items: ["How many working days is the compulsory internship?", "When is the internship logbook due?", "Which documents are needed for an internship?"] },
    { category: "Registration", items: ["Do I need advisor approval for course registration?", "When does registration renewal end?", "What are the rules for taking courses from upper semesters?"] },
    { category: "Summer School", items: ["How many ECTS can I take in summer school?", "How are summer school courses approved?", "Can I take summer school at another university?"] },
    { category: "Documents", items: ["Where can I get my transcript?", "How do I get a student certificate?", "What do I need for a military deferment document?"] },
  ],
};

function initialLanguage() {
  const stored = typeof localStorage !== "undefined" ? localStorage.getItem(STORAGE_KEY) : null;
  if (LANGUAGES.includes(stored)) return stored;
  const browser = typeof navigator !== "undefined" ? navigator.language || "" : "";
  return browser.toLowerCase().startsWith("tr") || !browser ? "tr" : "en";
}

export function translate(language, key, params = {}) {
  const template = MESSAGES[language]?.[key] ?? MESSAGES.tr[key] ?? key;
  return template.replace(/\{(\w+)\}/g, (_, name) => String(params[name] ?? ""));
}

const LanguageContext = createContext(null);

export function LanguageProvider({ children }) {
  const [language, setLanguage] = useState(initialLanguage);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, language);
    document.documentElement.lang = language;
  }, [language]);

  const value = useMemo(
    () => ({
      language,
      setLanguage,
      locale: language === "tr" ? "tr-TR" : "en-GB",
      t: (key, params) => translate(language, key, params),
    }),
    [language],
  );

  return <LanguageContext.Provider value={value}>{children}</LanguageContext.Provider>;
}

export function useI18n() {
  const context = useContext(LanguageContext);
  if (!context) throw new Error("useI18n, LanguageProvider içinde kullanılmalı");
  return context;
}
