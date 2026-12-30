import type { Localized } from "@/config/site";

// GİZLİLİK VE KVKK METNİ: TASLAK. Hukuki görüş değildir; yayından önce danışman ve gerekirse üniversitenin
// KVKK birimi okumalı. Her cümle kodun bugünkü davranışını anlatır: aşağıdaki dosyalardan biri değişirse
// metin de değişmeli.
//   kayıt alanları   core/question_log.py, core/feedback.py, core/candidates.py
//   maske ve 90 gün  core/privacy.py, core/sqlite_store.py
//   soru sınırı      core/limits.py
//   Google'a giden   core/chatbot.py generate_response, _standalone_follow_up, _rewrite_for_search
//   tarayıcıda kalan web/src/lib/storage.ts
// Google'ın ücretsiz katman şartı: https://ai.google.dev/gemini-api/terms ("Unpaid Services"), 29 Aralık 2026'da okundu.

/** Karar bekleyen bilgiler. Boş (null) olan, sayfada "henüz belirlenmedi" diye görünür. */
export const OPEN_DETAILS: { label: Localized; value: Localized | null }[] = [
  { label: { tr: "Veri sorumlusu", en: "Data controller" }, value: null },
  { label: { tr: "İletişim adresi", en: "Contact address" }, value: null },
  { label: { tr: "İşlemenin hukuki sebebi", en: "Legal basis for processing" }, value: null },
  { label: { tr: "Sunucunun bulunduğu ülke", en: "Country where the server is located" }, value: null },
];

/** Metin onaylanınca false yapılır; sayfadaki taslak uyarısı kalkar. */
export const IS_DRAFT = true;

export interface PrivacySection {
  title: Localized;
  /** Dizi: maddeler. */
  body: (Localized | Localized[])[];
}

export const PRIVACY_SECTIONS: PrivacySection[] = [
  {
    title: { tr: "Kısaca", en: "In short" },
    body: [
      [
        {
          tr: "Sorunuz ve botun yanıtı, hizmeti iyileştirmek için kaydedilir ve 90 gün sonra silinir.",
          en: "Your question and the bot's answer are recorded to improve the service and deleted after 90 days.",
        },
        {
          tr: "Sorunuz, yanıtı yazan Google Gemini'ye yazdığınız haliyle gider. Google bu metinleri kendi ürünlerini geliştirmek için kullanabilir.",
          en: "Your question is sent as you typed it to Google Gemini, which writes the answer. Google may use these texts to improve its own products.",
        },
        {
          tr: "Bu yüzden adınızı, numaranızı, sağlık bilginizi ya da başka bir kişisel bilgiyi yazmayın. Bot bunlara ihtiyaç duymaz.",
          en: "So please do not enter your name, number, health information or any other personal information. The bot does not need it.",
        },
        { tr: "IP adresiniz kaydedilmez, siteye üye olunmaz.", en: "Your IP address is not recorded and there is no sign-up." },
      ],
    ],
  },
  {
    title: { tr: "Ne kaydediliyor", en: "What is recorded" },
    body: [
      [
        {
          tr: "Her soruda: soru, yanıt, yanıtın türü (bulundu, bulunamadı gibi), seçili bölüm, dil, yanıtın süresi, kullanılan belgeler ve tarih. Aynı sohbetin sorularını birleştiren bir kod da yazılır; bu kod sizi tanıtmaz.",
          en: "For every question: the question, the answer, the type of answer (found, not found and so on), the selected department, the language, how long the answer took, the documents used and the date. A code that links the questions of the same chat is also stored; it does not identify you.",
        },
        {
          tr: "Beğendim ya da beğenmedim derseniz: puanınız, beğenmeme nedeniniz, notunuz, ilgili soru ve yanıt, belgeler, dil ve yanıtı yazan modelin adı.",
          en: "If you rate an answer: your rating, the reason you chose if you did not like it, your note, the question and answer, the documents, the language and the name of the model that wrote the answer.",
        },
      ],
      {
        tr: "Kaydetmeden önce e-posta, telefon, T.C. kimlik, öğrenci, IBAN ve kart numaraları otomatik olarak gizlenir. İsim ve adres gibi bilgiler otomatik tanınamaz; yazarsanız kayıtta kalır.",
        en: "Before saving, e-mail addresses and phone, national ID, student, IBAN and card numbers are hidden automatically. Names and addresses cannot be recognised automatically; if you write them, they stay in the record.",
      },
      {
        tr: "Kendine zarar verme ya da intihardan söz ettiği anlaşılan mesajlar kaydedilmez ve Google'a gönderilmez. Bot bunu her cümlede fark edemeyebilir.",
        en: "Messages recognised as being about self-harm or suicide are neither recorded nor sent to Google. The bot may not recognise this in every sentence.",
      },
    ],
  },
  {
    title: { tr: "Neden kaydediliyor ve kim görüyor", en: "Why it is recorded and who sees it" },
    body: [
      {
        tr: "Kayıtlar, botun yanıtlayamadığı ya da yanlış yanıtladığı soruları bulup düzeltmek için tutulur. Bunları yalnızca projeyi yürüten kişi, şifreli yönetim panelinden görür. Reklam için kullanılmaz ve satılmaz.",
        en: "Records are kept to find and fix the questions the bot could not answer or answered wrongly. Only the person running the project can see them, in a password-protected admin panel. They are not used for advertising and are not sold.",
      },
      {
        tr: "Bir soru, içinden kişisel bilgi çıkarılarak botu sınayan soru listesine alınabilir. Bu liste 90 gün sonra kendiliğinden silinmez ve projenin herkese açık kod deposunda yer alabilir.",
        en: "A question may be added, with personal information removed, to the list of questions used to test the bot. That list is not deleted automatically after 90 days and may appear in the project's public code repository.",
      },
    ],
  },
  {
    title: { tr: "Google'a ne gidiyor", en: "What is sent to Google" },
    body: [
      {
        tr: "Yanıtı Google'ın Gemini hizmeti yazar. Ona sorunuz, aynı sohbetteki son mesajlar, seçili bölüm ve ilgili üniversite belgelerinden bölümler gönderilir. Numaraların otomatik gizlenmesi yalnızca kayıtta yapılır, Google'a giden metinde yapılmaz. IP adresiniz Google'a iletilmez.",
        en: "Answers are written by Google's Gemini service. It receives your question, the latest messages of the same chat, the selected department and passages from the related university documents. Numbers are hidden automatically only in our records, not in the text sent to Google. Your IP address is not passed to Google.",
      },
      {
        tr: "Bu demo Gemini'nin ücretsiz sürümünü kullanıyor. Google'ın şartlarına göre ücretsiz sürüme gönderilen metinler ve yanıtlar Google ürünlerini geliştirmek için kullanılabilir ve Google'ın görevlendirdiği kişiler tarafından okunabilir. Metinler yurt dışında işlenebilir.",
        en: "This demo uses the free version of Gemini. Under Google's terms, texts sent to the free version and the answers may be used to improve Google products and may be read by human reviewers. The texts may be processed abroad.",
      },
    ],
  },
  {
    title: { tr: "Kaydedilmeyen ama kullanılan bilgiler", en: "What is used but not recorded" },
    body: [
      [
        {
          tr: "IP adresiniz: sayfayı size göndermek ve aynı ağdan gelen soruları saymak için kullanılır. Sayaçta adresin kendisi değil, geri çevrilemeyen bir özeti durur; diske yazılmaz. 24 saati dolan sayım silinir, sunucu yeniden başlayınca hepsi silinir.",
          en: "Your IP address: used to send you the page and to count questions coming from the same network. The counter holds an irreversible digest instead of the address itself and is never written to disk. Counts older than 24 hours are deleted, and everything is deleted when the server restarts.",
        },
        {
          tr: "Tarayıcı kimliği: tarayıcınızda üretilen rastgele bir koddur ve kişi başına soru sınırı için aynı biçimde sayılır.",
          en: "Browser ID: a random code created in your browser, counted in the same way for the per-person question limit.",
        },
        {
          tr: "Sohbetin son mesajları: takip sorularını anlayabilmek için sunucunun geçici belleğinde durur, sunucu yeniden başlayınca silinir.",
          en: "The latest messages of your chat: kept in the server's temporary memory so that follow-up questions can be understood, and deleted when the server restarts.",
        },
      ],
    ],
  },
  {
    title: { tr: "Tarayıcınızda ne duruyor", en: "What stays in your browser" },
    body: [
      {
        tr: "Sohbet geçmişiniz (en çok son 50 sohbet), dil, tema ve bölüm seçiminiz ile tarayıcı kimliği yalnızca kendi tarayıcınızda durur. Site çerez kullanmaz. Bir sohbeti geçmişten silmek onu tarayıcınızdan kaldırır; sunucudaki kayıt 90 gün dolunca silinir.",
        en: "Your chat history (up to the last 50 chats), your language, theme and department choices and the browser ID stay only in your own browser. The site does not use cookies. Deleting a chat from the history removes it from your browser; the record on the server is deleted when its 90 days are over.",
      },
    ],
  },
  {
    title: { tr: "Haklarınız", en: "Your rights" },
    body: [
      {
        tr: "6698 sayılı Kişisel Verilerin Korunması Kanunu'nun 11. maddesine göre şunları isteyebilirsiniz:",
        en: "Under Article 11 of the Turkish Personal Data Protection Law (No. 6698) you can ask:",
      },
      [
        {
          tr: "kişisel verinizin işlenip işlenmediğini, neden işlendiğini ve amacına uygun kullanılıp kullanılmadığını öğrenmek,",
          en: "whether your personal data is processed, why, and whether it is used for that purpose;",
        },
        {
          tr: "yurt içinde ya da yurt dışında kimlere aktarıldığını öğrenmek,",
          en: "to whom it is transferred in Türkiye or abroad;",
        },
        {
          tr: "eksik ya da yanlışsa düzeltilmesini, koşulları oluşmuşsa silinmesini ve bunların aktarılan kişilere bildirilmesini istemek,",
          en: "for it to be corrected if incomplete or wrong, or deleted where the conditions are met, and for those who received it to be told;",
        },
        {
          tr: "yalnızca otomatik sistemlerle yapılan analiz sonucunda aleyhinize çıkan bir sonuca itiraz etmek,",
          en: "to object to a result against you that arises only from automated analysis;",
        },
        {
          tr: "kanuna aykırı işleme yüzünden zarara uğrarsanız zararınızın giderilmesini istemek.",
          en: "for compensation if you suffer damage because of unlawful processing.",
        },
      ],
      {
        tr: "Kayıtlarda adınız ya da hesabınız bulunmadığı için, silinmesini istediğiniz soruyu bulabilmemiz adına sorunun metnini ve yaklaşık tarihini yazmanız gerekir.",
        en: "Records contain no name or account, so to let us find a question you want deleted, please include its text and approximate date.",
      },
    ],
  },
];
