// TEK AYAR DOSYASI. Başka bir üniversite bu arayüzü kullanmak isterse yalnızca burayı değiştirir:
// ad, logo, bölüm, metinler, örnek sorular ve renkler. Bileşenlerin içinde üniversiteye özel
// hiçbir şey yazmaz. Renkler değişince `npm test` kontrastın WCAG AA'yı karşıladığını denetler.

export type Language = "tr" | "en";
export type Localized = Record<Language, string>;

/** Bir temanın renkleri. Her biri aynı adla CSS değişkeni olur (ör. userBubble -> --user-bubble). */
export interface Palette {
  background: string;
  foreground: string;
  mutedForeground: string;
  sidebar: string;
  card: string;
  border: string;
  primary: string;
  primaryForeground: string;
  link: string;
  userBubble: string;
  userBubbleForeground: string;
  tag: string;
  tagForeground: string;
  notice: string;
  noticeForeground: string;
  noticeBorder: string;
  destructive: string;
  destructiveForeground: string;
  /** Karşılama ekranının renkli alanı ve çizimi. */
  hero: string;
  heroForeground: string;
  heroMuted: string;
  heroAccent: string;
  sceneFar: string;
  sceneMid: string;
  sceneGround: string;
  sceneTree: string;
  sceneRoof: string;
  sceneWall: string;
  sceneWindow: string;
}

export interface SampleQuestion {
  question: Localized;
  /** Yalnızca bu bölümler seçiliyken gösterilir (cevabı o bölümün belgesinde). Yoksa her bölümde gösterilir. */
  programs?: string[];
}

export interface Program {
  value: string;
  label: Localized;
  /** Seçim listesindeki başlığı (site.faculties). Yoksa bölüm başlıksız durur. */
  faculty?: string;
  /** Verisi hazırlanan ama kendi testini geçmemiş bölüm: listede durur, öğrenciye gösterilmez. */
  closed?: true;
}

export interface SiteConfig {
  university: Localized;
  assistantName: Localized;
  /** Logo dosyasının adresi (ör. "/logo.svg", dosya web/public içinde). null: karşılama ekranındaki bina simge olur. */
  logoUrl: string | null;
  /**
   * Üst çubuktaki bölüm listesi. value, sunucuya program_scope olarak gider (core/intents.py'deki adlar);
   * boş değer bölüm seçmeden sormaktır, bot gerekirse bölümü sorar.
   */
  programs: Program[];
  /** Seçim listesindeki fakülte başlıkları, bu sırayla. */
  faculties: Record<string, Localized>;
  /** Öğrenci başka bölüm seçmediyse açılışta seçili gelen bölümün value değeri. */
  defaultProgram: string;
  defaultLanguage: Language;
  welcome: { title: Localized; body: Localized };
  sampleQuestions: SampleQuestion[];
  colors: { light: Palette; dark: Palette };
}

export const site: SiteConfig = {
  university: { tr: "Düzce Üniversitesi", en: "Düzce University" },
  assistantName: { tr: "Bilgi Asistanı", en: "Information Assistant" },
  logoUrl: null,
  programs: [
    { value: "bilgisayar_muhendisligi", faculty: "muhendislik", label: { tr: "Bilgisayar Mühendisliği", en: "Computer Engineering" } },
    { value: "biyomedikal_muhendisligi", faculty: "muhendislik", label: { tr: "Biyomedikal Mühendisliği", en: "Biomedical Engineering" } },
    { value: "cevre_muhendisligi", faculty: "muhendislik", label: { tr: "Çevre Mühendisliği", en: "Environmental Engineering" } },
    { value: "elektrik_elektronik_muhendisligi", faculty: "muhendislik", label: { tr: "Elektrik-Elektronik Mühendisliği", en: "Electrical and Electronics Engineering" } },
    { value: "endustri_muhendisligi", faculty: "muhendislik", label: { tr: "Endüstri Mühendisliği", en: "Industrial Engineering" } },
    { value: "insaat_muhendisligi", faculty: "muhendislik", label: { tr: "İnşaat Mühendisliği", en: "Civil Engineering" } },
    { value: "makine_muhendisligi", faculty: "muhendislik", label: { tr: "Makine Mühendisliği", en: "Mechanical Engineering" } },
    { value: "mekatronik_muhendisligi", faculty: "muhendislik", label: { tr: "Mekatronik Mühendisliği", en: "Mechatronics Engineering" } },
    { value: "isletme", faculty: "isletme", label: { tr: "İşletme", en: "Business Administration" } },
    { value: "saglik_yonetimi", faculty: "isletme", label: { tr: "Sağlık Yönetimi", en: "Health Management" } },
    { value: "sigortacilik_ve_sosyal_guvenlik", faculty: "isletme", label: { tr: "Sigortacılık ve Sosyal Güvenlik", en: "Insurance and Social Security" } },
    { value: "uluslararasi_ticaret_ve_finansman", faculty: "isletme", label: { tr: "Uluslararası Ticaret ve Finansman", en: "International Trade and Finance" }, closed: true },
    { value: "yonetim_bilisim_sistemleri", faculty: "isletme", label: { tr: "Yönetim Bilişim Sistemleri", en: "Management Information Systems" } },
    { value: "agac_isleri_endustri_muhendisligi", faculty: "orman", label: { tr: "Ağaç İşleri Endüstri Mühendisliği", en: "Wood Products Industrial Engineering" } },
    { value: "orman_endustri_muhendisligi", faculty: "orman", label: { tr: "Orman Endüstri Mühendisliği", en: "Forest Industry Engineering" } },
    { value: "orman_muhendisligi", faculty: "orman", label: { tr: "Orman Mühendisliği", en: "Forest Engineering" } },
    { value: "peyzaj_mimarligi", faculty: "orman", label: { tr: "Peyzaj Mimarlığı", en: "Landscape Architecture" } },
    { value: "gorsel_iletisim_tasarimi", faculty: "sanat", label: { tr: "Görsel İletişim Tasarımı", en: "Visual Communication Design" } },
    { value: "heykel", faculty: "sanat", label: { tr: "Heykel", en: "Sculpture" }, closed: true },
    { value: "mimarlik", faculty: "sanat", label: { tr: "Mimarlık", en: "Architecture" } },
    { value: "muzik", faculty: "sanat", label: { tr: "Müzik", en: "Music" } },
    { value: "radyo_televizyon_ve_sinema", faculty: "sanat", label: { tr: "Radyo, Televizyon ve Sinema", en: "Radio, Television and Cinema" } },
    { value: "resim", faculty: "sanat", label: { tr: "Resim", en: "Painting" } },
    { value: "sahne_sanatlari", faculty: "sanat", label: { tr: "Sahne Sanatları", en: "Performing Arts" } },
    { value: "", label: { tr: "Bölüm seçmeden", en: "No department" } },
  ],
  faculties: {
    muhendislik: { tr: "Mühendislik Fakültesi", en: "Faculty of Engineering" },
    isletme: { tr: "İşletme Fakültesi", en: "Faculty of Business Administration" },
    orman: { tr: "Orman Fakültesi", en: "Faculty of Forestry" },
    sanat: { tr: "Sanat, Tasarım ve Mimarlık Fakültesi", en: "Faculty of Art, Design and Architecture" },
  },
  defaultProgram: "bilgisayar_muhendisligi",
  defaultLanguage: "tr",
  welcome: {
    title: { tr: "Ne öğrenmek istiyorsunuz?", en: "What would you like to know?" },
    body: {
      tr: "Yanıtı resmî belgelerden bulur, hangi belgeden aldığımızı gösteririz.",
      en: "We look for the answer in official documents and show you which one it came from.",
    },
  },
  // Hepsinin yanıtı bugünkü belgelerde var. Yeni bölüm açılınca kendi belgelerinden soru eklenebilir;
  // eklenmezse o bölümde bütün üniversite için geçerli olanlar gösterilir.
  sampleQuestions: [
    {
      programs: ["bilgisayar_muhendisligi"],
      question: { tr: "Zorunlu staj kaç iş günü?", en: "How many working days is the compulsory internship?" },
    },
    {
      programs: ["bilgisayar_muhendisligi"],
      question: { tr: "Staj raporunu ne zamana kadar yüklemeliyim?", en: "When do I have to upload the internship report?" },
    },
    {
      programs: ["makine_muhendisligi"],
      question: { tr: "Staj başvurusunu ne zamana kadar bitirmeliyim?", en: "When do I have to complete my internship application?" },
    },
    {
      programs: ["makine_muhendisligi"],
      question: { tr: "Dönem içinde staj yapabilir miyim?", en: "Can I do my internship during the semester?" },
    },
    {
      programs: ["elektrik_elektronik_muhendisligi"],
      question: { tr: "Toplam kaç gün staj yapmam gerekiyor?", en: "How many days of internship do I have to do in total?" },
    },
    {
      programs: ["elektrik_elektronik_muhendisligi"],
      question: { tr: "Dönem içinde staj yapabilir miyim?", en: "Can I do my internship during the semester?" },
    },
    {
      programs: ["endustri_muhendisligi"],
      question: { tr: "Kaç AKTS ile mezun oluyorum?", en: "How many ECTS do I need to graduate?" },
    },
    {
      programs: ["endustri_muhendisligi"],
      question: { tr: "Çift anadal için ortalamam en az kaç olmalı?", en: "What is the minimum GPA for a double major?" },
    },
    {
      programs: ["mekatronik_muhendisligi"],
      question: { tr: "Mezun olmak için toplam kaç AKTS gerekiyor?", en: "How many ECTS in total do I need to graduate?" },
    },
    {
      programs: ["mekatronik_muhendisligi"],
      question: { tr: "Tek çift ders sınavının mazereti var mı?", en: "Is there a make-up for the single/double course exam?" },
    },
    {
      programs: ["biyomedikal_muhendisligi"],
      question: { tr: "Toplam kaç iş günü staj yapacağım?", en: "How many working days of internship will I do in total?" },
    },
    {
      programs: ["biyomedikal_muhendisligi"],
      question: { tr: "Dönem içinde staj yapabilir miyim?", en: "Can I do my internship during the semester?" },
    },
    {
      programs: ["cevre_muhendisligi"],
      question: { tr: "Stajım kaç gün sürecek?", en: "How many days will my internship last?" },
    },
    {
      programs: ["cevre_muhendisligi"],
      question: { tr: "Staj başvurusunu nereden yapıyorum?", en: "Where do I apply for the internship?" },
    },
    {
      programs: ["insaat_muhendisligi"],
      question: { tr: "Yaz stajı başvurusunu nereden yapıyorum?", en: "Where do I apply for the summer internship?" },
    },
    {
      programs: ["insaat_muhendisligi"],
      question: { tr: "Mezuniyet dilekçemi nereye teslim edeceğim?", en: "Where do I submit my graduation petition?" },
    },
    {
      question: { tr: "Yaz okulunda en fazla kaç AKTS alabilirim?", en: "How many ECTS can I take in summer school?" },
    },
    {
      question: { tr: "Çift anadala başvurmak için ortalamam kaç olmalı?", en: "What GPA do I need to apply for a double major?" },
    },
    {
      question: { tr: "Ders kaydında danışman onayı gerekiyor mu?", en: "Do I need my advisor's approval for course registration?" },
    },
    {
      question: {
        tr: "Başka üniversiteden yaz okulu dersi alabilir miyim?",
        en: "Can I take summer school courses at another university?",
      },
    },
  ],
  colors: {
    light: {
      background: "#ffffff",
      foreground: "#10263d",
      mutedForeground: "#52657a",
      sidebar: "#f1f5f9",
      card: "#ffffff",
      border: "#d5dfe9",
      primary: "#003368",
      primaryForeground: "#ffffff",
      link: "#1463b0",
      userBubble: "#dfeaf6",
      userBubbleForeground: "#10263d",
      tag: "#e2f6f6",
      tagForeground: "#0b5e63",
      notice: "#fff4d9",
      noticeForeground: "#6f4800",
      noticeBorder: "#e8cf95",
      destructive: "#b3261e",
      destructiveForeground: "#ffffff",
      hero: "#003368",
      heroForeground: "#ffffff",
      heroMuted: "#d7e6f4",
      heroAccent: "#31c9ca",
      sceneFar: "#0d4a8a",
      sceneMid: "#1771c7",
      sceneGround: "#31c9ca",
      sceneTree: "#0b6b8f",
      sceneRoof: "#cfe6f5",
      sceneWall: "#003368",
      sceneWindow: "#f7c96b",
    },
    dark: {
      background: "#0b1a2b",
      foreground: "#e9f0f7",
      mutedForeground: "#a9bccf",
      sidebar: "#0f2237",
      card: "#12273d",
      border: "#274059",
      primary: "#5ad6d6",
      primaryForeground: "#062033",
      link: "#7fd8e0",
      userBubble: "#1c4068",
      userBubbleForeground: "#f2f7fc",
      tag: "#143f49",
      tagForeground: "#8fe6e6",
      notice: "#2e2a1a",
      noticeForeground: "#f3d58c",
      noticeBorder: "#5c4e23",
      destructive: "#f2a39c",
      destructiveForeground: "#3b0a06",
      hero: "#0f2b4a",
      heroForeground: "#ffffff",
      heroMuted: "#cfe0f0",
      heroAccent: "#5ad6d6",
      sceneFar: "#143a63",
      sceneMid: "#1b5590",
      sceneGround: "#1d7f87",
      sceneTree: "#0c4a5c",
      sceneRoof: "#8fb4cf",
      sceneWall: "#0a1f38",
      sceneWindow: "#f7c96b",
    },
  },
};

/** Öğrencinin seçebildiği bölümler; testi geçmemiş olanlar yok. */
export const openPrograms = site.programs.filter((program) => !program.closed);

const SHOWN_QUESTIONS = 4;

/** Karşılama ekranındaki sorular: önce seçili bölümün kendi soruları, kalan yere herkes için geçerli olanlar. */
export function sampleQuestionsFor(program: string): SampleQuestion[] {
  const own = site.sampleQuestions.filter((item) => item.programs?.includes(program));
  const general = site.sampleQuestions.filter((item) => !item.programs);
  return [...own, ...general].slice(0, SHOWN_QUESTIONS);
}
