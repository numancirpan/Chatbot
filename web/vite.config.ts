import { fileURLToPath, URL } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// Geliştirme ve önizlemede /api istekleri bu adrese iletilir. Böylece tarayıcı tek adres görür,
// canlıdaki Caddy düzeniyle aynı olur ve CORS ayarı gerekmez.
//   ASISTAN_API=https://canli-adres/api npm run dev   -> arayüz yerelde, cevaplar canlı sunucudan
const target = process.env.ASISTAN_API ?? "http://localhost:8000";
const proxy = {
  "/api": { target, changeOrigin: true, rewrite: (path: string) => path.replace(/^\/api/, "") },
};

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  server: { port: 5174, proxy },
  preview: { port: 4174, proxy },
  test: { environment: "jsdom", globals: true, setupFiles: "./tests/setup.ts" },
});
