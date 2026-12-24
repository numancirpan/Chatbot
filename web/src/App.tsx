import { site } from "@/config/site";
import { useI18n } from "@/i18n";

export function App() {
  const { pick } = useI18n();
  return <h1 className="p-6 text-2xl font-bold">{pick(site.welcome.title)}</h1>;
}
