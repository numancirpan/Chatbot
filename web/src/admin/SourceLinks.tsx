/** Kayıttaki belge adresleri. http(s) dışındaki adresler (javascript: gibi) bağlantı yapılmaz. */
export function SourceLinks({ urls }: { urls: string[] }) {
  return (
    <ul className="text-sm">
      {urls
        .filter((url) => /^https?:\/\//.test(url))
        .map((url) => (
          <li key={url}>
            <a href={url} target="_blank" rel="noreferrer" className="break-all text-link underline">
              {url}
            </a>
          </li>
        ))}
    </ul>
  );
}
