import type { DisplayLanguage } from "../types/presentation";

const inFlight = new Map<string, Promise<string>>();

/**
 * Translate an English Bible verse into Tagalog ("tl") or Hiligaynon ("hil")
 * on the fly via the public Google Translate endpoint, deduplicating concurrent
 * requests for the same (verseId, lang) pair.
 */
export async function translateVerseText(
  verseId: number,
  englishText: string,
  targetLang: Exclude<DisplayLanguage, "en">,
): Promise<string> {
  const key = `${targetLang}:${verseId}`;
  const existing = inFlight.get(key);
  if (existing) return existing;

  const job = (async () => {
    const url = `https://translate.googleapis.com/translate_a/single?client=gtx&sl=en&tl=${encodeURIComponent(targetLang)}&dt=t&q=${encodeURIComponent(englishText)}`;
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`Translate HTTP ${response.status}`);
    }
    const data: unknown = await response.json();
    if (!Array.isArray(data) || !Array.isArray(data[0])) {
      throw new Error("Unexpected translate response format");
    }
    const translated = (data[0] as unknown[])
      .map((segment) => (Array.isArray(segment) && typeof segment[0] === "string" ? segment[0] : ""))
      .join("")
      .trim();

    if (!translated) {
      throw new Error("Empty translation returned");
    }
    return translated;
  })();

  inFlight.set(key, job);
  try {
    return await job;
  } finally {
    inFlight.delete(key);
  }
}
