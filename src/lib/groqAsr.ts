const BIBLE_PROMPT =
  "Genesis, Exodus, Leviticus, Numbers, Deuteronomy, Joshua, Judges, Ruth, 1 Samuel, 2 Samuel, 1 Kings, 2 Kings, Chronicles, Ezra, Nehemiah, Esther, Job, Psalms, Proverbs, Ecclesiastes, Song of Solomon, Isaiah, Jeremiah, Lamentations, Ezekiel, Daniel, Hosea, Joel, Amos, Obadiah, Jonah, Micah, Nahum, Habakkuk, Zephaniah, Haggai, Zechariah, Malachi, Matthew, Mark, Luke, John, Acts, Romans, 1 Corinthians, 2 Corinthians, Galatians, Ephesians, Philippians, Colossians, 1 Thessalonians, 2 Thessalonians, 1 Timothy, 2 Timothy, Titus, Philemon, Hebrews, James, 1 Peter, 2 Peter, 1 John, 2 John, 3 John, Jude, Revelation, chapter, verse.";

function base64ToBlob(base64: string, mimeType: string): Blob {
  const binary = window.atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new Blob([bytes], { type: mimeType });
}

export class GroqAsrError extends Error {
  status?: number;
  shouldFallback: boolean;

  constructor(message: string, shouldFallback: boolean, status?: number) {
    super(message);
    this.name = "GroqAsrError";
    this.shouldFallback = shouldFallback;
    this.status = status;
  }
}

/**
 * Transcribe a 16 kHz mono WAV speech segment via Groq Cloud `whisper-large-v3-turbo`
 * with a Bible-domain prompt for high accuracy on book names and numbers.
 */
export async function transcribeWithGroqWhisper(
  wavBase64: string,
  apiKey: string,
): Promise<string> {
  const trimmedKey = apiKey.trim();
  if (!trimmedKey) {
    throw new GroqAsrError("Groq API key is missing", false);
  }

  const form = new FormData();
  form.append("file", base64ToBlob(wavBase64, "audio/wav"), "segment.wav");
  form.append("model", "whisper-large-v3-turbo");
  form.append("language", "en");
  form.append("temperature", "0");
  form.append("response_format", "json");
  form.append("prompt", BIBLE_PROMPT);

  let response: Response;
  try {
    response = await fetch(
      "https://api.groq.com/openai/v1/audio/transcriptions",
      {
        method: "POST",
        headers: {
          Authorization: `Bearer ${trimmedKey}`,
        },
        body: form,
      },
    );
  } catch {
    throw new GroqAsrError(
      "Groq Cloud unreachable (offline) — auto-switching to Local Whisper",
      true,
    );
  }

  if (!response.ok) {
    const errText = await response.text().catch(() => "");
    if (response.status === 401) {
      throw new GroqAsrError(
        "Groq API key invalid (401) — check your key in Voice Settings",
        false,
        401,
      );
    }
    if (response.status === 429) {
      throw new GroqAsrError(
        "Groq rate limit reached (429) — auto-switching to Local Whisper",
        true,
        429,
      );
    }
    if (response.status >= 500) {
      throw new GroqAsrError(
        `Groq service error (${response.status}) — auto-switching to Local Whisper`,
        true,
        response.status,
      );
    }
    throw new GroqAsrError(
      `Groq ASR HTTP ${response.status}: ${errText.slice(0, 120)}`,
      false,
      response.status,
    );
  }

  const payload = (await response.json()) as { text?: string };
  return (payload.text ?? "").trim();
}
