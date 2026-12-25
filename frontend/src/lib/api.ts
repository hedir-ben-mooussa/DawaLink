import type { Availability, Citation, Medicament } from "./types";

/** URL du backend FastAPI (voir .env.local.example). */
export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/+$/, "");

export const CHAT_STREAM_URL = `${API_URL}/api/v1/chat/stream`;

/** Message lisible pour une erreur réseau ou HTTP, sans détail technique. */
export function networkErrorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  if (error instanceof TypeError) {
    return `Impossible de joindre le serveur (${API_URL}). Vérifiez que le backend est lancé.`;
  }
  return "Une erreur inattendue est survenue. Réessayez.";
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/** Transforme une réponse HTTP en erreur, avec le « detail » de FastAPI s'il existe. */
export async function errorFromResponse(response: Response): Promise<ApiError> {
  let detail = "";
  try {
    const body: unknown = await response.json();
    if (body && typeof body === "object" && "detail" in body) {
      const value = (body as { detail: unknown }).detail;
      if (typeof value === "string") detail = value;
      // 422 de FastAPI : liste d'erreurs de validation
      else if (Array.isArray(value)) {
        detail = value
          .map((item) => (item && typeof item === "object" && "msg" in item ? String(item.msg) : ""))
          .filter(Boolean)
          .join(" ; ");
      }
    }
  } catch {
    // corps non JSON : on garde le code HTTP seul
  }
  if (response.status === 422) {
    return new ApiError(`Requête refusée par le serveur${detail ? ` : ${detail}` : "."}`, 422);
  }
  return new ApiError(
    `Le serveur a répondu HTTP ${response.status}${detail ? ` : ${detail}` : "."}`,
    response.status,
  );
}

export async function fetchAvailability(
  medicament: Medicament,
  signal?: AbortSignal,
): Promise<Availability> {
  const url = `${API_URL}/api/v1/pharmacies/availability?medicament=${encodeURIComponent(medicament)}`;
  const response = await fetch(url, { signal, headers: { Accept: "application/json" } });
  if (!response.ok) throw await errorFromResponse(response);
  return (await response.json()) as Availability;
}

/** Score moyen du reranker sur les sources qui en ont un. */
export function meanRerankScore(citations: Citation[]): number | null {
  const scores = citations
    .map((c) => c.rerank_score)
    .filter((s): s is number => typeof s === "number");
  if (scores.length === 0) return null;
  return scores.reduce((a, b) => a + b, 0) / scores.length;
}

export function categoryLabel(category: string): string {
  if (category === "rcp") return "RCP";
  if (category === "notice") return "Notice";
  return category;
}

export function formatMs(ms: number | null | undefined): string {
  if (ms == null) return "—";
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
}
