/** Types de l'API DawaLink, calqués sur backend/app/schemas.py. */

export const MEDICAMENTS = [
  { value: "amoxicilline", label: "Amoxicilline" },
  { value: "ibuprofene", label: "Ibuprofène" },
  { value: "metformine", label: "Metformine" },
  { value: "omeprazole", label: "Oméprazole" },
  { value: "paracetamol", label: "Paracétamol" },
] as const;

export type Medicament = (typeof MEDICAMENTS)[number]["value"];

/** CitationDTO : un extrait cité [index] dans la réponse. */
export interface Citation {
  index: number;
  doc_id: string;
  source: string;
  medicament: string;
  category: string; // "rcp" | "notice"
  rubrique: string;
  page?: number | null;
  content: string;
  rerank_score?: number | null;
}

/** StreamChunkDTO : un événement SSE de POST /api/v1/chat/stream. */
export type StreamEvent =
  | { type: "status"; message: string }
  | { type: "sources"; citations: Citation[] }
  | { type: "token"; content: string }
  | {
      type: "done";
      sources?: Citation[];
      session_id?: string;
      message_id?: string;
      ttft_ms?: number;
      latency_ms?: number;
      total_latency_ms?: number;
      confidence?: number;
      refused?: boolean;
    }
  | { type: "error"; message: string };

export interface QueryRequest {
  question: string;
  medicament?: Medicament;
  session_id?: string;
}

/** Indicateurs d'une réponse. */
export interface AnswerMetrics {
  /** Délai du premier token (serveur si connu, sinon mesuré côté navigateur). */
  ttftMs: number | null;
  /** Recherche + reranking (serveur). */
  retrievalMs: number | null;
  /** Durée totale (serveur si connue, sinon mesurée côté navigateur). */
  totalMs: number | null;
  /** Score moyen du reranker sur les sources. */
  meanScore: number | null;
  /** Meilleur score du reranker (champ confidence du serveur). */
  bestScore: number | null;
  /** true si les durées viennent du navigateur (réponse arrêtée avant done). */
  measuredByClient: boolean;
}

export type MessageStatus = "streaming" | "done" | "stopped" | "error";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  medicament?: Medicament;
  status: MessageStatus;
  /** Étape en cours (« Recherche hybride... »). */
  step?: string;
  citations: Citation[];
  metrics?: AnswerMetrics;
  refused?: boolean;
  error?: string;
}

/** PharmacyStockDTO et AvailabilityDTO. */
export interface PharmacyStock {
  pharmacie_id: number;
  nom: string;
  ville: string;
  adresse?: string | null;
  de_garde: boolean;
  quantite: number;
  disponible: boolean;
  mis_a_jour?: string | null;
}

export interface Availability {
  medicament: Medicament;
  ville?: string | null;
  pharmacies: PharmacyStock[];
  en_stock: number;
  total_unites: number;
}
