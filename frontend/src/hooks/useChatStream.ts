"use client";

import { EventStreamContentType, fetchEventSource } from "@microsoft/fetch-event-source";
import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError, CHAT_STREAM_URL, errorFromResponse, meanRerankScore, networkErrorMessage } from "@/lib/api";
import type {
  AnswerMetrics,
  ChatMessage,
  Citation,
  Medicament,
  MessageStatus,
  QueryRequest,
  StreamEvent,
} from "@/lib/types";

/** Cadence de rafraîchissement de la réponse affichée (les tokens arrivent bien plus vite). */
export const FLUSH_INTERVAL_MS = 50;

type Patch = Partial<ChatMessage>;

/**
 * Conversation en streaming avec POST /api/v1/chat/stream (Server-Sent Events).
 *
 * - événements gérés : status, sources, token, done, error ;
 * - les tokens s'accumulent dans un tampon (useRef) recopié dans l'état toutes les
 *   FLUSH_INTERVAL_MS : un rendu par intervalle, pas un par token ;
 * - stop() coupe la connexion tout de suite (AbortController) : le serveur arrête la
 *   génération et enregistre la réponse partielle (statut « interrupted ») ;
 * - pas de reconnexion automatique : une question = une requête.
 */
export function useChatStream() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);

  const controllerRef = useRef<AbortController | null>(null);
  const activeIdRef = useRef<string | null>(null);
  const bufferRef = useRef("");
  const flushedLengthRef = useRef(0);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const citationsRef = useRef<Citation[]>([]);
  const timingRef = useRef<{ start: number; firstToken: number | null }>({ start: 0, firstToken: null });
  const sessionIdRef = useRef<string | undefined>(undefined);
  const counterRef = useRef(0);

  const patch = useCallback((id: string, update: Patch) => {
    setMessages((prev) => prev.map((m) => (m.id === id ? { ...m, ...update } : m)));
  }, []);

  /** Recopie le tampon de tokens dans le message, seulement s'il a changé. */
  const flush = useCallback(() => {
    const id = activeIdRef.current;
    if (!id) return;
    const text = bufferRef.current;
    if (text.length === flushedLengthRef.current) return;
    flushedLengthRef.current = text.length;
    patch(id, { content: text });
  }, [patch]);

  const stopTimer = useCallback(() => {
    if (timerRef.current !== null) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  /** Indicateurs mesurés dans le navigateur (réponse arrêtée ou en erreur, sans événement done). */
  const clientMetrics = useCallback((): AnswerMetrics => {
    const { start, firstToken } = timingRef.current;
    const score = meanRerankScore(citationsRef.current);
    return {
      ttftMs: firstToken === null ? null : firstToken - start,
      retrievalMs: null,
      totalMs: performance.now() - start,
      meanScore: score,
      bestScore: null,
      measuredByClient: true,
    };
  }, []);

  /** Termine la réponse en cours (une seule fois). */
  const finish = useCallback(
    (status: MessageStatus, extra: Patch = {}) => {
      const id = activeIdRef.current;
      if (!id) return;
      flush();
      stopTimer();
      activeIdRef.current = null;
      controllerRef.current = null;
      patch(id, { status, step: undefined, ...extra });
      setIsStreaming(false);
    },
    [flush, patch, stopTimer],
  );

  const handleEvent = useCallback(
    (id: string, event: StreamEvent) => {
      switch (event.type) {
        case "status":
          patch(id, { step: event.message });
          break;
        case "sources":
          citationsRef.current = event.citations;
          patch(id, { citations: event.citations });
          break;
        case "token":
          if (timingRef.current.firstToken === null) timingRef.current.firstToken = performance.now();
          bufferRef.current += event.content;
          break;
        case "done": {
          if (event.session_id) sessionIdRef.current = event.session_id;
          const citations = event.sources && event.sources.length > 0 ? event.sources : citationsRef.current;
          citationsRef.current = citations;
          const client = clientMetrics();
          finish("done", {
            citations,
            refused: event.refused ?? false,
            metrics: {
              ttftMs: event.ttft_ms ?? client.ttftMs,
              retrievalMs: event.latency_ms ?? null,
              totalMs: event.total_latency_ms ?? client.totalMs,
              meanScore: meanRerankScore(citations),
              bestScore: event.confidence ?? null,
              measuredByClient: event.total_latency_ms == null,
            },
          });
          break;
        }
        case "error":
          finish("error", { error: event.message, metrics: clientMetrics() });
          break;
      }
    },
    [clientMetrics, finish, patch],
  );

  const send = useCallback(
    async (question: string, medicament?: Medicament) => {
      const text = question.trim();
      if (!text || controllerRef.current) return;

      counterRef.current += 1;
      const userId = `u${counterRef.current}`;
      const assistantId = `a${counterRef.current}`;
      setMessages((prev) => [
        ...prev,
        { id: userId, role: "user", content: text, medicament, status: "done", citations: [] },
        {
          id: assistantId,
          role: "assistant",
          content: "",
          medicament,
          status: "streaming",
          step: "Connexion au serveur...",
          citations: [],
        },
      ]);

      const controller = new AbortController();
      controllerRef.current = controller;
      activeIdRef.current = assistantId;
      bufferRef.current = "";
      flushedLengthRef.current = 0;
      citationsRef.current = [];
      timingRef.current = { start: performance.now(), firstToken: null };
      setIsStreaming(true);
      stopTimer();
      timerRef.current = setInterval(flush, FLUSH_INTERVAL_MS);

      const body: QueryRequest = { question: text, medicament, session_id: sessionIdRef.current };
      let settled = false; // done ou error reçu

      try {
        await fetchEventSource(CHAT_STREAM_URL, {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: EventStreamContentType },
          body: JSON.stringify(body),
          signal: controller.signal,
          // Sinon la bibliothèque coupe et rouvre le flux (donc renvoie la question) quand l'onglet est masqué
          openWhenHidden: true,
          async onopen(response) {
            const type = response.headers.get("content-type") ?? "";
            if (response.ok && type.startsWith(EventStreamContentType)) return;
            if (!response.ok) throw await errorFromResponse(response);
            throw new ApiError("Réponse inattendue du serveur (pas de flux SSE).");
          },
          onmessage(message) {
            if (!message.data) return; // ping de sse-starlette
            let event: StreamEvent;
            try {
              event = JSON.parse(message.data) as StreamEvent;
            } catch {
              return;
            }
            if (event.type === "done" || event.type === "error") settled = true;
            handleEvent(assistantId, event);
          },
          onclose() {
            if (!settled) throw new ApiError("La connexion a été coupée avant la fin de la réponse.");
          },
          onerror(error) {
            throw error; // pas de nouvelle tentative
          },
        });
      } catch (error) {
        if (controller.signal.aborted) return; // Stop : déjà traité par stop()
        finish("error", { error: networkErrorMessage(error), metrics: clientMetrics() });
      }
    },
    [clientMetrics, finish, flush, handleEvent, stopTimer],
  );

  /** Bouton Stop : coupe la connexion immédiatement et garde la réponse partielle. */
  const stop = useCallback(() => {
    const controller = controllerRef.current;
    if (!controller) return;
    controller.abort();
    finish("stopped", { metrics: clientMetrics() });
  }, [clientMetrics, finish]);

  /** Nouvelle conversation (oublie le session_id). */
  const reset = useCallback(() => {
    controllerRef.current?.abort();
    finish("stopped");
    sessionIdRef.current = undefined;
    setMessages([]);
  }, [finish]);

  // Démontage : on ferme la connexion et le minuteur.
  useEffect(
    () => () => {
      controllerRef.current?.abort();
      stopTimer();
    },
    [stopTimer],
  );

  return { messages, isStreaming, send, stop, reset };
}
