"use client";

import { useEffect, useRef } from "react";

import type { ChatMessage, Citation } from "@/lib/types";

import { MessageBubble } from "./MessageBubble";

const EXAMPLES = [
  "L'ibuprofène est-il autorisé pendant la grossesse ?",
  "Quelle est la dose maximale de paracétamol chez l'adulte et chez l'insuffisant hépatique ?",
  "Faut-il arrêter la metformine avant une injection de produit de contraste iodé ?",
];

interface Props {
  messages: ChatMessage[];
  onCite: (citation: Citation) => void;
  onExample: (question: string) => void;
}

export function ChatWindow({ messages, onCite, onExample }: Props) {
  const endRef = useRef<HTMLDivElement>(null);
  const last = messages.at(-1);

  // Suit la réponse en cours de frappe
  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [messages.length, last?.content.length, last?.status]);

  if (messages.length === 0) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center gap-4 p-8 text-center">
        <h2 className="text-lg font-semibold text-slate-800">Posez une question sur un médicament</h2>
        <p className="max-w-md text-sm text-slate-500">
          Les réponses s&apos;appuient sur les RCP et notices officiels ; chaque affirmation cite sa source.
        </p>
        <div className="flex w-full max-w-xl flex-col gap-2">
          {EXAMPLES.map((q) => (
            <button
              key={q}
              type="button"
              onClick={() => onExample(q)}
              className="rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-left text-sm text-slate-700 transition hover:border-teal-300 hover:bg-teal-50"
            >
              {q}
            </button>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-1 flex-col gap-4 overflow-y-auto p-4 sm:p-6" aria-live="polite">
      {messages.map((m) => (
        <MessageBubble key={m.id} message={m} onCite={onCite} />
      ))}
      <div ref={endRef} />
    </div>
  );
}
