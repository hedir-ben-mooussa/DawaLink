"use client";

import { useEffect, useRef } from "react";

import { categoryLabel } from "@/lib/api";
import { MEDICAMENTS, type Citation } from "@/lib/types";

import { ConfidenceGauge } from "./ConfidenceGauge";

interface Props {
  citation: Citation | null;
  onClose: () => void;
}

function medicamentLabel(value: string): string {
  return MEDICAMENTS.find((m) => m.value === value)?.label ?? value;
}

/** Volet latéral : texte complet de l'extrait cité et ses métadonnées. */
export function SourceDrawer({ citation, onClose }: Props) {
  const closeRef = useRef<HTMLButtonElement>(null);
  const open = citation !== null;

  useEffect(() => {
    if (!open) return;
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!citation) return null;

  return (
    <div className="fixed inset-0 z-40 flex justify-end">
      <button
        type="button"
        aria-label="Fermer la source"
        onClick={onClose}
        className="absolute inset-0 cursor-default bg-slate-900/30"
      />
      <aside
        role="dialog"
        aria-modal="true"
        aria-labelledby="source-title"
        className="relative flex h-full w-full max-w-lg flex-col bg-white shadow-2xl"
      >
        <header className="flex items-start justify-between gap-3 border-b border-slate-200 px-5 py-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wide text-teal-700">Source [{citation.index}]</p>
            <h2 id="source-title" className="mt-1 text-base font-semibold text-slate-900">
              {citation.rubrique}
            </h2>
          </div>
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-500 transition hover:bg-slate-100 hover:text-slate-800"
            aria-label="Fermer"
          >
            <svg viewBox="0 0 20 20" className="h-5 w-5" fill="currentColor" aria-hidden="true">
              <path d="M5.3 5.3a1 1 0 0 1 1.4 0L10 8.6l3.3-3.3a1 1 0 1 1 1.4 1.4L11.4 10l3.3 3.3a1 1 0 0 1-1.4 1.4L10 11.4l-3.3 3.3a1 1 0 0 1-1.4-1.4L8.6 10 5.3 6.7a1 1 0 0 1 0-1.4Z" />
            </svg>
          </button>
        </header>

        <dl className="grid grid-cols-2 gap-x-4 gap-y-3 border-b border-slate-200 px-5 py-4 text-sm">
          <div>
            <dt className="text-xs text-slate-500">Médicament</dt>
            <dd className="font-medium text-slate-800">{medicamentLabel(citation.medicament)}</dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Document</dt>
            <dd>
              <span
                className={`rounded px-1.5 py-0.5 text-xs font-semibold ${
                  citation.category === "rcp" ? "bg-indigo-100 text-indigo-800" : "bg-sky-100 text-sky-800"
                }`}
              >
                {categoryLabel(citation.category)}
              </span>{" "}
              <span className="text-slate-600">{citation.source}</span>
            </dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Page</dt>
            <dd className="font-medium text-slate-800">{citation.page ?? "—"}</dd>
          </div>
          {citation.rerank_score != null && (
            <div>
              <dt className="text-xs text-slate-500">Score du reranker</dt>
              <dd>
                <ConfidenceGauge score={citation.rerank_score} label="Score du reranker" />
              </dd>
            </div>
          )}
        </dl>

        <div className="flex-1 overflow-y-auto px-5 py-4">
          <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Extrait complet</p>
          <p className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">{citation.content}</p>
        </div>
      </aside>
    </div>
  );
}
