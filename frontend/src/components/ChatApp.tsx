"use client";

import { useCallback, useState } from "react";

import { useChatStream } from "@/hooks/useChatStream";
import { MEDICAMENTS, type Citation, type Medicament } from "@/lib/types";

import { AnalyticsBar } from "./AnalyticsBar";
import { ChatInput } from "./ChatInput";
import { ChatWindow } from "./ChatWindow";
import { PharmacyPanel } from "./PharmacyPanel";
import { SourceDrawer } from "./SourceDrawer";

export function ChatApp() {
  const { messages, isStreaming, send, stop, reset } = useChatStream();
  const [medicament, setMedicament] = useState<Medicament | undefined>(undefined);
  const [openCitation, setOpenCitation] = useState<Citation | null>(null);

  const lastAnswer = messages.findLast((m) => m.role === "assistant");
  const closeDrawer = useCallback(() => setOpenCitation(null), []);
  const ask = useCallback((question: string) => void send(question, medicament), [send, medicament]);

  return (
    <div className="flex h-dvh flex-col bg-slate-100">
      <header className="border-b border-slate-200 bg-white">
        <div className="flex items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <div>
            <h1 className="text-lg font-bold text-slate-900">
              Dawa<span className="text-teal-600">Link</span>
            </h1>
            <p className="text-xs text-slate-500">Assistant documentaire pour pharmaciens · RCP et notices</p>
          </div>
          <button
            type="button"
            onClick={reset}
            disabled={messages.length === 0}
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm text-slate-700 transition hover:bg-slate-50 disabled:opacity-40"
          >
            Nouvelle conversation
          </button>
        </div>
        <p
          role="note"
          className="border-t border-amber-200 bg-amber-50 px-4 py-1.5 text-center text-xs font-medium text-amber-900 sm:px-6"
        >
          ⚠ Ne remplace pas l&apos;avis d&apos;un professionnel de santé.
        </p>
      </header>

      <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
        <main className="flex min-h-0 flex-1 flex-col bg-white lg:border-r lg:border-slate-200">
          <AnalyticsBar message={lastAnswer} />
          <ChatWindow messages={messages} onCite={setOpenCitation} onExample={ask} />
          <div className="border-t border-slate-200 bg-white p-3 sm:p-4">
            <ChatInput isStreaming={isStreaming} onSend={ask} onStop={stop} />
          </div>
        </main>

        <aside className="flex w-full shrink-0 flex-col gap-4 overflow-y-auto p-4 lg:w-80">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <label htmlFor="medicament" className="text-sm font-semibold text-slate-900">
              Médicament
            </label>
            <select
              id="medicament"
              value={medicament ?? ""}
              onChange={(e) => setMedicament((e.target.value || undefined) as Medicament | undefined)}
              disabled={isStreaming}
              className="mt-2 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800 outline-none focus:border-teal-500 focus:ring-2 focus:ring-teal-200 disabled:opacity-60"
            >
              <option value="">Tous les médicaments</option>
              {MEDICAMENTS.map((m) => (
                <option key={m.value} value={m.value}>
                  {m.label}
                </option>
              ))}
            </select>
            <p className="mt-2 text-xs text-slate-500">La recherche est limitée aux documents de ce médicament.</p>
          </div>
          <PharmacyPanel medicament={medicament} />
        </aside>
      </div>

      <SourceDrawer citation={openCitation} onClose={closeDrawer} />
    </div>
  );
}
