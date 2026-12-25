import { formatMs } from "@/lib/api";
import type { ChatMessage } from "@/lib/types";

import { ConfidenceGauge } from "./ConfidenceGauge";
import { Spinner } from "./Spinner";

/** Indicateurs de la dernière réponse : TTFT, latence totale, confiance (score moyen du reranker). */
export function AnalyticsBar({ message }: { message: ChatMessage | undefined }) {
  const metrics = message?.metrics;
  const streaming = message?.status === "streaming";

  return (
    <section
      aria-label="Indicateurs de la dernière réponse"
      className="flex flex-wrap items-center gap-x-6 gap-y-2 border-b border-slate-200 bg-slate-50 px-4 py-2.5 text-sm sm:px-6"
    >
      <Stat label="Premier token (TTFT)" value={streaming ? null : formatMs(metrics?.ttftMs)} />
      <Stat
        label="Latence totale"
        value={streaming ? null : formatMs(metrics?.totalMs)}
        hint={metrics?.retrievalMs != null ? `dont recherche ${formatMs(metrics.retrievalMs)}` : undefined}
      />
      <div className="flex flex-col">
        <span className="text-[11px] uppercase tracking-wide text-slate-500">
          Confiance (score moyen du reranker)
        </span>
        <ConfidenceGauge score={metrics?.meanScore} label="Confiance moyenne" />
      </div>
      {metrics?.measuredByClient && (
        <span className="text-xs text-amber-700">Réponse incomplète : durées mesurées dans le navigateur.</span>
      )}
    </section>
  );
}

function Stat({ label, value, hint }: { label: string; value: string | null; hint?: string }) {
  return (
    <div className="flex flex-col">
      <span className="text-[11px] uppercase tracking-wide text-slate-500">{label}</span>
      <span className="flex items-baseline gap-2 font-semibold tabular-nums text-slate-800">
        {value === null ? <Spinner className="my-0.5 h-4 w-4 text-teal-600" /> : value}
        {hint && <span className="text-xs font-normal text-slate-500">{hint}</span>}
      </span>
    </div>
  );
}
