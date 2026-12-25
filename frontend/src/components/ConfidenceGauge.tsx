/** Jauge 0–1 d'un score du reranker, colorée selon le niveau. */
export function confidenceLevel(score: number): { label: string; bar: string; text: string } {
  if (score >= 0.7) return { label: "élevée", bar: "bg-emerald-500", text: "text-emerald-700" };
  if (score >= 0.4) return { label: "moyenne", bar: "bg-amber-500", text: "text-amber-700" };
  return { label: "faible", bar: "bg-red-500", text: "text-red-700" };
}

export function ConfidenceGauge({ score, label }: { score: number | null | undefined; label: string }) {
  if (score == null) {
    return <span className="text-sm text-slate-400">—</span>;
  }
  const level = confidenceLevel(score);
  const pct = Math.round(Math.min(Math.max(score, 0), 1) * 100);
  return (
    <div className="flex items-center gap-2">
      <div
        className="h-2 w-24 overflow-hidden rounded-full bg-slate-200"
        role="meter"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
      >
        <div className={`h-full rounded-full ${level.bar}`} style={{ width: `${pct}%` }} />
      </div>
      <span className={`text-sm font-semibold tabular-nums ${level.text}`}>{pct} %</span>
      <span className="text-xs text-slate-500">{level.label}</span>
    </div>
  );
}
