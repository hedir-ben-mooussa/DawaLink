import { Fragment } from "react";

import type { Citation } from "@/lib/types";

// [1], [2], et aussi [1, 3] ou [2; 4]
const CITATION_RE = /\[(\d+(?:\s*[,;]\s*\d+)*)\]/g;

interface Props {
  text: string;
  citations: Citation[];
  onCite: (citation: Citation) => void;
}

/** Texte de la réponse avec les références [n] transformées en pastilles cliquables. */
export function MessageContent({ text, citations, onCite }: Props) {
  const byIndex = new Map(citations.map((c) => [c.index, c]));
  const parts: React.ReactNode[] = [];
  let last = 0;

  for (const match of text.matchAll(CITATION_RE)) {
    const start = match.index;
    if (start > last) parts.push(text.slice(last, start));
    const indexes = match[1].split(/[,;]/).map((n) => Number(n.trim()));
    parts.push(
      <Fragment key={`c${start}`}>
        {indexes.map((n, i) => {
          const citation = byIndex.get(n);
          if (!citation) {
            return (
              <span key={i} className="text-slate-400">
                [{n}]
              </span>
            );
          }
          return (
            <button
              key={i}
              type="button"
              onClick={() => onCite(citation)}
              title={`${citation.rubrique} — ${citation.source}`}
              aria-label={`Ouvrir la source ${n} : ${citation.rubrique}`}
              className="mx-0.5 inline-flex h-5 min-w-5 -translate-y-px items-center justify-center rounded-full bg-teal-600 px-1.5 align-middle text-[11px] font-semibold text-white transition hover:bg-teal-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-teal-400"
            >
              {n}
            </button>
          );
        })}
      </Fragment>,
    );
    last = start + match[0].length;
  }
  if (last < text.length) parts.push(text.slice(last));

  return <>{parts}</>;
}
