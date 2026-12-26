import { Fragment, type ReactNode } from "react";

import type { Citation } from "@/lib/types";

// [1], [2], [1, 3] ou [2; 4], et les suites [1][4][5] (un seul groupe insécable).
const CITATION_RE = /(?:\[\d+(?:\s*[,;]\s*\d+)*\])+/g;
// Ponctuation collée aux pastilles : « contre-indiquée [1][4]. » ne coupe pas avant le point.
const TRAILING_PUNCT_RE = /^[.,;:!?)»]+/;
// Élément de liste : « - », « * », « • » ou « 1. » / « 1) » suivi d'un espace.
const BULLET_RE = /^\s*[-*•]\s+(.*)$/;
const ORDERED_RE = /^\s*\d+[.)]\s+(.*)$/;
// Titre Markdown (le prompt les interdit, mais on ne les affiche pas bruts) : rendu en gras.
const HEADING_RE = /^\s*#{1,6}\s+(.*)$/;

type Block =
  | { kind: "paragraph"; lines: string[] }
  | { kind: "list"; ordered: boolean; items: string[] };

interface Props {
  text: string;
  citations: Citation[];
  onCite: (citation: Citation) => void;
  /** Réponse en cours : une étoile isolée en fin de texte est le début d'un « ** » à venir. */
  streaming?: boolean;
}

/**
 * Texte de la réponse avec un Markdown minimal : **gras**, listes à puces ou numérotées, paragraphes.
 * Les références [n] deviennent des pastilles cliquables. Rendu en éléments React (pas de HTML brut).
 * Pendant le streaming, un « ** » pas encore fermé met la suite en gras sans afficher les étoiles.
 */
export function MessageContent({ text, citations, onCite, streaming = false }: Props) {
  const byIndex = new Map(citations.map((c) => [c.index, c]));
  const source = streaming ? text.replace(/(^|[^*])\*$/, "$1") : text;
  const blocks = parseBlocks(source);
  const inline = (value: string, key: string) => renderInline(value, byIndex, onCite, key);

  return (
    <>
      {blocks.map((block, b) => {
        if (block.kind === "list") {
          const Tag = block.ordered ? "ol" : "ul";
          return (
            <Tag
              key={b}
              className={`my-1.5 space-y-1 whitespace-normal pl-5 first:mt-0 last:mb-0 ${
                block.ordered ? "list-decimal" : "list-disc"
              }`}
            >
              {block.items.map((item, i) => (
                <li key={i} className="pl-0.5 marker:text-slate-400">
                  {inline(item, `${b}-${i}`)}
                </li>
              ))}
            </Tag>
          );
        }
        return (
          <p key={b} className="my-1.5 first:mt-0 last:mb-0">
            {block.lines.map((line, i) => (
              <Fragment key={i}>
                {i > 0 && "\n"}
                {inline(line, `${b}-${i}`)}
              </Fragment>
            ))}
          </p>
        );
      })}
    </>
  );
}

/** Découpe en paragraphes (séparés par une ligne vide) et en listes (lignes consécutives à puces). */
export function parseBlocks(text: string): Block[] {
  const blocks: Block[] = [];
  let paragraph: string[] = [];

  const flush = () => {
    if (paragraph.length) blocks.push({ kind: "paragraph", lines: paragraph });
    paragraph = [];
  };

  for (const raw of text.split("\n")) {
    const line = raw.trimEnd();
    const bullet = BULLET_RE.exec(line);
    const ordered = bullet ? null : ORDERED_RE.exec(line);
    const item = bullet ?? ordered;
    if (item) {
      flush();
      const last = blocks.at(-1);
      const isOrdered = ordered !== null;
      if (last?.kind === "list" && last.ordered === isOrdered) last.items.push(item[1]);
      else blocks.push({ kind: "list", ordered: isOrdered, items: [item[1]] });
      continue;
    }
    if (!line.trim()) {
      flush();
      continue;
    }
    const heading = HEADING_RE.exec(line);
    paragraph.push(heading ? `**${heading[1].replaceAll("**", "")}**` : line);
  }
  flush();
  return blocks;
}

/** Gras (**…**, y compris non fermé) puis pastilles de citation dans chaque segment. */
function renderInline(
  text: string,
  byIndex: Map<number, Citation>,
  onCite: (citation: Citation) => void,
  key: string,
): ReactNode[] {
  // Segments pairs : texte normal ; impairs : gras. Un « ** » final non fermé laisse un segment
  // impair en dernier : la suite reste en gras, sans étoiles visibles.
  return text.split("**").flatMap((segment, i): ReactNode[] => {
    if (!segment) return [];
    const nodes = renderCitations(segment, byIndex, onCite, `${key}-${i}`);
    return i % 2 === 1
      ? [
          <strong key={`${key}-${i}`} className="font-semibold text-slate-900">
            {nodes}
          </strong>,
        ]
      : nodes;
  });
}

function renderCitations(
  text: string,
  byIndex: Map<number, Citation>,
  onCite: (citation: Citation) => void,
  key: string,
): ReactNode[] {
  const parts: ReactNode[] = [];
  let last = 0;

  for (const match of text.matchAll(CITATION_RE)) {
    const start = match.index;
    if (start < last) continue; // déjà absorbée avec la ponctuation d'une citation précédente
    if (start > last) parts.push(text.slice(last, start));
    const indexes = Array.from(match[0].matchAll(/\d+/g), (m) => Number(m[0]));
    const end = start + match[0].length;
    const punct = TRAILING_PUNCT_RE.exec(text.slice(end))?.[0] ?? "";
    parts.push(
      <span key={`${key}-c${start}`} className="whitespace-nowrap">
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
        {punct}
      </span>,
    );
    last = end + punct.length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}
