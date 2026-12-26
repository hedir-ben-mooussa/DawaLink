import { memo } from "react";

import { categoryLabel } from "@/lib/api";
import type { ChatMessage, Citation } from "@/lib/types";

import { MessageContent } from "./MessageContent";
import { Spinner } from "./Spinner";

interface Props {
  message: ChatMessage;
  onCite: (citation: Citation) => void;
}

/** Une bulle. memo : pendant le streaming, seule la bulle en cours est re-rendue. */
export const MessageBubble = memo(function MessageBubble({ message, onCite }: Props) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[80%] whitespace-pre-wrap rounded-2xl rounded-br-md bg-teal-600 px-4 py-2.5 text-white shadow-sm">
          {message.content}
        </div>
      </div>
    );
  }

  const streaming = message.status === "streaming";
  const waiting = streaming && message.content === "";

  return (
    <div className="flex justify-start" aria-busy={streaming}>
      <div className="max-w-[85%] rounded-2xl rounded-bl-md border border-slate-200 bg-white px-4 py-3 text-slate-800 shadow-sm">
        {streaming && message.step && (
          <p className="mb-2 flex items-center gap-2 text-xs font-medium text-teal-700" role="status">
            <Spinner className="h-3.5 w-3.5" />
            {message.step}
          </p>
        )}

        {!waiting && (
          <div className="whitespace-pre-wrap leading-relaxed">
            <MessageContent
              text={message.content}
              citations={message.citations}
              onCite={onCite}
              streaming={streaming}
            />
            {streaming && <span className="typing-cursor" aria-hidden="true" />}
          </div>
        )}

        {message.status === "stopped" && (
          <p className="mt-2 text-xs font-medium text-amber-700">
            Génération arrêtée{message.content ? " : réponse partielle." : "."}
          </p>
        )}
        {message.status === "error" && message.error && (
          <p className="mt-2 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700" role="alert">
            {message.error}
          </p>
        )}
        {message.refused && (
          <p className="mt-2 text-xs text-slate-500">
            Les documents disponibles ne permettent pas de répondre avec certitude.
          </p>
        )}

        {message.citations.length > 0 && !waiting && (
          <div className="mt-3 flex flex-wrap gap-1.5 border-t border-slate-100 pt-2.5">
            {message.citations.map((c) => (
              <button
                key={c.index}
                type="button"
                onClick={() => onCite(c)}
                className="rounded-md border border-slate-200 bg-slate-50 px-2 py-1 text-left text-xs text-slate-600 transition hover:border-teal-300 hover:bg-teal-50"
              >
                <span className="font-semibold text-teal-700">[{c.index}]</span>{" "}
                {categoryLabel(c.category)} · {c.rubrique.split(" ").slice(0, 6).join(" ")}
                {c.page ? ` · p.${c.page}` : ""}
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
});
