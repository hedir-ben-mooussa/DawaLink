"use client";

import { useState } from "react";

export const QUESTION_MIN = 3;
export const QUESTION_MAX = 1000;

interface Props {
  isStreaming: boolean;
  onSend: (question: string) => void;
  onStop: () => void;
}

export function ChatInput({ isStreaming, onSend, onStop }: Props) {
  const [value, setValue] = useState("");
  const length = value.trim().length;
  const valid = length >= QUESTION_MIN && length <= QUESTION_MAX;

  function submit() {
    if (!valid || isStreaming) return;
    onSend(value.trim());
    setValue("");
  }

  return (
    <form
      className="flex items-end gap-2"
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
    >
      <label htmlFor="question" className="sr-only">
        Question
      </label>
      <textarea
        id="question"
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            submit();
          }
        }}
        rows={2}
        maxLength={QUESTION_MAX}
        placeholder="Votre question (Entrée pour envoyer, Maj+Entrée pour aller à la ligne)"
        className="min-h-[52px] flex-1 resize-none rounded-xl border border-slate-300 bg-white px-3 py-2.5 text-sm text-slate-800 shadow-sm outline-none transition placeholder:text-slate-400 focus:border-teal-500 focus:ring-2 focus:ring-teal-200"
      />
      {isStreaming ? (
        <button
          type="button"
          onClick={onStop}
          className="flex h-[52px] items-center gap-2 rounded-xl bg-red-600 px-4 text-sm font-semibold text-white shadow-sm transition hover:bg-red-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-red-300"
        >
          <span className="h-3 w-3 rounded-sm bg-white" aria-hidden="true" />
          Stop
        </button>
      ) : (
        <button
          type="submit"
          disabled={!valid}
          className="flex h-[52px] items-center gap-2 rounded-xl bg-teal-600 px-4 text-sm font-semibold text-white shadow-sm transition hover:bg-teal-700 disabled:cursor-not-allowed disabled:bg-slate-300 focus:outline-none focus-visible:ring-2 focus-visible:ring-teal-300"
        >
          Envoyer
        </button>
      )}
    </form>
  );
}
