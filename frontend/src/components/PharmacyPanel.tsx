"use client";

import { useEffect, useState } from "react";

import { fetchAvailability, networkErrorMessage } from "@/lib/api";
import { MEDICAMENTS, type Availability, type Medicament } from "@/lib/types";

import { Spinner } from "./Spinner";

type Result = { key: string; data?: Availability; error?: string };

const DATE_FORMAT = new Intl.DateTimeFormat("fr-FR", { dateStyle: "short", timeStyle: "short" });

/** Disponibilité du médicament choisi dans les pharmacies (GET /api/v1/pharmacies/availability). */
export function PharmacyPanel({ medicament }: { medicament: Medicament | undefined }) {
  const [reload, setReload] = useState(0);
  const [result, setResult] = useState<Result | null>(null);
  const key = medicament ? `${medicament}:${reload}` : "";

  useEffect(() => {
    if (!medicament) return;
    const controller = new AbortController();
    fetchAvailability(medicament, controller.signal)
      .then((data) => setResult({ key, data }))
      .catch((error: unknown) => {
        if (!controller.signal.aborted) setResult({ key, error: networkErrorMessage(error) });
      });
    return () => controller.abort();
  }, [medicament, key]);

  const label = MEDICAMENTS.find((m) => m.value === medicament)?.label;
  const current = result?.key === key ? result : null;

  return (
    <section aria-labelledby="pharmacy-title" className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <h2 id="pharmacy-title" className="text-sm font-semibold text-slate-900">
        Disponibilité en pharmacie
      </h2>

      {!medicament && (
        <p className="mt-2 text-sm text-slate-500">
          « Tous les médicaments » est sélectionné : choisissez un médicament dans la liste pour voir son
          stock dans les pharmacies et les pharmacies de garde.
        </p>
      )}

      {medicament && !current && (
        <p className="mt-3 flex items-center gap-2 text-sm text-slate-500">
          <Spinner /> Chargement des stocks…
        </p>
      )}

      {current?.error && (
        <div className="mt-3 rounded-lg bg-red-50 p-3 text-sm text-red-700" role="alert">
          {current.error}
          <button
            type="button"
            onClick={() => setReload((n) => n + 1)}
            className="mt-2 block text-xs font-semibold underline"
          >
            Réessayer
          </button>
        </div>
      )}

      {current?.data && (
        <>
          <p className="mt-1 text-xs text-slate-500">
            {label} : {current.data.en_stock} pharmacie{current.data.en_stock > 1 ? "s" : ""} en stock,{" "}
            {current.data.total_unites} unité{current.data.total_unites > 1 ? "s" : ""}
          </p>
          {current.data.pharmacies.length === 0 ? (
            <p className="mt-3 text-sm text-slate-500">Aucune pharmacie référencée.</p>
          ) : (
            <ul className="mt-3 divide-y divide-slate-100">
              {current.data.pharmacies.map((p) => (
                <li key={p.pharmacie_id} className="flex items-start justify-between gap-3 py-2">
                  <div className="min-w-0">
                    <p className="flex items-center gap-1.5 text-sm font-medium text-slate-800">
                      <span className="truncate">{p.nom}</span>
                      {p.de_garde && (
                        <span className="shrink-0 rounded bg-violet-100 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-violet-800">
                          de garde
                        </span>
                      )}
                    </p>
                    <p className="truncate text-xs text-slate-500">
                      {[p.adresse, p.ville].filter(Boolean).join(", ")}
                      {p.mis_a_jour ? ` · maj ${DATE_FORMAT.format(new Date(p.mis_a_jour))}` : ""}
                    </p>
                  </div>
                  <span
                    className={`shrink-0 rounded-full px-2 py-0.5 text-xs font-semibold ${
                      p.disponible ? "bg-emerald-100 text-emerald-800" : "bg-slate-100 text-slate-500"
                    }`}
                  >
                    {p.disponible ? `${p.quantite} en stock` : "rupture"}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </section>
  );
}
