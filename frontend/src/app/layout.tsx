import type { Metadata } from "next";

import "./globals.css";

export const metadata: Metadata = {
  title: "DawaLink — Assistant RCP et notices",
  description: "Réponses citées sur les RCP et notices de médicaments, pour les pharmaciens.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="fr" className="h-full antialiased">
      <body className="min-h-full">{children}</body>
    </html>
  );
}
