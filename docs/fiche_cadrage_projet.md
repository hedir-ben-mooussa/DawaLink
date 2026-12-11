# Fiche de Cadrage d'Ingénierie — Projet Fédérateur AI-BD_BI
## Spécification du Moteur RAG / Data Intelligent

---

### 1. Fiche d'Identité du Projet

- **Nom du Projet :** `DawaLink — Assistant RAG sur les notices de médicaments`
- **Membres de l'Équipe :**
  1. *Ahmed Abida — Rôle : Lead Backend / MLOps et chef de projet (FastAPI, streaming SSE, tracing Langfuse)*
  2. *Hedir Ben Moussa — Rôle : Lead Infra / Qualité (Docker, PostgreSQL, tests Pytest, CI/CD GitHub Actions, Kubernetes)*
  3. *Nour El Houda Hamdani — Rôle : Lead Frontend (interface Next.js, Source Drawer, UX)*
  4. *Roua Ben Abdallah — Rôle : Lead Data / Retrieval (ingestion, embeddings, recherche hybride, évaluation Ragas)*


- **Lien du Dépôt GitHub :** `https://github.com/[compte]/[depot]`
- **Branche de travail principale :** `main` (protégée : merge uniquement par Pull Request relue et CI verte)

---

### 2. Cadrage du Problème Métier ("Problem-First")

#### 2.1 Persona Cible & Contexte Opérationnel
- **Utilisateur visé :** Pharmacien·ne d'officine (et préparateur·rice) qui conseille les patients au comptoir.
- **Point de douleur majeur (*Pain point*) :** Pour répondre à un patient (« Puis-je prendre ce médicament enceinte ? », « Avec quoi ne faut-il pas l'associer ? », « Quelle dose pour un enfant de 20 kg ? »), le pharmacien doit retrouver la bonne rubrique dans un Résumé des Caractéristiques du Produit (RCP) de 10 à 30 pages ou dans la notice, pendant que le patient attend. La recherche prend plusieurs minutes et le risque d'erreur de lecture est réel.
- **Limite des approches classiques (Pourquoi l'IA générative ?) :** Le patient ne parle pas comme le RCP : « enceinte de 6 mois » vs « troisième trimestre de grossesse », « anti-inflammatoire » vs « AINS », nom commercial vs DCI. Un Ctrl+F ou un Elasticsearch purement lexical rate ces synonymes. À l'inverse, une recherche purement sémantique rate les termes exacts critiques (DCI, dosage « 400 mg », rubrique « 4.6 ») : il faut une **recherche hybride dense + BM25**. Enfin, la réponse doit croiser plusieurs rubriques (posologie, contre-indications, interactions) et être **citée avec la source et la page** pour être vérifiable.

#### 2.2 Proposition de Valeur
Fournir une interface de question-réponse en streaming qui trouve en moins de 3,5 secondes la rubrique pertinente des RCP et notices officielles, synthétise la réponse et **cite chaque affirmation avec le médicament, la rubrique et la page**, avec un score de fidélité Ragas ≥ 0,85 et un refus explicite quand le corpus ne permet pas de conclure.

---

### 3. Données & Volumétrie

- **Source :** Base de données publique des médicaments (ANSM, France) — RCP et notices officielles en français, exportés en PDF.
- **Format des données sources :** `[x] PDF multi-colonnes` `[ ] JSON/CSV` `[ ] Tables relationnelles SQL` `[ ] Markdown` `[ ] Images/Scans` — PDF structurés en rubriques numérotées (4.1 à 4.9), avec tableaux de posologie.
- **Volumétrie initiale (PoC S1-S3) :** `50 médicaments × 2 documents (RCP + notice) = 100 PDF ≈ 1 500 pages ≈ 2 000 chunks` *(estimation, mesurée exactement après l'ingestion en S2)*
- **Volumétrie cible en production :** `≈ 5 000 spécialités × 2 documents = 10 000 PDF ≈ 170 000 chunks` *(estimation)*
- **Fréquence de mise à jour des données :** `[x] Batch quotidien` `[ ] Temps réel / Streaming` `[ ] Statique` — détection des RCP révisés et ré-indexation du seul document modifié.

---

### 4. Architecture Technique & Composants RAG

- **Stratégie de Chunking :** `[x] Recursive Character` `[ ] Semantic Chunking` `[ ] Parent-Document / Hierarchical`
  - Découpage guidé par la structure : séparateurs prioritaires sur les titres de rubriques (« 4.2 Posologie », « 4.6 Grossesse et allaitement »), puis paragraphes, puis phrases. Métadonnées par chunk : `doc_id`, `medicament`, `type_doc` (RCP/notice), `rubrique`, `page`, `chunk_id`, `source`, `date_revision`.
  - *Taille de chunk visée :* `512 tokens` | *Overlap :* `64 tokens` (comparé à 256/32 sur le Golden Dataset en S2)
- **Modèle d'Embeddings :** `BAAI/bge-m3` (Dimension : `1024`) — multilingue, performant en français, open-source, exécutable en local.
- **Recherche lexicale :** `BM25` (vecteurs creux Qdrant avec pondération IDF), fusion avec la recherche dense par **Reciprocal Rank Fusion (RRF)**.
- **Base Vectorielle retenue :** `[x] Qdrant` `[ ] Milvus` `[ ] pgvector`
  - *Justification du choix :* `Vecteurs denses et creux (BM25) dans le même moteur, donc recherche hybride sans second système ; filtrage par métadonnées (médicament, rubrique) pendant la recherche HNSW ; un seul conteneur Docker avec dashboard ; client Python asynchrone. Milvus est surdimensionné pour notre volumétrie et plus lourd à lancer en local ; pgvector n'a pas de BM25 natif.`
- **Reranker (Cross-Encoder) :** `BAAI/bge-reranker-base` (Top-20 hybride → Top-5), comparé en S3 à `BAAI/bge-reranker-v2-m3` (multilingue) sur le Golden Dataset.
- **LLM de Génération :** `Mistral Small via l'API Mistral` (bonne qualité en français), clé dans `.env` ; alternative locale `Mistral-7B-Instruct via Ollama`.

---

### 5. Métriques Quantitatives & SLAs

Mesurées sur un Golden Dataset de 30 questions réelles de pharmacien, chacune avec le document, la rubrique et la page de la bonne réponse.

| Métrique | Définition / Outil | Objectif Cible (KPI) |
| :--- | :--- | :---: |
| **Recall@10 (Retrieval)** | Présence du document de vérité dans le top-10 | $\ge 85\%$ |
| **Recall@5 (après reranking)** | Présence du chunk de vérité dans le top-5 envoyé au LLM | $\ge 80\%$ |
| **Context Recall (Ragas)** | Le contexte récupéré couvre la réponse de référence | $\ge 0.80$ / 1.00 |
| **Faithfulness (Ragas)** | Absence d'hallucinations non sourcées | $\ge 0.85$ / 1.00 |
| **Answer Relevance (Ragas)** | Adéquation directe à la question posée | $\ge 0.80$ / 1.00 |
| **Latence First-Token (TTFT)** | Temps d'affichage du premier token en streaming | $< 800$ ms |
| **Latence E2E P95** | Temps total de complétion de la requête | $< 3.5$ s |

---

### 6. Gestion des Risques & Garde-fous

- **Prévention des Hallucinations :** Injection systématique de la directive : *"Si l'information n'est pas présente dans les extraits ci-dessus, répondez explicitement que le corpus ne permet pas de conclure."* Citation obligatoire (médicament, rubrique, page) pour chaque affirmation ; refus de répondre si le meilleur score du reranker est sous un seuil calibré sur le Golden Dataset ; affichage de la date de révision du RCP et de l'avertissement « ne remplace pas l'avis d'un professionnel de santé ».
- **Données personnelles (PII) :** Le corpus est public. Les questions saisies peuvent contenir des données de patients : masquage des noms, e-mails et téléphones avant journalisation (Langfuse, PostgreSQL), aucune donnée patient conservée.
- **Protection des Secrets :** Utilisation exclusive de variables d'environnement étanches via `.env` (aucun token dans le code source), gabarit `.env.example`, `.env` dans `.gitignore`.
- **Isolation Réseau :** Base vectorielle et base PostgreSQL confinées dans un réseau Docker interne privé ; seule l'API FastAPI est exposée.