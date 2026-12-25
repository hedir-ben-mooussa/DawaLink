"""Backend DawaLink : moteur RAG (recherche hybride, reranking, génération citée) et API FastAPI.

Paquet autonome (aucun import depuis scripts/) pour être conteneurisé seul en S7.

Les modules importent « app.… ». Pour lancer aussi « uvicorn backend.app.main:app » depuis la
racine du dépôt, le dossier backend/ est ajouté au chemin d'import.
"""

import sys
from pathlib import Path

_BACKEND_DIR = str(Path(__file__).resolve().parents[1])
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)
