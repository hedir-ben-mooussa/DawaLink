"""Configuration commune aux scripts, lue depuis le fichier .env."""

import os
import sys

from dotenv import load_dotenv

load_dotenv()

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_REST_PORT", "6333"))
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "dawalink_notices_1024")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1024"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "128"))
RAW_DATA_DIR = os.getenv("RAW_DATA_DIR", "data/raw")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


def utf8_console() -> None:
    """Sortie console en UTF-8 : la console Windows (cp1252) ne sait pas écrire « → » ou « — »."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
