"""Garde-fou : aucun test du backend n'ouvre de connexion réseau vers l'extérieur.

Les connexions locales restent permises (la boucle asyncio de Windows utilise une paire de
sockets sur 127.0.0.1) ; tout le reste (API Mistral, Hugging Face…) lève une erreur.
"""

import socket

import pytest

LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    original_connect = socket.socket.connect

    def guarded_connect(self, address):
        host = address[0] if isinstance(address, tuple) else address
        if host not in LOCAL_HOSTS:
            raise RuntimeError(f"Accès réseau interdit pendant les tests : {address!r}")
        return original_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
