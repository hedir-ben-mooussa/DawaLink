CREATE TABLE IF NOT EXISTS pharmacie (
    id        SERIAL PRIMARY KEY,
    nom       TEXT NOT NULL,
    ville     TEXT NOT NULL,
    adresse   TEXT,
    de_garde  BOOLEAN DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS stock (
    pharmacie_id  INTEGER REFERENCES pharmacie(id) ON DELETE CASCADE,
    medicament    TEXT NOT NULL,
    quantite      INTEGER NOT NULL CHECK (quantite >= 0),
    mis_a_jour    TIMESTAMP DEFAULT NOW(),
    PRIMARY KEY (pharmacie_id, medicament)
);
