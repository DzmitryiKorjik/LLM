import sqlite3
from datetime import datetime
from pathlib import Path
import json

"""
Étape 4 — Mémoire utilisateur avec SQLite

Objectif : persister les séances pour pouvoir détecter des **patterns dans le temps** (ex : 3 séances "dur" d'affilée → signal de démotivation chronique).

Pourquoi SQLite ?
-  Aucune installation (intégré à Python)
-  1 seul fichier `.db` portable
-  Suffisant pour un MVP
-  Pas pour la haute concurrence (en prod : PostgreSQL)

4.1 Création de la base
"""

DB_PATH = "coach.db"

def init_db():
    """Crée la table des séances si elle n'existe pas."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS seances (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            sport TEXT NOT NULL,
            duree_min INTEGER NOT NULL,
            ressenti TEXT NOT NULL,
            sentiment TEXT,
            signaux_faibles TEXT,
            ton_utilise TEXT,
            message_genere TEXT,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()
    print(f" Base initialisée : {DB_PATH}")

init_db()

def enregistrer_seance(user_id: str, sport: str, duree_min: int, ressenti: str,
                       sentiment: str = None, signaux: list = None,
                       ton: str = None, message: str = None) -> int:
    """Enregistre une séance et renvoie son ID."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.execute("""
        INSERT INTO seances
        (user_id, sport, duree_min, ressenti, sentiment, signaux_faibles, ton_utilise, message_genere, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        user_id, sport, duree_min, ressenti,
        sentiment, json.dumps(signaux or []), ton, message,
        datetime.utcnow().isoformat()
    ))
    seance_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return seance_id

def historique_utilisateur(user_id: str, limite: int = 5) -> list[dict]:
    """Renvoie les N dernières séances d'un utilisateur (les plus récentes en premier)."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT * FROM seances
        WHERE user_id = ?
        ORDER BY created_at DESC
        LIMIT ?
    """, (user_id, limite)).fetchall()
    conn.close()

    seances = []
    for r in rows:
        d = dict(r)
        d["signaux_faibles"] = json.loads(d["signaux_faibles"]) if d["signaux_faibles"] else []
        seances.append(d)
    return seances

def compter_seances(user_id: str) -> int:
    conn = sqlite3.connect(DB_PATH)
    n = conn.execute("SELECT COUNT(*) FROM seances WHERE user_id = ?", (user_id,)).fetchone()[0]
    conn.close()
    return n