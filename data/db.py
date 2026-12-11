"""Almacenamiento local SQLite: partidos (JSON) y picks."""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
DB_PATH = HERE / "bets.db"
STATUSES = ["Pendiente", "Ganada", "Perdida", "Push"]


def _conn():
    c = sqlite3.connect(DB_PATH)
    c.execute("CREATE TABLE IF NOT EXISTS matches (id INTEGER PRIMARY KEY, sport TEXT, payload TEXT)")
    c.execute("""CREATE TABLE IF NOT EXISTS picks (id INTEGER PRIMARY KEY, created TEXT, sport TEXT, match TEXT,
                 market TEXT, selection TEXT, odds REAL, stake REAL, p_model REAL, ev REAL,
                 status TEXT DEFAULT 'Pendiente')""")
    return c


def list_matches(sport=None):
    with _conn() as c:
        q = "SELECT id, payload FROM matches" + (" WHERE sport = ?" if sport else "") + " ORDER BY id"
        return [{**json.loads(p), "id": i} for i, p in c.execute(q, (sport,) if sport else ())]


def save_match(m):
    """Inserta (sin id) o actualiza (con id). Devuelve el id."""
    payload = json.dumps({k: v for k, v in m.items() if k != "id"}, ensure_ascii=False)
    with _conn() as c:
        if m.get("id"):
            c.execute("UPDATE matches SET sport = ?, payload = ? WHERE id = ?", (m["sport"], payload, m["id"]))
            return m["id"]
        return c.execute("INSERT INTO matches (sport, payload) VALUES (?, ?)", (m["sport"], payload)).lastrowid


def delete_match(match_id):
    with _conn() as c:
        c.execute("DELETE FROM matches WHERE id = ?", (match_id,))


def add_pick(sport, match, market, selection, odds, stake, p_model, ev):
    with _conn() as c:
        c.execute("INSERT INTO picks (created, sport, match, market, selection, odds, stake, p_model, ev) "
                  "VALUES (?,?,?,?,?,?,?,?,?)",
                  (datetime.now().strftime("%Y-%m-%d %H:%M"), sport, match, market, selection,
                   float(odds), float(stake), float(p_model), float(ev)))


def list_picks():
    with _conn() as c:
        df = pd.read_sql("SELECT * FROM picks ORDER BY id", c)
    df["profit"] = 0.0
    df.loc[df.status == "Ganada", "profit"] = df.stake * (df.odds - 1)
    df.loc[df.status == "Perdida", "profit"] = -df.stake
    return df


def set_status(pick_id, status):
    assert status in STATUSES
    with _conn() as c:
        c.execute("UPDATE picks SET status = ? WHERE id = ?", (status, int(pick_id)))


def delete_pick(pick_id):
    with _conn() as c:
        c.execute("DELETE FROM picks WHERE id = ?", (int(pick_id),))
