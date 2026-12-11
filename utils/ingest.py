"""Ingesta de partidos desde JSON o CSV.

CSV: una fila por partido. Columnas fijas: sport, league, home, away, date.
     Momios: columnas  odds:<Mercado>:<Selección>  (ej. odds:Spread:line, odds:1X2:Local).
     Jugadores: columna players con JSON (opcional).
     Cualquier otra columna numérica se usa como estadística de entrada del motor.
"""
import io
import json

import pandas as pd

from models import ENGINES
from models.betting import evaluate

FIXED = ["sport", "league", "home", "away", "date"]


def validate(m):
    """Corre el motor completo: si algo falta o es inválido, levanta un error legible."""
    if m.get("sport") not in ENGINES:
        raise ValueError(f"sport debe ser uno de {list(ENGINES)}, llegó {m.get('sport')!r}")
    for k in ("home", "away", "inputs", "odds"):
        if not m.get(k):
            raise ValueError(f"Falta '{k}' en {m.get('home')} vs {m.get('away')}")
    m.setdefault("players", [])
    m.setdefault("league", "")
    try:
        evaluate(ENGINES[m["sport"]].analyze(m)["rows"])
    except KeyError as e:
        raise ValueError(f"{m['home']} vs {m['away']}: falta el campo {e}") from e
    return m


def from_json(text):
    data = json.loads(text)
    return [validate(m) for m in (data if isinstance(data, list) else [data])]


def from_csv(text):
    out = []
    for r in pd.read_csv(io.StringIO(text), dtype=str).to_dict("records"):
        m = {k: r.get(k, "") for k in FIXED} | {"inputs": {}, "odds": {}, "players": []}
        for k, v in r.items():
            if k in FIXED or pd.isna(v):
                continue
            if k.startswith("odds:"):
                _, g, s = k.split(":", 2)
                m["odds"].setdefault(g, {})[s] = float(v) if s == "line" else v
            elif k == "players":
                m["players"] = json.loads(v)
            else:
                m["inputs"][k] = float(v)
        out.append(validate(m))
    return out


def to_csv(m):
    r = {k: m.get(k, "") for k in FIXED} | m["inputs"]
    r |= {f"odds:{g}:{s}": v for g, sels in m["odds"].items() for s, v in sels.items()}
    r["players"] = json.dumps(m.get("players", []), ensure_ascii=False)
    return pd.DataFrame([r]).to_csv(index=False)
