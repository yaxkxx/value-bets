"""Props de jugadores.

Proyección = promedio de temporada × ajuste del partido de hoy:
  NBA     posesiones esperadas / ritmo propio del equipo
  NFL     puntos proyectados del equipo / su promedio de puntos
  Fútbol  goles esperados (λ) del equipo / su promedio de goles
"N+" (milestone): normal con corrección de continuidad, P(X ≥ N) = 1 − Φ(N − 0.5).
Anotar (TD / gol): Poisson, P(≥1) = 1 − e^(−λ).
"""
import math

from . import basketball, nfl, soccer
from .common import norm_cdf, row


def scales(sport, inputs):
    if sport == "Básquetbol":
        _, _, poss = basketball.project(inputs)
        return {"home": poss / inputs["home_pace"], "away": poss / inputs["away_pace"]}
    if sport == "NFL":
        h, a, _ = nfl.expected_points(inputs)
        return {"home": h / inputs["home_pf"], "away": a / inputs["away_pf"]}
    lam_h, lam_a, gf_h, gf_a, *_ = soccer.expected_goals(inputs)
    return {"home": lam_h / gf_h, "away": lam_a / gf_a}


def prob(p, scale):
    """Probabilidad del modelo y proyección para un prop."""
    proj = p["avg"] * scale
    if p.get("rel") is None:  # anotar al menos una vez
        return 1 - math.exp(-proj), proj
    sd = max(1.1 * math.sqrt(proj), p["rel"] * proj, 0.5)
    return 1 - norm_cdf(p["target"] - 0.5, proj, sd), proj


def prop_rows(props, scale, home, away):
    """Filas para betting.evaluate + tabla para mostrar (incluye las que aún no tienen momio)."""
    rows, view = [], []
    for p in props:
        pr, proj = prob(p, scale[p["side"]])
        sel = p["player"] if p.get("rel") is None else f"{p['player']} {p['target']:g}+"
        rows.append(row(p["market"], sel, pr, p.get("odds", ""), devig=False))
        view.append({"Jugador": p["player"], "Equipo": home if p["side"] == "home" else away,
                     "Mercado": p["market"], "Selección": sel,
                     "Línea": "≥1" if p.get("rel") is None else f"{p['target']:g}+",
                     "Promedio": p["avg"], "Proyección hoy": round(proj, 2), "Prob. modelo": pr,
                     "Momio justo": 1 / pr if pr > 0 else float("inf"), "Momio casa": p.get("odds", "")})
    return rows, view
