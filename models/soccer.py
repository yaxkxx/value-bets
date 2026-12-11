"""Fútbol: Poisson bivariado con corrección Dixon-Coles (1997)."""
import math

import numpy as np

from .common import pct, row

LABELS = {
    "league_avg_goals": "Prom. goles liga (por equipo/partido)",
    "home_gf": "Local: goles anotados/PJ", "home_ga": "Local: goles recibidos/PJ",
    "away_gf": "Visita: goles anotados/PJ", "away_ga": "Visita: goles recibidos/PJ",
    "home_xg": "Local: xG/PJ (0 = n/d)", "home_xga": "Local: xGA/PJ (0 = n/d)",
    "away_xg": "Visita: xG/PJ (0 = n/d)", "away_xga": "Visita: xGA/PJ (0 = n/d)",
    "xg_weight": "Peso del xG vs goles (0-1)", "home_adv": "Factor localía (×λ local, ÷λ visita)",
    "rho": "ρ Dixon-Coles (típico -0.05 a -0.15)",
}
PLAYER_COLS = ["name", "side", "xg90", "minutes", "odds"]


def _blend(goals, xg, w):
    return w * xg + (1 - w) * goals if xg and xg > 0 else goals


def expected_goals(i):
    """λ local y visita con fuerza ataque × debilidad defensiva rival, relativo al promedio de liga."""
    avg, w, ha = i["league_avg_goals"], i.get("xg_weight", 0.6), i.get("home_adv", 1.0)
    gf_h = _blend(i["home_gf"], i.get("home_xg", 0), w)
    ga_h = _blend(i["home_ga"], i.get("home_xga", 0), w)
    gf_a = _blend(i["away_gf"], i.get("away_xg", 0), w)
    ga_a = _blend(i["away_ga"], i.get("away_xga", 0), w)
    lam_h = (gf_h / avg) * (ga_a / avg) * avg * ha
    lam_a = (gf_a / avg) * (ga_h / avg) * avg / ha
    return lam_h, lam_a, gf_h, gf_a, ga_h, ga_a


def score_matrix(lam_h, lam_a, rho=-0.1, max_goals=10):
    """P(local=i, visita=j). Poisson independiente con ajuste τ de Dixon-Coles en 0-0, 1-0, 0-1, 1-1."""
    k = np.arange(max_goals + 1)
    fact = np.array([math.factorial(x) for x in k], dtype=float)
    m = np.outer(np.exp(-lam_h) * lam_h ** k / fact, np.exp(-lam_a) * lam_a ** k / fact)
    m[0, 0] *= 1 - lam_h * lam_a * rho
    m[0, 1] *= 1 + lam_h * rho
    m[1, 0] *= 1 + lam_a * rho
    m[1, 1] *= 1 - rho
    m = m.clip(min=0)
    return m / m.sum()


def market_probs(m, lines=(1.5, 2.5, 3.5)):
    n = m.shape[0]
    h, d, a = np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()
    btts = 1 - m[0, :].sum() - m[:, 0].sum() + m[0, 0]
    goals = np.add.outer(np.arange(n), np.arange(n))
    probs = {
        "1X2": {"Local": h, "Empate": d, "Visita": a},
        "Doble Oportunidad": {"1X": h + d, "X2": d + a, "12": h + a},
        "Ambos Anotan": {"Sí": btts, "No": 1 - btts},
    }
    for line in lines:
        probs[f"Over/Under {line}"] = {"Over": m[goals > line].sum(), "Under": m[goals < line].sum()}
    return probs


def analyze(match):
    i = match["inputs"]
    lam_h, lam_a, gf_h, gf_a, ga_h, ga_a = expected_goals(i)
    m = score_matrix(lam_h, lam_a, i.get("rho", -0.1))
    extra = {float(g.split()[-1]) for g in match["odds"] if g.startswith("Over/Under ")}
    probs = market_probs(m, sorted({1.5, 2.5, 3.5} | extra))
    rows = [row(g, s, probs[g][s], o, tot=2 if g == "Doble Oportunidad" else 1)
            for g, sels in match["odds"].items() for s, o in sels.items() if s in probs.get(g, {})]
    for p in match.get("players", []):
        lam, base = (lam_h, gf_h) if p["side"] in ("home", "local") else (lam_a, gf_a)
        # xG/90 del jugador escalado por cuánto se espera que produzca su equipo hoy vs su promedio
        mu = p["xg90"] * p["minutes"] / 90 * lam / base
        rows.append(row("Anotador (cualquier momento)", p["name"], 1 - math.exp(-mu), p["odds"], devig=False))

    top = np.unravel_index(m.argmax(), m.shape)
    avg = i["league_avg_goals"]
    xg = lambda side, key: i.get(f"{side}_{key}") or i[f"{side}_{'gf' if key == 'xg' else 'ga'}"]
    radar = {
        "categories": ["Ataque (goles)", "Ataque (xG)", "Defensa (goles)", "Defensa (xGA)", "Goles proyectados"],
        "home": [i["home_gf"] / avg * 100, xg("home", "xg") / avg * 100, avg / i["home_ga"] * 100,
                 avg / xg("home", "xga") * 100, lam_h / avg * 100],
        "away": [i["away_gf"] / avg * 100, xg("away", "xg") / avg * 100, avg / i["away_ga"] * 100,
                 avg / xg("away", "xga") * 100, lam_a / avg * 100],
    }
    summary = {
        "Goles esperados (λ)": f"{lam_h:.2f} – {lam_a:.2f}",
        "Gana local": pct(probs["1X2"]["Local"]),
        "Empate": pct(probs["1X2"]["Empate"]),
        "Gana visita": pct(probs["1X2"]["Visita"]),
        "Marcador más probable": f"{top[0]}-{top[1]} ({pct(m[top])})",
        "Over 2.5 · BTTS": f"{pct(probs['Over/Under 2.5']['Over'])} · {pct(probs['Ambos Anotan']['Sí'])}",
    }
    return {"rows": rows, "summary": summary, "matrix": m[:6, :6], "full": m, "radar": radar}
