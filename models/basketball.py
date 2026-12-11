"""Básquetbol: modelo de posesiones (Pace × ORtg/DRtg) + Monte Carlo normal bivariado."""
import numpy as np

from .betting import fair_american
from .common import line_rows, norm_cdf, pct, resolve_ties, row

LABELS = {
    "league_pace": "Pace liga", "league_ortg": "ORtg liga",
    "home_pace": "Local: Pace", "away_pace": "Visita: Pace",
    "home_ortg": "Local: ORtg", "home_drtg": "Local: DRtg",
    "away_ortg": "Visita: ORtg", "away_drtg": "Visita: DRtg",
    "hca": "Ventaja de localía (pts)",
    "home_inj": "Local: pts netos perdidos por bajas", "away_inj": "Visita: pts netos perdidos por bajas",
    "margin_sd": "Desv. estándar del margen", "total_sd": "Desv. estándar del total",
    "minutes": "Minutos reglamentarios (48 NBA / 40 FIBA)",
}
PLAYER_COLS = ["name", "side", "avg_pts", "sd", "line", "over", "under"]
N_SIMS = 10_000


def project(i):
    """Puntos esperados: posesiones × eficiencia ajustada al rival (método multiplicativo de Oliver)."""
    poss = i["home_pace"] * i["away_pace"] / i["league_pace"]
    pts_h = poss * i["home_ortg"] * i["away_drtg"] / i["league_ortg"] / 100
    pts_a = poss * i["away_ortg"] * i["home_drtg"] / i["league_ortg"] / 100
    hca, inj_h, inj_a = i.get("hca", 0), i.get("home_inj", 0), i.get("away_inj", 0)
    # localía y bajas son puntos netos de margen: mitad en ataque propio, mitad en defensa
    pts_h += hca / 2 - inj_h / 2 + inj_a / 2
    pts_a += -hca / 2 + inj_h / 2 - inj_a / 2
    return pts_h, pts_a, poss


def simulate(mu_h, mu_a, margin_sd, total_sd, minutes, n=N_SIMS, seed=7):
    rng = np.random.default_rng(seed)
    var = (margin_sd ** 2 + total_sd ** 2) / 4
    cov = (total_sd ** 2 - margin_sd ** 2) / 4
    s = rng.multivariate_normal([mu_h, mu_a], [[var, cov], [cov, var]], n).round().astype(int)
    h, a = s[:, 0].copy(), s[:, 1].copy()
    resolve_ties(h, a, rng, round((mu_h + mu_a) / 2 * 5 / minutes), 2)  # prórroga de 5 min
    return h, a


def analyze(match):
    i = match["inputs"]
    mu_h, mu_a, poss = project(i)
    h, a = simulate(mu_h, mu_a, i["margin_sd"], i["total_sd"], i.get("minutes", 48))
    margin, total = h - a, h + a
    rows = line_rows(margin, total, match["odds"])
    players = []
    for p in match.get("players", []):
        pace = i["home_pace"] if p["side"] in ("home", "local") else i["away_pace"]
        proj = p["avg_pts"] * poss / pace  # más posesiones que su promedio = más tiros
        p_over = 1 - norm_cdf(p["line"], proj, p["sd"])
        g = f"Puntos {p['name']} {p['line']:g}"
        rows += [row(g, "Over", p_over, p["over"]), row(g, "Under", 1 - p_over, p["under"])]
        players.append({"name": p["name"], "proj": proj, "sd": p["sd"], "line": p["line"]})

    ph = (margin > 0).mean()
    sp, tl = match["odds"].get("Spread", {}).get("line"), match["odds"].get("Total", {}).get("line")
    team = lambda s: [i[f"{s}_ortg"] / i["league_ortg"] * 100, i["league_ortg"] / i[f"{s}_drtg"] * 100,
                      i[f"{s}_pace"] / i["league_pace"] * 100,
                      100 + (i[f"{s}_ortg"] - i[f"{s}_drtg"]) * 2]
    return {
        "rows": rows,
        "summary": {
            "Marcador proyectado": f"{mu_h:.1f} – {mu_a:.1f}",
            "Posesiones": f"{poss:.1f}",
            "Spread justo (local)": f"{mu_a - mu_h:+.1f}",
            "Total justo": f"{mu_h + mu_a:.1f}",
            "Prob. local (ML justo)": f"{pct(ph)} ({fair_american(ph):+d})",
        },
        "margin": margin, "total": total, "players": players,
        "lines": {"spread": None if sp is None else -float(sp), "total": None if tl is None else float(tl)},
        "radar": {"categories": ["Ataque (ORtg)", "Defensa (DRtg)", "Ritmo", "Net Rating"],
                  "home": team("home"), "away": team("away")},
    }
