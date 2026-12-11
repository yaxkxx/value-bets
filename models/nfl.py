"""NFL: Monte Carlo por series ofensivas (drives) + eficiencia (puntos y EPA/play)."""
import numpy as np

from .betting import fair_american
from .common import line_rows, pct, resolve_ties, row

LABELS = {
    "league_ppg": "Prom. puntos liga (por equipo)",
    "home_pf": "Local: puntos a favor/PJ", "home_pa": "Local: puntos en contra/PJ",
    "away_pf": "Visita: puntos a favor/PJ", "away_pa": "Visita: puntos en contra/PJ",
    "home_off_epa": "Local: EPA/play ofensivo", "home_def_epa": "Local: EPA/play permitido",
    "away_off_epa": "Visita: EPA/play ofensivo", "away_def_epa": "Visita: EPA/play permitido",
    "home_pace": "Local: jugadas ofensivas/PJ", "away_pace": "Visita: jugadas ofensivas/PJ",
    "hfa": "Ventaja de localía (pts)", "epa_weight": "Peso EPA vs puntos (0-1)",
    "plays_per_drive": "Jugadas por serie",
}
PLAYER_COLS = ["name", "side", "rz_share", "odds"]
TD_SHARE = 0.76  # fracción de puntos NFL que vienen de TD (resto ≈ FG)
N_SIMS = 10_000


def expected_points(i):
    plays = (i["home_pace"] + i["away_pace"]) / 2
    w, lg, hfa = i.get("epa_weight", 0.5), i["league_ppg"], i.get("hfa", 1.5)
    # estimador por puntos: promedio de lo que anota el equipo y lo que permite el rival
    s_h, s_a = (i["home_pf"] + i["away_pa"]) / 2, (i["away_pf"] + i["home_pa"]) / 2
    # estimador por eficiencia: EPA del duelo (ofensa + defensa rival) × jugadas sobre el promedio de liga
    e_h = lg + plays * (i["home_off_epa"] + i["away_def_epa"])
    e_a = lg + plays * (i["away_off_epa"] + i["home_def_epa"])
    return w * e_h + (1 - w) * s_h + hfa / 2, w * e_a + (1 - w) * s_a - hfa / 2, plays


def simulate(mu_h, mu_a, plays, plays_per_drive=5.7, n=N_SIMS, seed=7):
    rng = np.random.default_rng(seed)
    drives_mu = plays / plays_per_drive
    drives = rng.poisson(drives_mu, n).clip(6)  # mismas series para ambos: el ritmo correlaciona marcadores

    def team(mu):
        p_td = min(TD_SHARE * mu / 6.94 / drives_mu, 0.6)
        p_fg = min((1 - TD_SHARE) * mu / 3 / drives_mu, 0.9 - p_td)
        td = rng.binomial(drives, p_td)
        fg = rng.binomial(drives - td, p_fg / (1 - p_td))
        return 7 * td - rng.binomial(td, 0.06) + 3 * fg, td  # 6% de PAT fallados

    h, td_h = team(mu_h)
    a, td_a = team(mu_a)
    resolve_ties(h, a, rng, 0, 3)  # tiempo extra: ganador 50/50 con gol de campo
    return h, a, td_h, td_a


def analyze(match):
    i = match["inputs"]
    mu_h, mu_a, plays = expected_points(i)
    h, a, td_h, td_a = simulate(mu_h, mu_a, plays, i.get("plays_per_drive", 5.7))
    margin, total = h - a, h + a
    rows = line_rows(margin, total, match["odds"])
    for p in match.get("players", []):
        tds = td_h if p["side"] in ("home", "local") else td_a
        # cada TD del equipo es suyo con prob = su participación en oportunidades de zona roja
        prob = (1 - (1 - p["rz_share"]) ** tds).mean()
        rows.append(row("TD anytime", p["name"], prob, p["odds"], devig=False))

    ph = (margin > 0).mean()
    sp, tl = match["odds"].get("Spread", {}).get("line"), match["odds"].get("Total", {}).get("line")
    lg = i["league_ppg"]
    team = lambda s: [i[f"{s}_pf"] / lg * 100, lg / i[f"{s}_pa"] * 100, 100 + i[f"{s}_off_epa"] * 400,
                      100 - i[f"{s}_def_epa"] * 400, i[f"{s}_pace"] / plays * 100]
    radar = {"categories": ["Puntos a favor", "Defensa (pts)", "EPA ofensivo", "EPA defensivo", "Ritmo"],
             "home": team("home"), "away": team("away")}
    if not any(i[f"{s}_{k}_epa"] for s in ("home", "away") for k in ("off", "def")):  # sin EPA: ejes vacíos fuera
        radar = {k: [v[0], v[1], v[4]] for k, v in radar.items()}
    return {
        "rows": rows,
        "summary": {
            "Marcador proyectado": f"{h.mean():.1f} – {a.mean():.1f}",
            "Spread justo (local)": f"{-margin.mean():+.1f}",
            "Total justo": f"{np.median(total):.1f}",
            "Prob. local (ML justo)": f"{pct(ph)} ({fair_american(ph):+d})",
        },
        "margin": margin, "total": total,
        "lines": {"spread": None if sp is None else -float(sp), "total": None if tl is None else float(tl)},
        "radar": radar,
    }
