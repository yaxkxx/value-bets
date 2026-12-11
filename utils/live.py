"""Partidos reales desde los endpoints públicos de ESPN (sin API key). Momios de DraftKings vía ESPN.

Fútbol : goles a favor/en contra por partido de la tabla de la liga (sin xG: ESPN no lo publica).
NFL    : puntos a favor/en contra de la tabla (sin EPA: ESPN no lo publica; el modelo usa solo puntos).
NBA    : Pace/ORtg/DRtg calculados de las estadísticas de temporada:
         posesiones = FGA − OREB + TOV + 0.44·FTA ; ORtg = pts/poss·100 ; DRtg = pts permitidos/poss·100
"""
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

from models.betting import parse_odds

SITE = "https://site.api.espn.com/apis/site/v2/sports"
STAND = "https://site.api.espn.com/apis/v2/sports"
SOCCER = {"LaLiga": "esp.1", "Premier League": "eng.1", "Champions League": "uefa.champions", "Liga MX": "mex.1"}
SHRINK = 3  # partidos "fantasma" de promedio de liga: evita que 2-3 partidos raros dominen la fuerza del equipo


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.load(r)


def _clean(x):
    x = str(x or "").strip().upper()
    x = "+100" if x == "EVEN" else x
    try:
        parse_odds(x)
        return x
    except (ValueError, IndexError):
        return None


def _side(d):
    return (d or {}).get("close") or (d or {}).get("open") or {}


def parse_odds_block(o, soccer=False):
    """Bloque 'odds' de ESPN → formato de la app. Omite mercados sin precio válido."""
    o = o or {}
    out = {}
    ml = o.get("moneyline") or {}
    h, d, a = (_clean(_side(ml.get(s)).get("odds")) for s in ("home", "draw", "away"))
    tt = o.get("total") or {}
    ov, un = _side(tt.get("over")), _side(tt.get("under"))
    total = None
    if ov.get("line") and _clean(ov.get("odds")) and _clean(un.get("odds")):
        total = float(ov["line"].lstrip("ouOU")), _clean(ov["odds"]), _clean(un["odds"])
    if soccer:
        if h and d and a:
            out["1X2"] = {"Local": h, "Empate": d, "Visita": a}
        if total:
            out[f"Over/Under {total[0]:g}"] = {"Over": total[1], "Under": total[2]}
        return out
    if h and a:
        out["Moneyline"] = {"Local": h, "Visita": a}
    ps = o.get("pointSpread") or {}
    sh, sa = _side(ps.get("home")), _side(ps.get("away"))
    if sh.get("line") and _clean(sh.get("odds")) and _clean(sa.get("odds")):
        out["Spread"] = {"line": float(sh["line"]), "Local": _clean(sh["odds"]), "Visita": _clean(sa["odds"])}
    if total:
        out["Total"] = {"line": total[0], "Over": total[1], "Under": total[2]}
    return out


def _events(path, start, days):
    """Partidos aún no iniciados en [start, start+days)."""
    seen = {}
    for k in range(days):
        for e in _get(f"{SITE}/{path}/scoreboard?dates={start + timedelta(days=k):%Y%m%d}").get("events", []):
            if e["competitions"][0]["status"]["type"].get("state") == "pre":
                seen[e["id"]] = e
    return list(seen.values())


def _standings(path):
    out = {}

    def walk(node):
        for ch in node.get("children", []):
            walk(ch)
        for e in node.get("standings", {}).get("entries", []):
            out[e["team"]["id"]] = {x["name"]: x.get("value") for x in e["stats"]}

    walk(_get(f"{STAND}/{path}/standings"))
    return out


def _base(e, sport, league):
    c = e["competitions"][0]
    t = {x["homeAway"]: x["team"] for x in c["competitors"]}
    when = datetime.fromisoformat(e["date"].replace("Z", "+00:00")).astimezone()
    return c, t, {"sport": sport, "league": league, "source": "espn", "espn_id": e["id"],
                  "home": t["home"]["displayName"], "away": t["away"]["displayName"],
                  "date": when.strftime("%Y-%m-%d %H:%M"), "players": []}


def _stamp():
    return f"Momios DraftKings vía ESPN, descargados {datetime.now():%d/%m %H:%M}."


def soccer_games(league, start, days):
    path = f"soccer/{SOCCER[league]}"
    evs = _events(path, start, days)
    if not evs:
        return [], []
    st = _standings(path)
    gp = lambda s: s.get("gamesPlayed") or 0
    avg = sum(s.get("pointsFor", 0) for s in st.values()) / max(sum(gp(s) for s in st.values()), 1)
    rate = lambda s, k: (s.get(k, 0) + SHRINK * avg) / (gp(s) + SHRINK)
    out, skipped = [], []
    for e in evs:
        c, t, g = _base(e, "Fútbol", league)
        odds = parse_odds_block((c.get("odds") or [{}])[0], soccer=True)
        sh, sa = st.get(t["home"]["id"]), st.get(t["away"]["id"])
        if not sh or not sa:
            skipped.append(f"{g['home']} vs {g['away']}")
            continue
        sin_momios = "1X2" not in odds
        if sin_momios:  # se carga igual: proyección + momios justos, y tú escribes los de la casa
            odds = {"1X2": {"Local": "", "Empate": "", "Visita": ""}, "Over/Under 2.5": {"Over": "", "Under": ""}}
        neutral = c.get("neutralSite")
        g["inputs"] = {"league_avg_goals": round(avg, 3),
                       "home_gf": round(rate(sh, "pointsFor"), 3), "home_ga": round(rate(sh, "pointsAgainst"), 3),
                       "away_gf": round(rate(sa, "pointsFor"), 3), "away_ga": round(rate(sa, "pointsAgainst"), 3),
                       "home_xg": 0.0, "home_xga": 0.0, "away_xg": 0.0, "away_xga": 0.0, "xg_weight": 0.6,
                       "home_adv": 1.0 if neutral else 1.12, "rho": -0.10}
        g["odds"] = odds
        g["notes"] = (("**La casa aún no publica momios:** escríbelos en Editar datos. " if sin_momios else _stamp())
                      + f" Fuerza de equipos con goles de la tabla ({int(gp(sh))} y {int(gp(sa))} PJ), "
                      f"sin xG: si lo tienes (FBref), escríbelo en Editar datos."
                      + (" Cancha neutral." if neutral else "")
                      + (" Partido de eliminación: el modelo calcula 90 minutos, no el marcador global."
                         if league == "Liga MX" or "uefa" in path else ""))
        out.append(g)
    return out, skipped


def nfl_games(start, days):
    evs = _events("football/nfl", start, days)
    if not evs:
        return [], []
    st = _standings("football/nfl")
    gp = lambda s: (s.get("wins") or 0) + (s.get("losses") or 0) + (s.get("ties") or 0)
    lg = sum(s.get("pointsFor", 0) for s in st.values()) / max(sum(gp(s) for s in st.values()), 1)
    out, skipped = [], []
    for e in evs:
        c, t, g = _base(e, "NFL", "NFL")
        odds = parse_odds_block((c.get("odds") or [{}])[0])
        sh, sa = st.get(t["home"]["id"]), st.get(t["away"]["id"])
        if not odds or not sh or not sa or not gp(sh) or not gp(sa):
            skipped.append(f"{g['away']} @ {g['home']}")
            continue
        neutral = c.get("neutralSite")
        g["inputs"] = {"league_ppg": round(lg, 2),
                       "home_pf": round(sh["pointsFor"] / gp(sh), 2), "home_pa": round(sh["pointsAgainst"] / gp(sh), 2),
                       "away_pf": round(sa["pointsFor"] / gp(sa), 2), "away_pa": round(sa["pointsAgainst"] / gp(sa), 2),
                       "home_off_epa": 0.0, "home_def_epa": 0.0, "away_off_epa": 0.0, "away_def_epa": 0.0,
                       # shortcut: ritmo fijo de 63 jugadas; ESPN no da jugadas por partido en este endpoint
                       "home_pace": 63.0, "away_pace": 63.0, "hfa": 0.0 if neutral else 1.5,
                       "epa_weight": 0.0, "plays_per_drive": 5.7}
        g["odds"] = odds
        g["notes"] = (f"{_stamp()} Puntos por partido de la tabla ({gp(sh)} y {gp(sa)} PJ). Sin EPA: si lo tienes "
                      "(nflverse / rbsdm.com), escríbelo en Editar datos y sube 'Peso EPA' a 0.5.")
        out.append(g)
    return out, skipped


def _injuries():
    try:
        data = _get(f"{SITE}/basketball/nba/injuries")
    except OSError:
        return {}
    return {t["id"]: [f"{i['athlete']['displayName']} ({i.get('status', '?')})" for i in t.get("injuries", [])
                      if i.get("status") in ("Out", "Doubtful", "Questionable", "Day-To-Day")]
            for t in data.get("injuries", [])}


def _nba_ratings():
    opp = {tid: s["avgPointsAgainst"] for tid, s in _standings("basketball/nba").items()}

    def one(tid):
        cats = _get(f"{SITE}/basketball/nba/teams/{tid}/statistics")["results"]["stats"]["categories"]
        s = {x["name"]: x.get("value") for c in cats for x in c["stats"]}
        poss = (s["avgFieldGoalsAttempted"] - s["avgOffensiveRebounds"] + s["avgTurnovers"]
                + 0.44 * s["avgFreeThrowsAttempted"])
        return tid, {"pace": poss, "ortg": s["avgPoints"] / poss * 100, "drtg": opp[tid] / poss * 100,
                     "gp": int(s["gamesPlayed"])}

    with ThreadPoolExecutor(8) as ex:
        ratings = dict(ex.map(one, opp))
    return ratings, {k: sum(t[k] for t in ratings.values()) / len(ratings) for k in ("pace", "ortg")}


def nba_games(start, days):
    evs = _events("basketball/nba", start, days)
    if not evs:
        return [], []
    ratings, lg = _nba_ratings()
    inj = _injuries()
    out, skipped = [], []
    for e in evs:
        c, t, g = _base(e, "Básquetbol", "NBA")
        odds = parse_odds_block((c.get("odds") or [{}])[0])
        if not odds:
            skipped.append(f"{g['away']} @ {g['home']}")
            continue
        h, a = ratings[t["home"]["id"]], ratings[t["away"]["id"]]
        neutral = c.get("neutralSite")
        g["inputs"] = {"league_pace": round(lg["pace"], 2), "league_ortg": round(lg["ortg"], 2),
                       "home_pace": round(h["pace"], 2), "away_pace": round(a["pace"], 2),
                       "home_ortg": round(h["ortg"], 2), "home_drtg": round(h["drtg"], 2),
                       "away_ortg": round(a["ortg"], 2), "away_drtg": round(a["drtg"], 2),
                       "hca": 0.0 if neutral else 2.5, "home_inj": 0.0, "away_inj": 0.0,
                       "margin_sd": 12.5, "total_sd": 19.0, "minutes": 48}
        g["odds"] = odds
        bajas = "  \n".join(f"{t[s]['displayName']}: {', '.join(inj.get(t[s]['id'], [])) or 'sin reportes'}"
                            for s in ("home", "away"))
        g["notes"] = (f"{_stamp()} Ratings de temporada ({h['gp']} y {a['gp']} PJ)"
                      + (", cancha neutral" if neutral else "") + f".  \n**Bajas:**  \n{bajas}  \n"
                      "Si falta alguien importante, súbele 'pts netos perdidos por bajas' en Editar datos.")
        out.append(g)
    return out, skipped
