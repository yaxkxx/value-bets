"""Información por partido desde ESPN: bajas, racha, noticias, pronóstico ESPN y props de DraftKings.

Props: se usan los "milestones" de DraftKings (apuestas de un solo lado, p. ej. "Jugador 20+ puntos") y
"TD en cualquier momento", porque traen su precio sin ambigüedad. Las líneas Over/Under de ESPN no
indican qué precio es Over y cuál Under, así que no se usan (se invertiría el EV si se adivina mal).
"""
import re
from concurrent.futures import ThreadPoolExecutor

from .live import SITE, SOCCER, _clean, _get

CORE = "https://sports.core.api.espn.com/v2/sports"
# tipo DraftKings → (nombre, estadística por partido, dispersión relativa)
PROPS = {
    "Básquetbol": {
        "Points Milestones": ("Puntos", ("avgPoints",), 0.28),
        "Rebounds Milestones": ("Rebotes", ("avgRebounds",), 0.30),
        "Assists Milestones": ("Asistencias", ("avgAssists",), 0.32),
        "3-Point Field Goals Milestones": ("Triples", ("avgThreePointFieldGoalsMade",), 0.45),
        "Points + Assists + Rebounds Milestones": ("Pts+Reb+Ast", ("avgPoints", "avgRebounds", "avgAssists"), 0.25),
    },
    "NFL": {
        "Passing Yards Milestones": ("Yardas por pase", ("passingYardsPerGame",), 0.28),
        "Rushing Yards Milestones": ("Yardas por tierra", ("rushingYardsPerGame",), 0.45),
        "Receiving Yards Milestones": ("Yardas por recepción", ("receivingYardsPerGame",), 0.50),
        "Receptions Milestones": ("Recepciones", ("receptions/g",), 0.35),
        "Anytime Touchdown Scorer": ("TD en cualquier momento", ("td/g",), None),
    },
}
OUT = ("Out", "Injured Reserve", "Suspension")


def path_of(sport, league):
    return {"Básquetbol": "basketball/nba", "NFL": "football/nfl"}.get(sport) or f"soccer/{SOCCER[league]}"


def _stat(s, key):
    gp = s.get("gamesPlayed") or 1
    if key == "receptions/g":
        return (s.get("receptions") or 0) / gp
    if key == "td/g":
        return ((s.get("rushingTouchdowns") or 0) + (s.get("receivingTouchdowns") or 0)) / gp
    return s.get(key) or 0


def _athlete(ref):
    """Nombre, id de equipo y estadísticas de temporada de un jugador (core API de ESPN)."""
    base, aid = ref.split("?")[0].rsplit("/athletes/", 1)
    a = _get(ref)
    try:
        cats = _get(f"{base}/types/2/athletes/{aid}/statistics")["splits"]["categories"]
        stats = {x["name"]: x.get("value") for c in cats for x in c["stats"]}
    except OSError:
        stats = {}
    team = re.search(r"/teams/(\d+)", (a.get("team") or {}).get("$ref", ""))
    return ref, {"name": a.get("displayName", "?"), "team": team.group(1) if team else None, "stats": stats}


def _props(sport, eid, side, out_names):
    spec = PROPS.get(sport)
    if not spec:
        return []
    lg = path_of(sport, None).replace("/", "/leagues/")
    url = f"{CORE}/{lg}/events/{eid}/competitions/{eid}/odds/100/propBets?lang=en&region=us&limit=25"
    try:
        first = _get(url)
    except OSError:
        return []
    with ThreadPoolExecutor(8) as ex:
        pages = [first["items"]] + list(ex.map(lambda p: _get(f"{url}&page={p}")["items"],
                                               range(2, first.get("pageCount", 1) + 1)))
    items = [i for pg in pages for i in pg if i["type"]["name"] in spec and i.get("athlete")]
    with ThreadPoolExecutor(8) as ex:
        people = dict(ex.map(_athlete, {i["athlete"]["$ref"] for i in items}))
    out = []
    for i in items:
        who = people[i["athlete"]["$ref"]]
        if who["team"] not in side or who["name"] in out_names or not who["stats"]:
            continue
        label, keys, rel = spec[i["type"]["name"]]
        avg = sum(_stat(who["stats"], k) for k in keys)
        target = ((i.get("current") or {}).get("target") or {}).get("value")
        if avg <= 0 or (rel is not None and target is None):
            continue
        out.append({"player": who["name"], "side": side[who["team"]], "market": label, "target": target,
                    "avg": round(avg, 2), "rel": rel,
                    "odds": _clean(((i.get("odds") or {}).get("american") or {}).get("value")) or ""})
    return out


def game_info(sport, league, eid, with_props=True):
    d = _get(f"{SITE}/{path_of(sport, league)}/summary?event={eid}")
    comp = d["header"]["competitions"][0]
    side = {c["team"]["id"]: c["homeAway"] for c in comp["competitors"]}
    words = [w for c in comp["competitors"] for w in (c["team"].get("displayName", ""), c["team"].get("name", "")) if w]

    injuries = {"home": [], "away": []}
    for t in d.get("injuries") or []:
        for i in t.get("injuries", []):
            injuries[side.get(t["team"]["id"], "home")].append(
                {"name": i["athlete"]["displayName"], "status": i.get("status", "?"),
                 "detail": (i.get("details") or {}).get("type") or ""})
    out_names = {i["name"] for v in injuries.values() for i in v if i["status"] in OUT}

    form = {}
    for t in d.get("lastFiveGames") or []:
        s = side.get(t["team"]["id"])
        if s:
            form[s] = [{"res": e.get("gameResult", "?"), "score": e.get("score", ""),
                        "opp": (e.get("opponent") or {}).get("abbreviation", "")} for e in t.get("events", [])]

    news = []
    if d.get("article"):
        a = d["article"]
        news.append({"headline": a.get("headline", ""), "desc": a.get("description", ""),
                     "url": ((a.get("links") or {}).get("web") or {}).get("href", "")})
    for a in (d.get("news") or {}).get("articles", []):
        text = f"{a.get('headline', '')} {a.get('description', '')}"
        if any(w in text for w in words) and a.get("headline") not in {n["headline"] for n in news}:
            news.append({"headline": a["headline"], "desc": a.get("description", ""),
                         "url": ((a.get("links") or {}).get("web") or {}).get("href", "")})

    pred = d.get("predictor") or {}
    espn_home = float(pred["homeTeam"]["gameProjection"]) / 100 if pred.get("homeTeam", {}).get("gameProjection") else None

    scorers = []
    for t in d.get("leaders") or []:
        s = side.get(t.get("team", {}).get("id"))
        for cat in t.get("leaders", []):
            if s and cat.get("name") == "goalsLeaders":
                for l in cat.get("leaders", []):
                    m = re.search(r"Matches:\s*(\d+),\s*Goals:\s*(\d+)", l.get("displayValue", ""))
                    if m and int(m.group(1)) and l["athlete"]["displayName"] not in out_names:
                        scorers.append({"player": l["athlete"]["displayName"], "side": s,
                                        "avg": int(m.group(2)) / int(m.group(1))})

    return {"injuries": injuries, "form": form, "news": news[:6], "espn_home": espn_home, "scorers": scorers,
            "props": _props(sport, eid, side, out_names) if with_props else []}
