"""Consenso de tipsters de fuentes públicas (sin login).

NBA / NFL → Covers (concursos gratuitos con miles de tipsters): % de todos y % de los "Money Leaders"
            (los tipsters que más unidades han ganado con ese equipo), en spread y Over/Under.
Fútbol    → OLBG (comunidad de tipsters): la selección más repetida del partido, con cuántos la eligieron.

Señales: {clave: {"pct", "n", "lead"(opcional), "line"(opcional), "text"}} con clave
home / away / draw / over / under / btts_yes / btts_no.
"""
import html
import re
import unicodedata
import urllib.request
from datetime import datetime

H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130 Safari/537.36",
     "Accept-Language": "en-GB,en;q=0.9"}
COVERS = "https://contests.covers.com/consensus"
OLBG = "https://www.olbg.com/betting-tips/Football"
OLBG_LEAGUE = {"Premier League": "UK/England_Premier_League", "LaLiga": "European_Competitions/Spain_Primera_Liga",
               "Champions League": "UEFA_Competitions/Champions_League", "Liga MX": "Mexican_Leagues/Mexico_Liga_MX"}
MONTHS = {m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}
GENERIC = {"fc", "cf", "sc", "ac", "afc", "united", "city", "real", "club", "de", "the", "town", "athletic", "la"}


def _get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=20).read().decode("utf-8", "ignore")


def _txt(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def _tokens(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return {t for t in re.findall(r"[a-z]+", s) if len(t) >= 3 and t not in GENERIC}


def _qualifier(name):
    """City / United distinguen equipos de la misma ciudad (Man City ≠ Man Utd)."""
    s = re.findall(r"[a-z]+", name.lower().replace("utd", "united"))
    return {t for t in s if t in ("city", "united")}


def same_team(a, b):
    """'Man City' ~ 'Manchester City', 'Nottm Forest' ~ 'Nottingham Forest', 'Leeds' ~ 'Leeds United'."""
    qa, qb = _qualifier(a), _qualifier(b)
    if qa and qb and qa != qb:
        return False
    ta, tb = _tokens(a), _tokens(b)
    return any(x.startswith(y) or y.startswith(x) for x in ta for y in tb)


# ---------------- Covers (NBA / NFL) ----------------
def covers_games(sport):
    """Lista de partidos con consenso: away, home (último nombre = apodo), fecha 'Dec 13', id del detalle."""
    lg = {"Básquetbol": "nba", "NFL": "nfl"}[sport]
    t = _get(f"{COVERS}/topconsensus/{lg}/overall")
    out = []
    for r in re.findall(r'<tr>\s*<td class="covers-CoversConsensus-table--matchupColumn">(.*?)</tr>', t, re.S):
        teams = re.findall(r'alt="([^"]+) Picks"', r)
        d = re.search(r"matchupconsensusdetails/([\w-]+)", r)
        when = re.search(r"([A-Z][a-z]{2}) (\d{1,2})<br", r)
        if len(teams) == 2 and d:
            out.append({"away": teams[0], "home": teams[1], "id": d.group(1),
                        "md": (MONTHS.get(when.group(1).lower()), int(when.group(2))) if when else None})
    return out


def covers_detail(gid):
    s = _txt(_get(f"{COVERS}/matchupconsensusdetails/{gid}"))
    sig = {}
    ats = re.search(r"(\d+) % (\d+) % (\d+) % (\d+) % ATS Consensus", s)
    picks = [int(x) for x in re.findall(r"Total Picks (\d+)", s)]
    lead = re.search(r"ATS Picks (\d+) ATS Picks (\d+) Over Picks (\d+) Under Picks (\d+)", s)
    if ats:
        ap, al, hp, hl = map(int, ats.groups())
        n = picks[0] if picks else 0
        sig["away"] = {"pct": ap, "lead": al, "n": n}
        sig["home"] = {"pct": hp, "lead": hl, "n": n}
    ou = re.search(r"Over (\d+) % Under (\d+) % O/U Consensus", s)
    if ou:
        n = picks[1] if len(picks) > 1 else 0
        lo, lu = (int(lead.group(3)), int(lead.group(4))) if lead else (0, 0)
        sig["over"] = {"pct": int(ou.group(1)), "n": n, "lead": round(100 * lo / (lo + lu)) if lo + lu else None}
        sig["under"] = {"pct": int(ou.group(2)), "n": n, "lead": round(100 * lu / (lo + lu)) if lo + lu else None}
    return sig


def _nick(name):
    return name.split()[-1].lower()


def covers_match(games, home, away, date):
    """El partido de Covers con los mismos apodos; si hay varios (revancha en otra semana), el de la fecha más cercana."""
    c = [g for g in games if _nick(g["home"]) == _nick(home) and _nick(g["away"]) == _nick(away)]
    if len(c) > 1 and date:
        d = datetime.strptime(date[:10], "%Y-%m-%d")
        c.sort(key=lambda g: abs((d - d.replace(month=g["md"][0], day=g["md"][1])).days) if g["md"] else 999)
    return c[0] if c else None


# ---------------- OLBG (fútbol) ----------------
ROW = re.compile(r'itemprop="name">([^<]+)</h5>.*?datetime="([^"]+)".*?<h4[^>]*>([^<]+)</h4>.*?'
                 r'<p class="truncate text-sm">([^<]+)</p>.*?data-decimal="([\d.]+)".*?'
                 r'<b class="text-xs truncate">(\d+)/(\d+) Win Tips', re.S)


def olbg_tips(league):
    t = _get(f"{OLBG}/{OLBG_LEAGUE[league]}/1")
    return [{"event": html.unescape(e), "when": w, "sel": html.unescape(s).strip(), "market": html.unescape(m).strip(),
             "dec": float(d), "k": int(k), "n": int(n)} for e, w, s, m, d, k, n in ROW.findall(t)]


def olbg_signal(tips, home, away):
    for t in tips:
        if " v " not in t["event"]:
            continue
        h, a = t["event"].split(" v ", 1)
        if not (same_team(h, home) and same_team(a, away)):
            continue
        pct, mk, sel = round(100 * t["k"] / t["n"]), t["market"].lower(), t["sel"]
        es = {"Draw": "Empate", "Full Time Result": "resultado final", "Both Teams to Score": "ambos anotan",
              "Result and BTTS": "resultado + ambos anotan", "Yes": "Sí"}
        shown = " & ".join(es.get(x.strip(), x.strip()) for x in sel.split("&"))
        base = {"pct": pct, "n": t["n"],
                "text": f"{t['k']} de {t['n']} tipsters: <b>{shown}</b> ({es.get(t['market'], t['market'])}) @ {t['dec']:.2f}"}
        if mk == "full time result":
            key = "draw" if sel.lower() == "draw" else "home" if same_team(sel, home) else "away" if same_team(sel, away) else None
        elif mk == "both teams to score":
            key = "btts_yes" if sel.lower().startswith("y") else "btts_no"
        elif re.match(r"(over|under) (\d+(\.\d+)?)", sel.lower()):
            ou = re.match(r"(over|under) (\d+(\.\d+)?)", sel.lower())
            key, base["line"] = ou.group(1), float(ou.group(2))
        else:
            key = None
        return {key or "other": base}
    return {}


# ---------------- Unión con los picks ----------------
def signal_for(sig, group, sel):
    """Señal de tipsters que respalda la selección del modelo (o None)."""
    if not sig:
        return None
    if group in ("1X2", "Moneyline", "Spread"):
        key = "home" if sel.startswith("Local") else "away" if sel.startswith("Visita") else "draw" if sel == "Empate" else None
    elif group == "Total" or group.startswith("Over/Under"):
        key = "over" if sel.startswith("Over") else "under"
        line = float(group.split()[-1]) if group.startswith("Over/Under") else None
        if key in sig and sig[key].get("line") is not None and line is not None and sig[key]["line"] != line:
            return None
    elif group == "Ambos Anotan":
        key = "btts_yes" if sel == "Sí" else "btts_no"
    else:
        return None
    return sig.get(key)
