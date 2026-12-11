"""Niveles de picks (seguros / valor / soñadores) y parlays.

Mismo partido: las piernas están correlacionadas (gana el Madrid y +2.5 goles suelen ir juntas), así que la
probabilidad conjunta sale de la matriz de marcadores (fútbol) o de las 10,000 simulaciones (NFL/NBA), no de
multiplicar. Varios partidos: son independientes, se multiplica.
"""
from itertools import combinations

import numpy as np

from .betting import decimal_to_american, kelly
from .common import sim_event

# rangos de momio americano de la casa
TIERS = {
    "seguro": (-400, -150),   # ganas ~6-8 de cada 10
    "valor": (-149, 250),     # cerca de 50/50
    "sonador": (251, 2000),   # sorpresas que pagan mucho
}
MIN_P = {"seguro": 0.55, "valor": 0.30, "sonador": 0.10}
# una pierna por familia: resultado (1X2 / doble oportunidad / moneyline / spread) y goles/puntos (totales)
FAMILY = {"1X2": "res", "Doble": "res", "Moneyline": "res", "Spread": "res", "Over/Under": "tot", "Total": "tot"}


def tier_of(us):
    return next((t for t, (lo, hi) in TIERS.items() if lo <= us <= hi), None)


def sane(df):
    """Fuera los picks donde el modelo contradice demasiado al mercado: casi siempre le falta info (bajas, plantilla)."""
    return df[(df["p_model"] <= 1.8 * df["fair"]) & (df["p_model"] - df["fair"] <= 0.15)]


def tiers(df, n=3):
    """{nivel: picks en su rango de momio}. Valor y soñadores exigen EV+. En seguros los favoritos casi nunca
    traen EV+ (el mercado los afina mucho), así que se aceptan hasta −3% de EV y la tarjeta lo dice.
    Un nivel nunca queda vacío si hay momios: relleno="sin_valor" = el mejor del rango aunque no tenga valor;
    relleno="fuera" = la casa no tiene momios en el rango y va el más parecido del partido."""
    df = df.assign(nivel=lambda d: d["us"].map(tier_of), relleno="")
    ok = sane(df)
    closest = {"seguro": "p", "valor": "ev", "sonador": "us"}  # qué se parece más a cada nivel
    out = {}
    for t in TIERS:
        d = ok[(ok["nivel"] == t) & (ok["ev"] > (-0.03 if t == "seguro" else 0)) & (ok["p"] >= MIN_P[t])]
        if d.empty:  # primero los que no contradicen al mercado; si no hay, cualquiera
            src = ok if (ok["nivel"] == t).any() else df
            d = src[src["nivel"] == t].sort_values("ev", ascending=False).head(1).assign(relleno="sin_valor")
        if d.empty and not df.empty:
            d = (ok if not ok.empty else df).sort_values(closest[t], ascending=False).head(1).assign(relleno="fuera")
        out[t] = d.sort_values("ev", ascending=False).head(n)
    return out


def _mask(res, group, sel):
    """Evento de la selección sobre la matriz de marcadores (fútbol) o las simulaciones. None = no se sabe."""
    if "full" in res:
        n = res["full"].shape[0]
        i, j = np.indices((n, n))  # i = goles local, j = goles visita
        g = {("1X2", "Local"): i > j, ("1X2", "Empate"): i == j, ("1X2", "Visita"): i < j,
             ("Doble Oportunidad", "1X"): i >= j, ("Doble Oportunidad", "X2"): i <= j,
             ("Doble Oportunidad", "12"): i != j,
             ("Ambos Anotan", "Sí"): (i > 0) & (j > 0), ("Ambos Anotan", "No"): (i == 0) | (j == 0)}
        if (group, sel) in g:
            return g[(group, sel)]
        if group.startswith("Over/Under "):
            x = float(group.split()[-1])
            return i + j > x if sel == "Over" else i + j < x
        return None
    return sim_event(res["margin"], res["total"], group, sel)  # push cuenta como no ganada (conservador)


def joint(res, legs):
    """Probabilidad del modelo de que TODAS las piernas del mismo partido se cumplan."""
    masks = [_mask(res, r["Mercado"], r["Selección"]) for r in legs]
    if any(m is None for m in masks):
        return None
    both = np.logical_and.reduce(masks)
    return float(res["full"][both].sum()) if "full" in res else float(both.mean())


def pack(legs, p, frac, cap):
    dec = float(np.prod([r["dec"] for r in legs]))
    return {"legs": legs, "p": p, "dec": dec, "us": decimal_to_american(dec), "fair": 1 / p,
            "ev": p * dec - 1, "kelly": kelly(p, dec, 0, frac, cap)}


def same_game(res, df, sizes=(2, 3), min_leg=0.5, frac=0.25, cap=0.05):
    """Mejor 'crear apuesta' por tamaño: piernas de mercados distintos, cada una ≥ min_leg de probabilidad.

    p = producto de las p mezcladas × factor de correlación del modelo (conjunta / producto de independientes).
    """
    d = sane(df)
    cand = [r for _, r in d[d["p"] >= min_leg].iterrows()]
    best = {}
    for k in sizes:
        for legs in combinations(cand, k):
            if len({FAMILY.get(r["Mercado"].split()[0], r["Mercado"]) for r in legs}) < k:  # nada de Over 2.5 + Over 3.5
                continue
            pj = joint(res, legs)
            indep = np.prod([r["p_model"] for r in legs])
            if pj is None or pj <= 0 or indep <= 0:
                continue
            p = min(np.prod([r["p"] for r in legs]) * pj / indep, 0.99)
            pk = pack(list(legs), p, frac, cap)
            if pk["dec"] >= 1.8 and (k not in best or pk["ev"] > best[k]["ev"]):
                best[k] = pk
    return best


def multi_game(cands, sizes=(2, 3, 4), frac=0.25, cap=0.05, min_dec=2.0, safe=False):
    """Parlays entre partidos (independientes: se multiplica), una pierna por partido. El mejor por tamaño.

    safe=False: exige EV+ y elige por EV×prob (valor que se pueda pegar).
    safe=True: favoritos; elige el más probable que ya pague momio positivo, aunque el EV sea ~0.
    """
    score = (lambda pk: pk["p"]) if safe else (lambda pk: pk["ev"] * pk["p"])
    cands = sorted(cands, key=lambda r: -score(r))[:12]  # mismo criterio para elegir los 12 candidatos
    best = {}
    for k in sizes:
        for legs in combinations(cands, k):
            if len({r["match"] for r in legs}) < k:
                continue
            pk = pack(list(legs), float(np.prod([r["p"] for r in legs])), frac, cap)
            if pk["dec"] >= min_dec and (safe or pk["ev"] > 0) and (k not in best or score(pk) > score(best[k])):
                best[k] = pk
    return best
