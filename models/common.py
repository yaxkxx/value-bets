"""Utilidades compartidas por los motores."""
import math

import numpy as np


def norm_cdf(x, mu=0.0, sd=1.0):
    return 0.5 * (1 + math.erf((x - mu) / (sd * math.sqrt(2))))


def row(group, sel, p, odds, push=0.0, devig=True, tot=1):
    """Una selección apostable. tot = suma de probabilidades del mercado (2 en Doble Oportunidad)."""
    return {"Mercado": group, "Selección": sel, "p": float(p), "push": float(push),
            "odds": odds, "devig": devig, "tot": tot}


def resolve_ties(h, a, rng, each_add, winner_add):
    """Tiempo extra: los empates suman each_add a ambos y winner_add a un ganador 50/50."""
    idx = np.flatnonzero(h == a)
    h[idx] += each_add
    a[idx] += each_add
    home = rng.random(idx.size) < 0.5
    h[idx[home]] += winner_add
    a[idx[~home]] += winner_add


def line_rows(margin, total, odds):
    """Moneyline / Spread / Total a partir de arrays simulados (margen = local - visita)."""
    rows = []
    if "Moneyline" in odds:
        o = odds["Moneyline"]
        ph = (margin > 0).mean()
        rows += [row("Moneyline", "Local", ph, o["Local"]), row("Moneyline", "Visita", 1 - ph, o["Visita"])]
    if "Spread" in odds:
        o = odds["Spread"]
        line = float(o["line"])  # línea del local, ej. -3.5
        adj = margin + line
        push = (adj == 0).mean()
        rows += [row("Spread", f"Local {line:+g}", (adj > 0).mean(), o["Local"], push),
                 row("Spread", f"Visita {-line:+g}", (adj < 0).mean(), o["Visita"], push)]
    if "Total" in odds:
        o = odds["Total"]
        line = float(o["line"])
        push = (total == line).mean()
        rows += [row("Total", f"Over {line:g}", (total > line).mean(), o["Over"], push),
                 row("Total", f"Under {line:g}", (total < line).mean(), o["Under"], push)]
    return rows


def sim_event(margin, total, group, sel):
    """Máscara booleana de las simulaciones donde gana la selección (push = no gana). None si no aplica."""
    if group == "Moneyline":
        return margin > 0 if sel == "Local" else margin < 0
    if group not in ("Spread", "Total"):
        return None
    x = float(sel.split()[-1])
    if group == "Spread":  # "Local -3.5" → margen − 3.5 > 0 ; "Visita +3.5" → margen − 3.5 < 0
        return margin + x > 0 if sel.startswith("Local") else margin - x < 0
    return total > x if sel.startswith("Over") else total < x


def pct(x):
    return f"{x:.1%}"
