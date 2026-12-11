"""Motor financiero: momios, vig, EV, Kelly fraccionado, recomendador y simulador de bankroll."""
import numpy as np
import pandas as pd


def american_to_decimal(a):
    a = float(a)
    if abs(a) < 100:
        raise ValueError(f"Momio americano inválido: {a}")
    return 1 + a / 100 if a > 0 else 1 + 100 / abs(a)


def decimal_to_american(d):
    return round((d - 1) * 100) if d >= 2 else round(-100 / (d - 1))


def fair_american(p):
    p = min(max(p, 1e-3), 1 - 1e-3)
    return decimal_to_american(1 / p)


def parse_odds(x):
    """'-110', '+150', '150' → americano; '1.91', '2.5' → decimal. Devuelve decimal."""
    s = str(x).strip().replace(" ", "")
    v = float(s)
    if not np.isfinite(v):
        raise ValueError(f"Momio vacío o inválido: {x}")
    if s[0] in "+-" or abs(v) >= 100:
        return american_to_decimal(v)
    if v <= 1:
        raise ValueError(f"Momio decimal inválido: {x}")
    return v


def remove_vig(implied, total=1.0):
    """Método proporcional: normaliza las probabilidades implícitas a la suma real del mercado."""
    implied = np.asarray(implied, dtype=float)
    return implied * total / implied.sum()


def expected_value(p, dec, push=0.0):
    """EV por unidad apostada. Sin push: p·d − 1. El push devuelve la apuesta."""
    return p * dec + push - 1


def kelly(p, dec, push=0.0, fraction=0.25, cap=0.05):
    """Kelly con push: f* = (b·p − q) / (b·(p+q)); se aplica la fracción y un tope por riesgo."""
    b, q = dec - 1, 1 - p - push
    if b <= 0 or p + q <= 0:
        return 0.0
    f = (b * p - q) / (b * (p + q))
    return float(min(max(f * fraction, 0.0), cap))


def evaluate(rows, fraction=0.25, cap=0.05, weight=1.0):
    """weight = confianza en el modelo. p final = weight·p_modelo + (1−weight)·p_justa_mercado."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[df["odds"].map(lambda x: str(x).strip() not in ("", "None", "nan"))].reset_index(drop=True)
    if df.empty:  # mercados sin momios todavía
        return df
    df["dec"] = df["odds"].map(parse_odds)
    df["us"] = df["dec"].map(decimal_to_american)
    df["imp"] = 1 / df["dec"]
    g = df.groupby("Mercado")["imp"]
    s, n = g.transform("sum"), g.transform("size")
    ok = df["devig"] & (n >= 2)  # props de un solo lado no se pueden des-vigear
    df["fair"] = np.where(ok, df["imp"] * df["tot"] / s, df["imp"])
    df["vig"] = np.where(ok, s / df["tot"] - 1, np.nan)
    df["p_model"] = df["p"]
    df["p"] = weight * df["p_model"] + (1 - weight) * df["fair"]
    df["edge"] = df["p"] - df["fair"]
    df["ev"] = expected_value(df["p"], df["dec"], df["push"])
    df["kelly"] = [kelly(r.p, r.dec, r.push, fraction, cap) for r in df.itertuples()]
    return df


def recommend(df, n=3):
    top = df[df["ev"] > 0].sort_values("ev", ascending=False).head(n)
    msgs = [f"Mejor valor en {r.Mercado} · {r.Selección} @ {r.dec:.2f} ({r.us:+d}) con {r.ev:+.1%} EV "
            f"→ apostar {r.kelly:.2%} del bankroll" for r in top.itertuples()]
    best = df.groupby("Mercado")["ev"].max()
    no_value = [f"{m} sin valor (mejor EV {v:+.1%})" for m, v in best.items() if v <= 0]
    return top, msgs, no_value


def simulate_bankroll(df, n_bets=100, paths=2000, bank=1000.0, seed=1):
    """Proyecta 100 apuestas tomando al azar los picks +EV del modelo y apostando su Kelly fraccionado."""
    pos = df[(df["ev"] > 0) & (df["kelly"] > 0)]
    if pos.empty:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pos), (paths, n_bets))
    p, push, d, k = (pos[c].to_numpy()[idx] for c in ("p", "push", "dec", "kelly"))
    u = rng.random((paths, n_bets))
    ret = np.where(u < p, k * (d - 1), np.where(u < p + push, 0.0, -k))
    curves = bank * np.cumprod(np.hstack([np.ones((paths, 1)), 1 + ret]), axis=1)
    growth = (1 + pos["kelly"] * pos["ev"]).mean()  # E[1 + retorno] por apuesta
    return {
        "x": np.arange(n_bets + 1),
        "pct": np.percentile(curves, [5, 25, 50, 75, 95], axis=0),
        "expected": bank * growth ** np.arange(n_bets + 1),
        "p_profit": (curves[:, -1] > bank).mean(),
        "bank": bank,
    }
