"""Pruebas matemáticas. Ejecutar:  python -m tests.test_models"""
import json
import math
from pathlib import Path

import numpy as np

from models import ENGINES, basketball, nfl, soccer
from models.betting import (american_to_decimal, decimal_to_american, evaluate, expected_value, kelly,
                            parse_odds, recommend, remove_vig, simulate_bankroll)
from utils import ingest

close = lambda a, b, tol=1e-6: abs(a - b) <= tol


def test_odds():
    assert close(american_to_decimal(-110), 1.909090909)
    assert close(american_to_decimal(150), 2.5)
    assert close(parse_odds("+150"), 2.5) and close(parse_odds("1.91"), 1.91) and close(parse_odds("-200"), 1.5)
    assert decimal_to_american(2.5) == 150 and decimal_to_american(1.5) == -200
    fair = remove_vig([1 / 1.909, 1 / 1.909])
    assert close(fair.sum(), 1) and close(fair[0], 0.5)


def test_ev_kelly():
    assert close(expected_value(0.55, 2.0), 0.10)
    assert close(kelly(0.55, 2.0, fraction=1, cap=1), 0.10)  # f* = (bp - q)/b
    assert close(kelly(0.55, 2.0), 0.025)  # quarter Kelly
    assert kelly(0.40, 2.0) == 0  # sin ventaja, no se apuesta
    # con push: p=0.5, push=0.1, d=2 → f = (0.5-0.4)/(0.9) = 0.1111
    assert close(kelly(0.5, 2.0, 0.1, fraction=1, cap=1), 0.1 / 0.9)


def test_dixon_coles():
    m = soccer.score_matrix(1.5, 1.1, rho=0.0, max_goals=15)
    assert close(m.sum(), 1)
    assert close(m[2, 1], math.exp(-2.6) * 1.5 ** 2 / 2 * 1.1, 1e-9)  # Poisson independiente con ρ=0
    m2 = soccer.score_matrix(1.5, 1.1, rho=-0.1)
    assert m2[0, 0] > m[0, 0] and m2[1, 1] > m[1, 1]  # ρ<0 infla empates bajos
    p = soccer.market_probs(m2)
    assert close(sum(p["1X2"].values()), 1, 1e-9)
    assert close(p["Over/Under 2.5"]["Over"] + p["Over/Under 2.5"]["Under"], 1, 1e-9)
    assert close(sum(p["Doble Oportunidad"].values()), 2, 1e-9)


def test_nfl_sim_mean():
    h, a, *_ = nfl.simulate(27.0, 20.0, 63)
    assert abs(h.mean() - 27) < 0.6 and abs(a.mean() - 20) < 0.6, (h.mean(), a.mean())
    assert not (h == a).any()  # sin empates tras tiempo extra
    sd = (h - a).std()
    assert 12 < sd < 17, sd  # NFL real ≈ 13.5-14.5


def test_basketball():
    i = {"league_pace": 100, "league_ortg": 115, "home_pace": 100, "away_pace": 100,
         "home_ortg": 115, "home_drtg": 115, "away_ortg": 115, "away_drtg": 115,
         "hca": 0, "margin_sd": 12, "total_sd": 19}
    ph, pa, poss = basketball.project(i)
    assert close(ph, 115) and close(pa, 115) and close(poss, 100)
    h, a = basketball.simulate(118, 112, 12, 19, 48)
    assert abs((h - a).mean() - 6) < 0.4 and abs((h - a).std() - 12) < 0.6


def test_seed_matches_end_to_end():
    seeds = json.loads((Path(__file__).parents[1] / "data" / "seed_matches.json").read_text(encoding="utf-8"))
    assert len(seeds) == 6
    for m in seeds:
        res = ENGINES[m["sport"]].analyze(m)
        df = evaluate(res["rows"])
        assert df["p"].between(0, 1).all() and df["dec"].gt(1).all()
        assert np.isfinite(df["ev"]).all() and df["kelly"].between(0, 0.05).all()
        top, msgs, _ = recommend(df)
        assert len(top) <= 3
        sim = simulate_bankroll(df, bank=1000)
        assert sim is None or sim["pct"].shape == (5, 101)
        # ida y vuelta CSV
        back = ingest.from_csv(ingest.to_csv(m))[0]
        assert back["odds"] == m["odds"] and back["players"] == m["players"]
        assert back["inputs"] == {k: float(v) for k, v in m["inputs"].items()}


def test_espn_odds_parser():
    from utils.live import parse_odds_block
    blk = {"moneyline": {"home": {"close": {"odds": "EVEN"}}, "away": {"open": {"odds": "-120"}}},
           "pointSpread": {"home": {"close": {"line": "+1.5", "odds": "-110"}}, "away": {"close": {"odds": "-110"}}},
           "total": {"over": {"close": {"line": "o211.5", "odds": "-105"}}, "under": {"close": {"odds": "OFF"}}}}
    out = parse_odds_block(blk)
    assert out["Moneyline"] == {"Local": "+100", "Visita": "-120"}
    assert out["Spread"] == {"line": 1.5, "Local": "-110", "Visita": "-110"}
    assert "Total" not in out  # under sin precio → mercado omitido


def test_props():
    from models import props
    p, proj = props.prob({"avg": 20.0, "target": 20, "rel": 0.28}, 1.0)
    assert close(proj, 20) and 0.5 < p < 0.55  # P(X ≥ 20) con media 20: algo más de 50% por continuidad
    p_hi, _ = props.prob({"avg": 20.0, "target": 30, "rel": 0.28}, 1.0)
    assert p_hi < 0.1
    p_td, _ = props.prob({"avg": 0.5, "rel": None}, 1.2)
    assert close(p_td, 1 - math.exp(-0.6))
    i = {"league_pace": 100, "league_ortg": 115, "home_pace": 98, "away_pace": 102, "home_ortg": 115,
         "home_drtg": 115, "away_ortg": 115, "away_drtg": 115}
    s = props.scales("Básquetbol", i)
    assert close(s["home"], 98 * 102 / 100 / 98) and close(s["away"], 98 * 102 / 100 / 102)


def test_parlays():
    import numpy as np
    from models import parlay, soccer
    m = soccer.score_matrix(2.0, 0.8, -0.1)
    res = {"full": m}
    leg = lambda g, s: {"Mercado": g, "Selección": s}
    i, j = np.indices(m.shape)
    # gana local Y más de 2.5 goles = suma directa de esos marcadores; correlación positiva vs multiplicar
    pj = parlay.joint(res, [leg("1X2", "Local"), leg("Over/Under 2.5", "Over")])
    assert close(pj, m[(i > j) & (i + j > 2)].sum())
    assert pj > m[i > j].sum() * m[i + j > 2].sum()
    assert parlay.joint(res, [leg("1X2", "Local"), leg("1X2", "Visita")]) == 0  # imposible junto
    sims = {"margin": np.array([5, -2, 10, 3]), "total": np.array([40, 50, 45, 39])}
    assert close(parlay.joint(sims, [leg("Spread", "Local -3.5"), leg("Total", "Over 39.5")]), 0.5)
    legs = [{"match": "A", "p": 0.7, "dec": 1.5}, {"match": "B", "p": 0.7, "dec": 1.5}, {"match": "A", "p": 0.9, "dec": 1.9}]
    best = parlay.multi_game(legs, sizes=(2,), min_dec=2.0, safe=True)
    pk = best[2]
    assert {r["match"] for r in pk["legs"]} == {"A", "B"} and close(pk["dec"], pk["legs"][0]["dec"] * pk["legs"][1]["dec"])
    assert parlay.tier_of(-200) == "seguro" and parlay.tier_of(120) == "valor" and parlay.tier_of(850) == "sonador"
    import pandas as pd  # nivel sin picks con valor: sale el mejor del rango marcado como relleno
    df = pd.DataFrame({"us": [-200, -180, 400], "ev": [-0.08, -0.05, 0.10], "p": [0.6, 0.6, 0.2],
                       "p_model": [0.6, 0.6, 0.2], "fair": [0.64, 0.62, 0.18]})
    t = parlay.tiers(df)
    assert len(t["seguro"]) == 1 and t["seguro"]["us"].iloc[0] == -180 and t["seguro"]["relleno"].iloc[0] == "sin_valor"
    assert t["sonador"]["relleno"].iloc[0] == "" and t["valor"]["relleno"].iloc[0] == "fuera"
    assert t["valor"]["us"].iloc[0] == 400  # sin momios en el rango: el de mejor EV del partido


def test_tipsters():
    from utils import tipsters as tp
    assert tp.same_team("Man City", "Manchester City") and tp.same_team("Nottm Forest", "Nottingham Forest")
    assert not tp.same_team("Real Madrid", "Real Sociedad") and not tp.same_team("Man City", "Manchester United")
    tips = [{"event": "Liverpool v Leeds", "sel": "Liverpool", "market": "Full Time Result", "dec": 1.83, "k": 13, "n": 20},
            {"event": "Levante v CD Alaves", "sel": "CD Alaves & Yes", "market": "Result and BTTS", "dec": 5.0, "k": 1, "n": 1}]
    s = tp.olbg_signal(tips, "Liverpool", "Leeds United")
    assert s["home"]["pct"] == 65 and tp.signal_for(s, "1X2", "Local")["n"] == 20
    assert tp.signal_for(s, "1X2", "Visita") is None
    assert "other" in tp.olbg_signal(tips, "Levante", "Alavés")  # mercado combinado: no se confunde con "gana visita"
    page = "L.A. Chargers at Las Vegas 19 % 8 % 81 % 92 % ATS Consensus: x Total Picks 497 y Over 56 % Under 44 % " \
           "O/U Consensus: z Total Picks 149 ATS Picks 2 ATS Picks 22 Over Picks 13 Under Picks 8"
    old, tp._get = tp._get, lambda url: page
    try:
        d = tp.covers_detail("x")
    finally:
        tp._get = old
    assert d["home"] == {"pct": 81, "lead": 92, "n": 497} and d["over"]["pct"] == 56 and d["over"]["lead"] == 62
    assert tp.signal_for(d, "Spread", "Local -3")["pct"] == 81 and tp.signal_for(d, "Total", "Under 43.5")["pct"] == 44


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK ", name)
