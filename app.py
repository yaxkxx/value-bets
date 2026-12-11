"""Value Bets — dashboard local de modelado cuantitativo para apuestas deportivas.
Ejecutar:  python -m streamlit run app.py
"""
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from data import db
from models import ENGINES, parlay, props
from models.betting import evaluate, fair_american, simulate_bankroll
from ui import charts
from utils import extras, ingest, live, tipsters

st.set_page_config(page_title="Value Bets", page_icon="🎯", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea, select, label, p, li, h1, h2, h3, h4 {
  font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important; }
.block-container { padding-top: 2rem; max-width: 1300px; }
h3, h4 { font-weight: 700 !important; letter-spacing: -0.01em; }
.hero { background: linear-gradient(135deg, #0e3d7e 0%, #1b64be 100%); color: #fff; border-radius: 18px;
        padding: 22px 28px; margin: 4px 0 14px; }
.hero .lg { opacity: .85; font-size: .8rem; letter-spacing: .08em; text-transform: uppercase; font-weight: 600; }
.hero .vs { font-size: 2rem; font-weight: 800; margin: .25rem 0; line-height: 1.15; }
.hero .vs span { opacity: .6; font-weight: 500; font-size: 1.4rem; margin: 0 .4rem; }
.hero .when { opacity: .9; font-size: .95rem; }
.pick { background: #fff; border: 1px solid #e3e8ef; border-left: 6px solid #008a17; border-radius: 14px;
        padding: 14px 16px 10px; min-height: 150px; }
.pick .mk { color: #666; font-size: .75rem; text-transform: uppercase; letter-spacing: .06em; font-weight: 600; }
.pick .sel { font-weight: 700; font-size: 1.15rem; color: #191919; margin: 2px 0 6px; }
.pick .ev { color: #006c10; font-weight: 800; font-size: 1.6rem; }
.pick .det { color: #444; font-size: .85rem; }
.pick.flat { border-left-color: #8a8f98; } .pick .ev.flat { color: #5b6170; font-size: 1.25rem; }
.pick ul.legs { margin: 4px 0 8px; padding-left: 1.1rem; font-size: .88rem; } .pick ul.legs li { margin: 2px 0; }
.tipr { margin-top: 8px; padding: 6px 9px; border-radius: 8px; font-size: .82rem; }
.tipr span { color: #777; font-size: .75rem; }
.tipr.ok { background: #e8f6ea; color: #0b5d1a; } .tipr.warn, .tipr.other { background: #fdf0e6; color: #8a3b00; }
.tipr.mid { background: #eef1f5; color: #444; }
.tsm { font-size: .75rem; font-weight: 700; padding: 1px 5px; border-radius: 5px; }
.tsm.ok { background: #e8f6ea; color: #0b5d1a; } .tsm.warn { background: #fdf0e6; color: #8a3b00; } .tsm.mid { background: #eef1f5; }
.tier { font-weight: 700; font-size: 1.08rem; margin: 18px 0 8px; }
.tier span { font-weight: 500; color: #666; font-size: .85rem; margin-left: 10px; }
.help { color: #555; font-size: .88rem; background: #fff; border: 1px solid #e3e8ef; border-radius: 10px;
        padding: 10px 14px; margin: -6px 0 18px; }
[data-testid="stMetric"] { background: #fff; border: 1px solid #e3e8ef; border-radius: 14px; padding: 12px 16px; }
[data-testid="stMetricValue"] { font-size: 1.3rem; font-weight: 700; }
[data-testid="stMetricValue"] *, [data-testid="stMetricLabel"] * { white-space: normal !important;
  overflow: visible !important; text-overflow: clip !important; }
.box { background: #fff; border: 1px solid #e3e8ef; border-radius: 14px; padding: 14px 18px; margin-bottom: 12px; }
.box .bt { font-weight: 700; font-size: 1.05rem; margin-bottom: 4px; }
.box .sub { color: #666; font-size: .85rem; margin-bottom: 6px; }
.box ul { margin: 4px 0 0; padding-left: 1.1rem; } .box li { margin: 3px 0; font-size: .92rem; }
.box a { color: #1b64be; font-weight: 600; text-decoration: none; }
.chip { display: inline-block; width: 22px; height: 22px; line-height: 22px; text-align: center; border-radius: 6px;
        color: #fff; font-weight: 700; font-size: .78rem; margin-left: 4px; }
.score { background: #fff; border: 1px solid #e3e8ef; border-radius: 14px; padding: 12px 16px; margin-bottom: 1rem; }
.score .lbl { font-size: .875rem; color: #31333f; margin-bottom: 4px; }
.score .tm { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; }
.score .tm span { color: #444; font-size: .95rem; }
.score .tm b { font-size: 1.3rem; font-weight: 700; color: #191919; }
[data-testid="stPlotlyChart"] { background: #fff; border: 1px solid #e3e8ef; border-radius: 14px; padding: 8px; }
[data-testid="stSidebar"] { border-right: 1px solid #dde3ec; }
</style>""", unsafe_allow_html=True)

SPORT_LABEL = {"Fútbol": "⚽ Fútbol", "NFL": "🏈 NFL", "Básquetbol": "🏀 NBA"}


def help_box(text):
    st.markdown(f"<div class='help'>💡 {text}</div>", unsafe_allow_html=True)


def load_live(sport, start, days, leagues):
    """Descarga partidos reales; actualiza los que ya existen (mismo id de ESPN)."""
    if sport == "Fútbol":
        found, skipped = [], []
        for lg in leagues:
            g, s = live.soccer_games(lg, start, days)
            found += g
            skipped += s
    elif sport == "NFL":
        found, skipped = live.nfl_games(start, days)
    else:
        found, skipped = live.nba_games(start, days)
    known = {m.get("espn_id"): m["id"] for m in db.list_matches(sport)}
    for g in found:
        db.save_match({**g, "id": known.get(g["espn_id"])})
    return len(found), skipped


# ---------------- Barra lateral ----------------
with st.sidebar:
    st.markdown("## 🎯 Value Bets")
    st.caption("Probabilidades reales · Valor esperado · Kelly")
    sport = st.segmented_control("Deporte", list(ENGINES), format_func=SPORT_LABEL.get, default="Fútbol",
                                 required=True) if hasattr(st, "segmented_control") else st.radio("Deporte", list(ENGINES))

    with st.container(border=True):
        st.markdown("**📡 Partidos reales** · ESPN / DraftKings")
        leagues = []
        if sport == "Fútbol":
            leagues = st.multiselect("Ligas", list(live.SOCCER), default=list(live.SOCCER))
        d0, n0 = {"Fútbol": (date.today(), 7), "NFL": (date.today(), 5), "Básquetbol": (date.today() + timedelta(1), 1)}[sport]
        c1, c2 = st.columns([3, 2])
        start = c1.date_input("Desde", d0, format="DD/MM/YYYY", key=f"start-{sport}")
        days = c2.number_input("Días", 1, 10, n0, key=f"days-{sport}")
        if st.button("⬇️ Cargar partidos", type="primary", use_container_width=True):
            try:
                with st.spinner("Descargando calendario, momios y estadísticas…"):
                    n, skipped = load_live(sport, start, int(days), leagues)
            except (OSError, KeyError, ValueError) as e:
                st.error(f"No se pudo descargar de ESPN: {e}")
            else:
                st.session_state[f"msg-{sport}"] = (f"✅ {n} partido(s) cargados."
                                                    + (f" Omitidos (sin datos): {', '.join(skipped)}." if skipped else ""))
        if st.session_state.get(f"msg-{sport}"):
            st.caption(st.session_state[f"msg-{sport}"])

    matches = sorted(db.list_matches(sport), key=lambda m: (not m.get("source"), m.get("date", "")))
    match = None
    if matches:
        label = lambda m: (f"{m.get('date', '')[5:16]} · {m['home']} vs {m['away']}"
                           + (f"  ({m['league']})" if sport == "Fútbol" else "") + ("" if m.get("source") else " · ejemplo"))
        ids = [m["id"] for m in matches]
        mid = st.selectbox("Partido", ids, format_func=lambda i: label(matches[ids.index(i)]))
        match = matches[ids.index(mid)]
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        old = [m for m in db.list_matches() if not m.get("source") or m.get("date", "9") < now]
        if old and st.button(f"🧹 Borrar {len(old)} partidos jugados o de ejemplo", use_container_width=True):
            for m in old:
                db.delete_match(m["id"])
            st.rerun()

    with st.expander("⚙️ Bankroll y riesgo"):
        bankroll = st.number_input("Bankroll ($)", min_value=1.0, value=10_000.0, step=500.0)
        weight = st.slider("Confianza en el modelo", 0, 100, 40, 5, format="%d%%",
                           help="Mezcla la probabilidad del modelo con la del mercado. 0% = igual que la casa "
                                "(nunca hay valor); 100% = solo el modelo. Con datos de tabla, 30–50% es sensato.") / 100
        frac = st.slider("Fracción de Kelly", 0.05, 1.0, 0.25, 0.05, help="0.25 = Quarter Kelly (recomendado)")
        cap = st.slider("Máximo por apuesta (% del bankroll)", 1, 20, 5) / 100

engine = ENGINES[sport]


# ---------------- Editor ----------------
def editor(match):
    """Formulario editable de estadísticas, momios y jugadores. Devuelve una copia modificada."""
    m, k = copy.deepcopy(match), f"m{match['id']}"
    with st.expander("✏️ Editar datos y momios (bajas, xG, momios de tu casa de apuestas…)"):
        c = st.columns(4)
        m["league"] = c[0].text_input("Liga", m.get("league", ""), key=f"{k}-lg")
        m["home"] = c[1].text_input("Local", m["home"], key=f"{k}-h")
        m["away"] = c[2].text_input("Visita", m["away"], key=f"{k}-a")
        m["date"] = c[3].text_input("Fecha", m.get("date", ""), key=f"{k}-d")
        st.markdown("**Momios** — americano (`-110`, `+150`) o decimal (`1.91`, `2.50`)")
        for g, sels in m["odds"].items():
            cols = st.columns([1.4] + [1] * len(sels))
            cols[0].markdown(f"<br>**{g}**", unsafe_allow_html=True)
            for j, (s, o) in enumerate(sels.items()):
                if s == "line":
                    sels[s] = cols[j + 1].number_input("Línea del local" if g == "Spread" else "Línea",
                                                       value=float(o), step=0.5, key=f"{k}-o-{g}-{s}")
                else:
                    sels[s] = cols[j + 1].text_input(s, str(o), key=f"{k}-o-{g}-{s}")
        st.markdown("**Estadísticas del modelo**")
        cols = st.columns(4)
        for n, (key, v) in enumerate(m["inputs"].items()):
            m["inputs"][key] = cols[n % 4].number_input(
                engine.LABELS.get(key, key), value=float(v), step=0.01 if abs(v) < 5 else 0.5,
                format="%.3f" if abs(v) < 5 else "%.1f", key=f"{k}-in-{key}")
        st.markdown("**Jugadores** (side = home / away). Agrega o borra filas libremente.")
        pdf = pd.DataFrame(m.get("players", []), columns=engine.PLAYER_COLS)
        odds_cols = [c for c in ("odds", "over", "under") if c in pdf]
        pdf[odds_cols] = pdf[odds_cols].astype(str)
        edited = st.data_editor(pdf, num_rows="dynamic", use_container_width=True, key=f"{k}-pl",
                                column_config={"side": st.column_config.SelectboxColumn(options=["home", "away"])})
        m["players"] = [
            {c: (str(r[c]) if c in odds_cols else r[c] if c in ("name", "side") else float(r[c])) for c in pdf}
            for r in edited.to_dict("records") if r.get("name") and all(pd.notna(r[c]) for c in pdf)]
        b = st.columns(3)
        if b[0].button("💾 Guardar cambios", key=f"{k}-save", type="primary"):
            db.save_match(m)
            st.toast("Partido actualizado ✅")
        if b[1].button("➕ Guardar como partido nuevo", key=f"{k}-new"):
            db.save_match({**m, "id": None})
            st.rerun()
        if b[2].button("🗑️ Eliminar partido", key=f"{k}-del"):
            db.delete_match(match["id"])
            st.rerun()
    return m


def save_pick(sport_, label, r, stake):
    db.add_pick(sport_, label, r["Mercado"], r["Selección"], r["dec"], stake, r["p"], r["ev"])
    st.toast(f"Pick guardado: {r['Selección']} · ${stake:,.2f} ✅")


def market_table(df):
    t = pd.DataFrame({
        "Mercado": df["Mercado"], "Selección": df["Selección"], "Momio": df["dec"], "US": df["us"],
        "Prob. casa": df["fair"], "Prob. modelo": df["p"], "Ventaja": df["edge"], "EV": df["ev"],
        "Apostar": df["kelly"] * bankroll})
    color = lambda v: f"color: {'#006c10' if v > 0 else '#c0392b'}; font-weight: 600"
    return (t.style.format({"Momio": "{:.2f}", "US": "{:+d}", "Prob. casa": "{:.1%}", "Prob. modelo": "{:.1%}",
                            "Ventaja": "{:+.1%}", "EV": "{:+.1%}", "Apostar": "${:,.0f}"})
            .map(color, subset=["EV", "Ventaja"]))


def stake_text(kelly_f, ev=0.0):
    """Monto sugerido. Sin ventaja Kelly dice 0: si aun así lo juegas, que sea 1% como máximo."""
    if kelly_f > 0:
        return round(kelly_f * bankroll, 2), f"Sugerido: <b>${kelly_f * bankroll:,.2f}</b> ({kelly_f:.2%} del bankroll)"
    if ev < -0.03:
        return round(0.01 * bankroll, 2), "<b>No recomendado:</b> la casa cobra de más por esta combinación"
    return round(0.01 * bankroll, 2), f"Sin ventaja clara: si lo juegas, máximo <b>${0.01 * bankroll:,.0f}</b> (1%)"


def ev_html(ev):
    if ev > 0:
        return f"<div class='ev'>{ev:+.1%} <span style='font-size:.8rem;font-weight:600'>EV</span></div>"
    word = "Precio justo" if ev >= -0.03 else "Sin valor"
    return f"<div class='ev flat'>{word} <span style='font-size:.8rem;font-weight:600'>({ev:+.1%} EV)</span></div>"


SIGS = {}  # "Local vs Visita" → señales de tipsters de ese partido (se llena en cada ejecución)


@st.cache_data(ttl=1800, show_spinner=False)
def _covers_games(sport_):
    return tipsters.covers_games(sport_)


@st.cache_data(ttl=1800, show_spinner=False)
def _covers_details(sport_):
    """Consenso de todos los partidos de Covers del deporte, bajados en paralelo (uno por uno tardaba ~40 s)."""
    ids = [g["id"] for g in _covers_games(sport_)]

    def one(gid):
        try:
            return gid, tipsters.covers_detail(gid)
        except (OSError, ValueError):
            return gid, {}
    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(one, ids))


@st.cache_data(ttl=1800, show_spinner=False)
def _olbg(league):
    return tipsters.olbg_tips(league)


def tip_signals(mt):
    """Señales de tipsters de un partido (Covers para NBA/NFL, OLBG para fútbol). {} si no hay o la fuente falla."""
    label = f"{mt['home']} vs {mt['away']}"
    if label in SIGS:
        return SIGS[label]
    s = {}
    try:
        if mt["sport"] == "Fútbol":
            if mt.get("league") in tipsters.OLBG_LEAGUE:
                s = {k: {**v, "src": "OLBG"} for k, v in tipsters.olbg_signal(_olbg(mt["league"]), mt["home"], mt["away"]).items()}
        else:
            g = tipsters.covers_match(_covers_games(mt["sport"]), mt["home"], mt["away"], mt.get("date"))
            if g:
                s = {k: {**v, "src": "Covers", "url": f"{tipsters.COVERS}/matchupconsensusdetails/{g['id']}"}
                     for k, v in _covers_details(mt["sport"]).get(g["id"], {}).items()}
    except (OSError, ValueError, KeyError):
        s = {}
    SIGS[label] = s
    return s


def tip_for(label, group, sel):
    """(señal, tipo): 'ok' tipsters con el pick, 'warn' en contra, 'mid' divididos. None si no hay datos."""
    sig = SIGS.get(label) or {}
    s = tipsters.signal_for(sig, group, sel)
    if s:
        return s, "ok" if s["pct"] >= 55 else "warn" if s["pct"] <= 45 else "mid"
    other = next((v for k, v in sig.items() if k in ("home", "away", "draw") and v["src"] == "OLBG"), None)
    if other and group in ("1X2", "Moneyline") and other["pct"] >= 50:  # OLBG solo da la favorita: si es otra, avisa
        return other, "other"
    return None, None


def tip_html(label, group, sel):
    s, kind = tip_for(label, group, sel)
    if not s:
        return ""
    lead = f" · los que más ganan: <b>{s['lead']}%</b>" if s.get("lead") is not None else ""
    msg = {"ok": f"👥 <b>{s['pct']}%</b> de los tipsters van aquí{lead}",
           "warn": f"⚠️ Solo <b>{s['pct']}%</b> de los tipsters van aquí{lead}",
           "mid": f"👥 Tipsters divididos: <b>{s['pct']}%</b> aquí{lead}",
           "other": f"⚠️ Los tipsters prefieren otra cosa: {s.get('text', '')}"}[kind]
    return f"<div class='tipr {kind}'>{msg} <span>({s['n']} picks · {s['src']})</span></div>"


def pick_cards(top, prefix, label="", sport_=None):
    """Tarjetas de picks. Si las filas traen 'match'/'sport' (picks del día) se usan esos."""
    for c, (i, r) in zip(st.columns(3), top.iterrows()):
        stake, s_txt = stake_text(r["kelly"], r["ev"])
        lab = r.get("match") or label
        c.markdown(f"""<div class='pick{"" if r["ev"] > 0 else " flat"}'><div class='mk'>{r['Mercado']}{" · " + lab if r.get("match") else ""}</div>
<div class='sel'>{r['Selección']}</div>{ev_html(r['ev'])}
<div class='det'>Momio <b>{r['us']:+d}</b> ({r['dec']:.2f}) · se pega <b>~{r['p'] * 10:.1f} de cada 10</b> (la casa cree {r['fair'] * 10:.1f})<br>
{s_txt}</div>{tip_html(lab, r['Mercado'], r['Selección'])}</div>""", unsafe_allow_html=True)
        if c.button("➕ Guardar pick", key=f"save-{prefix}-{i}", use_container_width=True, type="primary"):
            save_pick(r.get("sport") or sport_ or sport, lab, r, stake)


TIER_INFO = {
    "seguro": ("🛡️ Picks seguros", "momio −400 a −150 · se pegan 6 a 8 de cada 10 · pagan poco"),
    "valor": ("💎 Picks de valor", "momio −149 a +250 · la casa paga de más en algo parejo"),
    "sonador": ("🚀 Soñadores", "momio +250 o más · se pegan 1 a 3 de cada 10 · pagan mucho"),
}


def tier_section(tiers, prefix, label="", sport_=None):
    for t, (title, sub) in TIER_INFO.items():
        st.markdown(f"<div class='tier'>{title}<span>{sub}</span></div>", unsafe_allow_html=True)
        if tiers[t].empty:
            st.caption("La casa aún no publica momios.")
            continue
        flag = tiers[t]["relleno"].iloc[0]
        if flag == "sin_valor":
            st.caption("⚠️ Ninguno con ventaja en este rango. Este es el mejor que hay: mira el % de valor antes de jugarlo.")
        elif flag == "fuera":
            st.caption("⚠️ La casa no tiene momios en este rango. Este es el más parecido del partido (fuera del rango).")
        pick_cards(tiers[t], f"{prefix}-{t}", label, sport_)


def parlay_card(c, pk, key, sport_, label, multi=False):
    def tip_small(r):
        s, kind = tip_for(r["match"] if multi else label, r["Mercado"], r["Selección"])
        return f" <span class='tsm {kind}'>👥 {s['pct']}%</span>" if s and kind != "other" else ""
    legs = "".join(f"<li>{(r['match'] + ' · ') if multi else ''}<b>{r['Selección']}</b> "
                   f"<span style='color:#666'>({r['Mercado']}, {r['us']:+d})</span>{tip_small(r)}</li>" for r in pk["legs"])
    stake, s_txt = stake_text(pk["kelly"], pk["ev"])
    c.markdown(f"""<div class='pick{"" if pk["ev"] > 0 else " flat"}'><div class='mk'>Parlay de {len(pk['legs'])} selecciones</div>
<div class='sel'>Paga {pk['us']:+d} ({pk['dec']:.2f})</div>{ev_html(pk['ev'])}<ul class='legs'>{legs}</ul>
<div class='det'>Se pega <b>~{pk['p'] * 10:.1f} de cada 10</b> · momio mínimo que debes aceptar: <b>{fair_american(pk['p']):+d}</b><br>
{s_txt}</div></div>""", unsafe_allow_html=True)
    if c.button("➕ Guardar parlay", key=f"parlay-{key}", use_container_width=True, type="primary"):
        r = {"Mercado": f"Parlay {len(pk['legs'])} selecciones", "dec": pk["dec"], "p": pk["p"], "ev": pk["ev"],
             "Selección": " + ".join((f"{x['match']}: " if multi else "") + x["Selección"] for x in pk["legs"])}
        save_pick(sport_, label, r, stake)


def sgp_section(m, res, df):
    st.markdown("#### 🧩 Crear apuesta (varias selecciones del mismo partido)")
    best = parlay.same_game(res, df, frac=frac, cap=cap)
    if best:
        for c, (k, pk) in zip(st.columns(3), sorted(best.items())):
            parlay_card(c, pk, f"sgp-{m['id']}-{k}", sport, f"{m['home']} vs {m['away']}")
    else:
        st.caption("No hay combinación de selecciones probables (50%+) que pague al menos 1.80.")
    help_box("Las selecciones de un mismo partido van <b>relacionadas</b> (si el favorito gana, suele haber más goles), "
             "así que la probabilidad sale de la simulación del partido completo, no de multiplicar. <b>Ojo:</b> la casa "
             "paga los “crear apuesta” por debajo del producto de momios: solo apuéstalo si te paga igual o más que "
             "el <b>momio mínimo</b> de la tarjeta.")
    with st.expander("🛠️ Arma tu propia crear apuesta"):
        legs_i = st.multiselect("Selecciones", list(df.index), key=f"sgp-own-{m['id']}",
                                format_func=lambda j: f"{df.at[j, 'Mercado']} · {df.at[j, 'Selección']} ({df.at[j, 'us']:+d})")
        if len(legs_i) >= 2:
            legs = [df.loc[j] for j in legs_i]
            pj = parlay.joint(res, legs)
            indep = float(np.prod([r["p_model"] for r in legs]))
            if pj is None:
                st.warning("Esa combinación no se puede calcular junta.")
            elif pj <= 0:
                st.error("Esas selecciones no pueden pasar a la vez.")
            else:
                pk = parlay.pack(legs, min(float(np.prod([r["p"] for r in legs])) * pj / indep, 0.99), frac, cap)
                parlay_card(st.columns(3)[0], pk, f"own-{m['id']}", sport, f"{m['home']} vs {m['away']}")


@st.cache_data(ttl=1800, show_spinner=False)
def game_info(sport_, league, eid):
    return extras.game_info(sport_, league, eid)


RES = {"W": ("G", "#008a17"), "L": ("P", "#dc3c3d"), "D": ("E", "#8a8f98"), "T": ("E", "#8a8f98")}
STATUS_ES = {"Out": "Fuera", "Injured Reserve": "Reserva de lesionados", "Day-To-Day": "Día a día",
             "Questionable": "Duda", "Doubtful": "Muy dudoso", "Suspension": "Suspendido"}
BODY_ES = {"Ankle": "Tobillo", "Knee": "Rodilla", "Calf": "Pantorrilla", "Hamstring": "Isquiotibial", "Groin": "Ingle",
           "Shoulder": "Hombro", "Back": "Espalda", "Foot": "Pie", "Hip": "Cadera", "Illness": "Enfermedad",
           "Concussion": "Conmoción", "Wrist": "Muñeca", "Hand": "Mano", "Achilles": "Aquiles", "Thigh": "Muslo",
           "Neck": "Cuello", "Elbow": "Codo", "Toe": "Dedo del pie", "Finger": "Dedo", "Rest": "Descanso",
           "Chest": "Pecho", "Quadriceps": "Cuádriceps", "Rib": "Costilla", "Abdomen": "Abdomen", "Not Injury Related": "No es lesión"}


def tipster_box(m, sig):
    lead = lambda k: f" (los que más ganan: {sig[k]['lead']}%)" if sig[k].get("lead") is not None else ""
    lines = []
    if "home" in sig and "away" in sig and sig["home"]["src"] == "Covers":
        lines.append(f"<b>Spread:</b> {m['home']} <b>{sig['home']['pct']}%</b>{lead('home')} · {m['away']} "
                     f"<b>{sig['away']['pct']}%</b>{lead('away')} <span class='sub'>— {sig['home']['n']} picks</span>")
    if "over" in sig and "under" in sig:
        lines.append(f"<b>Over/Under:</b> Over <b>{sig['over']['pct']}%</b>{lead('over')} · Under "
                     f"<b>{sig['under']['pct']}%</b>{lead('under')} <span class='sub'>— {sig['over']['n']} picks</span>")
    lines += [f"<b>Lo más repetido:</b> {v['text']}" for v in sig.values() if v["src"] == "OLBG"]
    src = next(iter(sig.values()))["src"] if sig else ""
    link = next((v["url"] for v in sig.values() if v.get("url")), "https://www.olbg.com/betting-tips/Football/1")
    body = "".join(f"<li>{x}</li>" for x in lines) or (
        "<li>Aún no hay tips publicados para este partido. Covers y OLBG suelen tenerlos 1 o 2 días antes.</li>")
    st.markdown(f"<div class='box'><div class='bt'>🗣️ Qué dicen los tipsters"
                f"{f' <a href={link} target=_blank style=font-size:.8rem>({src})</a>' if src else ''}</div><ul>{body}</ul>"
                "<div class='sub'>“Los que más ganan” = los tipsters con más ganancias en los concursos de Covers. "
                "Que todos vayan al mismo lado no garantiza nada: úsalo para confirmar, no como pick por sí solo.</div></div>",
                unsafe_allow_html=True)


def news_section(m, info):
    h, b = st.columns([5, 1])
    h.markdown("#### 🩺 Bajas, racha y noticias")
    if b.button("🔄 Actualizar", key=f"ref-{m['id']}", help="Vuelve a descargar bajas, noticias y props de ESPN",
                use_container_width=True):
        game_info.clear()
        st.rerun()
    cols = st.columns(2)
    for c, s, team in ((cols[0], "home", m["home"]), (cols[1], "away", m["away"])):
        form = "".join(f"<span class='chip' style='background:{RES.get(e['res'], ('?', '#8a8f98'))[1]}' "
                       f"title='{e['score']} vs {e['opp']}'>{RES.get(e['res'], ('?',))[0]}</span>"
                       for e in info["form"].get(s, []))
        inj = info["injuries"][s]
        ir = [i for i in inj if i["status"] == "Injured Reserve"]
        lines = "".join(f"<li>{'🔴' if i['status'] in ('Out', 'Suspension') else '🟠'} <b>{i['name']}</b> — "
                        f"{STATUS_ES.get(i['status'], i['status'])}{' · ' + BODY_ES.get(i['detail'], i['detail']) if i['detail'] else ''}</li>"
                        for i in inj if i["status"] != "Injured Reserve")
        if ir:
            lines += f"<li>⚪ {len(ir)} jugador(es) en reserva de lesionados: {', '.join(i['name'] for i in ir[:6])}{'…' if len(ir) > 6 else ''}</li>"
        if not inj:
            lines = ("<li>ESPN no publica bajas de fútbol para esta liga: revisa la alineación antes del partido.</li>"
                     if sport == "Fútbol" else "<li>✅ Sin bajas reportadas</li>")
        c.markdown(f"<div class='box'><div class='bt'>{team}</div>"
                   f"<div class='sub'>Últimos 5 (más reciente a la derecha): {form or '—'}</div><ul>{lines}</ul></div>",
                   unsafe_allow_html=True)
    if info["espn_home"] is not None:
        st.caption(f"📈 Pronóstico de ESPN: {m['home']} gana {info['espn_home']:.0%} · {m['away']} {1 - info['espn_home']:.0%}. "
                   "Compáralo con el de este modelo arriba: si coinciden, más confianza.")
    if info["news"]:
        st.markdown("<div class='box'><div class='bt'>📰 Noticias del partido (ESPN, en inglés)</div><ul>"
                    + "".join(f"<li><a href='{n['url']}' target='_blank'>{n['headline']}</a>"
                              f"<div class='sub'>{n['desc']}</div></li>" for n in info["news"]) + "</ul></div>",
                    unsafe_allow_html=True)


def props_section(m, info):
    pl = info["props"] or [{**s, "market": "Anotador (cualquier momento)", "target": None, "rel": None, "odds": ""}
                           for s in info["scorers"]]
    st.markdown("#### 🧍 Props de jugadores")
    if not pl:
        st.info("ESPN aún no tiene props para este partido.")
        return
    rows, view = props.prop_rows(pl, props.scales(sport, m["inputs"]), m["home"], m["away"])
    dfp = evaluate(rows, frac, cap, weight)
    if dfp.empty:
        help_box("La casa aún no publica precios de props para este partido. Aquí van las proyecciones del modelo y el "
                 "<b>momio justo</b>: si tu casa paga <b>más</b> que eso, hay valor. Vuelve a abrir el partido más cerca "
                 "de la hora del juego para ver los precios de DraftKings.")
    else:
        top = dfp[(dfp["ev"] > 0) & (dfp["p_model"] >= 0.30)].sort_values("ev", ascending=False).head(3)
        if top.empty:
            st.info("Ningún prop con valor ahora mismo (entre los que el modelo da 30% o más).")
        pick_cards(top, f"prop-{m['id']}", f"{m['home']} vs {m['away']}")
        help_box("Props de DraftKings tipo <b>“N+”</b> (por ejemplo, <i>20+ puntos</i>). El modelo proyecta al jugador con "
                 "su promedio de temporada ajustado al ritmo de este partido. Solo se recomiendan props que el modelo "
                 "da con 30% o más: en apuestas muy improbables los modelos se equivocan más.")
    v = pd.DataFrame(view)
    if len(dfp):
        v = v.merge(dfp[["Mercado", "Selección", "p", "ev", "kelly"]], on=["Mercado", "Selección"], how="left")
        v["Prob. modelo"] = v.pop("p").fillna(v["Prob. modelo"])  # la misma mezcla modelo/mercado que las tarjetas
    else:
        v["ev"], v["kelly"] = float("nan"), float("nan")
    c = st.columns([1, 1, 1])
    mk = c[0].selectbox("Mercado", ["Todos"] + sorted(v["Mercado"].unique()), key=f"pm-{m['id']}")
    who = c[1].selectbox("Jugador", ["Todos"] + sorted(v["Jugador"].unique()), key=f"pj-{m['id']}")
    only = c[2].toggle("Solo con valor (EV +)", key=f"pv-{m['id']}")
    v = v[((v["Mercado"] == mk) | (mk == "Todos")) & ((v["Jugador"] == who) | (who == "Todos"))]
    if only:
        v = v[v["ev"] > 0]
    v = v.sort_values("ev", ascending=False, na_position="last")
    color = lambda x: "" if pd.isna(x) else f"color: {'#006c10' if x > 0 else '#c0392b'}; font-weight: 600"
    st.dataframe(v.drop(columns=["Mercado"] if mk != "Todos" else []).style.format(
        {"Promedio": "{:.1f}", "Proyección hoy": "{:.1f}", "Prob. modelo": "{:.0%}", "Momio justo": "{:.2f}",
         "ev": lambda x: "—" if pd.isna(x) else f"{x:+.1%}", "kelly": lambda x: "—" if pd.isna(x) else f"{x:.2%}"})
                 .map(color, subset=["ev"]), hide_index=True, use_container_width=True, height=360,
                 column_config={"ev": "EV", "kelly": "Kelly", "Momio casa": "Momio DraftKings"})


# ---------------- Pestaña Análisis ----------------
def analysis_tab(match):
    st.markdown(f"""<div class='hero'><div class='lg'>{SPORT_LABEL[sport]} · {match.get('league', '')}</div>
<div class='vs'>{match['home']}<span>vs</span>{match['away']}</div>
<div class='when'>📅 {match.get('date', '')} (hora local) · Local: {match['home']}</div></div>""", unsafe_allow_html=True)
    if match.get("notes"):
        with st.expander("ℹ️ Fuente de los datos y avisos del modelo", expanded="momios" in match["notes"][:40]):
            st.markdown(match["notes"])
    elif not match.get("source"):
        st.warning("Partido de EJEMPLO con datos inventados. Carga partidos reales en la barra lateral.")
    m = editor(match)
    try:
        res = engine.analyze(m)
        df = evaluate(res["rows"], frac, cap, weight)
    except (ValueError, KeyError, ZeroDivisionError) as e:
        st.error(f"Revisa los datos en ✏️ Editar: {e}")
        return

    items = list(res["summary"].items())
    for start in range(0, len(items), 3):  # filas de 3 para que nada se recorte
        for c, (label, v) in zip(st.columns(3), items[start:start + 3]):
            if " – " in v:  # marcador: un renglón por equipo con su nombre
                a, b = v.split(" – ")
                c.markdown(f"<div class='score'><div class='lbl'>{label}</div>"
                           f"<div class='tm'><span>{m['home']}</span><b>{a}</b></div>"
                           f"<div class='tm'><span>{m['away']}</span><b>{b}</b></div></div>", unsafe_allow_html=True)
            else:
                c.metric(label, v)

    info = None
    if match.get("espn_id"):
        try:
            with st.spinner("Cargando bajas, noticias y props de ESPN…"):
                info = game_info(sport, match.get("league"), match["espn_id"])
        except (OSError, KeyError, ValueError) as e:
            st.warning(f"No se pudieron cargar bajas, noticias y props de ESPN: {e}")
    if info:
        news_section(m, info)
    if match.get("source"):
        with st.spinner("Buscando qué dicen los tipsters…"):
            tipster_box(m, tip_signals(match))

    if df.empty:
        st.markdown("#### 💲 Momios justos del modelo")
        help_box("La casa aún no publica momios para este partido. Estos son los momios <b>justos</b> según el modelo: "
                 "si tu casa de apuestas paga <b>más</b> que esto, hay valor. Escribe sus momios en ✏️ Editar.")
        f = pd.DataFrame(res["rows"])[["Mercado", "Selección", "p"]]
        f["Momio justo"] = (1 / f["p"]).round(2)
        f["US"] = f["p"].map(fair_american)
        st.dataframe(f.rename(columns={"p": "Probabilidad"}).style.format({"Probabilidad": "{:.1%}", "Momio justo": "{:.2f}", "US": "{:+d}"}),
                     hide_index=True, use_container_width=True)
    else:
        st.markdown("#### 🎯 Picks de este partido")
        tier_section(parlay.tiers(df), f"main-{m['id']}", f"{m['home']} vs {m['away']}")
        sgp_section(m, res, df)

        st.plotly_chart(charts.model_vs_book(df), use_container_width=True)
        help_box("Cada fila es una apuesta. <b>Azul</b> = probabilidad que calcula el modelo, <b>naranja</b> = la "
                 "que implica el momio de la casa (sin su comisión). Cuando la azul es más larga que la naranja, "
                 "el modelo cree que la casa está pagando de más → apuesta con valor (EV verde).")

        with st.expander("📋 Tabla completa de mercados y guardar cualquier otra apuesta"):
            st.dataframe(market_table(df), use_container_width=True, hide_index=True)
            c = st.columns([3, 1, 1])
            order = list(df.sort_values("ev", ascending=False).index)
            j = c[0].selectbox("Apuesta", order, key=f"other-{m['id']}",
                               format_func=lambda j: f"{df.at[j, 'Mercado']} · {df.at[j, 'Selección']} @ {df.at[j, 'dec']:.2f} "
                                                     f"(EV {df.at[j, 'ev']:+.1%})")
            stake = c[1].number_input("Monto ($)", min_value=0.0, value=100.0, step=10.0, key=f"amt-{m['id']}")
            c[2].markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            if c[2].button("Guardar", key=f"save-other-{m['id']}", use_container_width=True) and stake > 0:
                save_pick(sport, f"{m['home']} vs {m['away']}", df.loc[j], stake)

    if info:
        props_section(m, info)

    st.markdown("#### 📊 Cómo ve el partido el modelo")
    if "matrix" in res:
        a, b = st.columns([1.1, 1])
        a.plotly_chart(charts.heatmap(res["matrix"], m["home"], m["away"]), use_container_width=True)
        a.markdown("<div class='help'>💡 Filas = goles del local, columnas = goles de la visita. Más oscuro = más "
                   "probable. Abajo-izquierda son partidos cerrados (0-0, 1-0, 0-1).</div>", unsafe_allow_html=True)
        b.plotly_chart(charts.radar(res["radar"], m["home"], m["away"]), use_container_width=True)
        b.markdown("<div class='help'>💡 100 = equipo promedio de la liga. Cuanto más hacia afuera, mejor en esa "
                   "área (en defensa, afuera = recibe menos goles).</div>", unsafe_allow_html=True)
    else:
        a, b = st.columns(2)
        a.plotly_chart(charts.distribution(res["margin"], res["lines"]["spread"], "¿Por cuánto gana el local?",
                                           f"Puntos de diferencia ({m['home']} − {m['away']})"), use_container_width=True)
        a.markdown("<div class='help'>💡 10,000 partidos simulados. A la derecha del 0 gana el local. Las barras "
                   "oscuras (a la derecha de la línea naranja) son las simulaciones donde el local cubre el spread."
                   "</div>", unsafe_allow_html=True)
        b.plotly_chart(charts.distribution(res["total"], res["lines"]["total"], "¿Cuántos puntos habrá en total?",
                                           "Puntos totales del partido"), use_container_width=True)
        b.markdown("<div class='help'>💡 Barras oscuras = simulaciones que terminan en Over (más puntos que la línea "
                   "de la casa). Si son mayoría, el modelo inclina hacia el Over.</div>", unsafe_allow_html=True)
        a, b = st.columns(2)
        a.plotly_chart(charts.radar(res["radar"], m["home"], m["away"]), use_container_width=True)
        a.markdown("<div class='help'>💡 100 = equipo promedio. Más hacia afuera = mejor.</div>", unsafe_allow_html=True)
        if res.get("players"):
            names = [p["name"] for p in res["players"]]
            p = res["players"][names.index(b.selectbox("Puntos de jugador", names))]
            b.plotly_chart(charts.normal_curve(**p), use_container_width=True)

    if not df.empty:
        sim = simulate_bankroll(df, bank=bankroll)
        if sim:
            st.plotly_chart(charts.bankroll(sim), use_container_width=True)
            help_box(f"Si hicieras 100 apuestas como las recomendadas (con el monto sugerido), así podría moverse tu "
                     f"bankroll. La línea es el escenario típico; las bandas, lo que podría pasar con buena o mala racha. "
                     f"Terminas ganando en {sim['p_profit']:.0%} de los escenarios — <b>si el modelo acierta</b> "
                     f"sus probabilidades.")


# ---------------- Pestaña Historial ----------------
def history_tab():
    picks = db.list_picks()
    if picks.empty:
        st.info("Aún no hay picks. En **Análisis**, pulsa **➕ Guardar pick** en cualquier recomendación.")
        return
    settled = picks[picks.status.isin(["Ganada", "Perdida", "Push"])]
    won, lost = (settled.status == "Ganada").sum(), (settled.status == "Perdida").sum()
    staked, profit = settled.stake.sum(), settled.profit.sum()
    c = st.columns(6)
    c[0].metric("Liquidados", f"{len(settled)} / {len(picks)}")
    c[1].metric("Ganadas–Perdidas", f"{won}–{lost}", f"{won / (won + lost):.0%} acierto" if won + lost else None)
    c[2].metric("Ganancia", f"${profit:,.2f}")
    c[3].metric("Yield", f"{profit / staked:.1%}" if staked else "—", help="Ganancia / total apostado")
    c[4].metric("ROI", f"{profit / bankroll:.1%}", help="Ganancia / bankroll inicial")
    c[5].metric("EV medio", f"{picks.ev.mean():+.1%}")

    st.markdown("#### Tus picks")
    st.caption("Cuando termine el partido, cambia la columna **Estado** (doble clic) a Ganada, Perdida o Push.")
    view = picks[["id", "created", "sport", "match", "market", "selection", "odds", "stake", "ev", "status", "profit"]]
    edited = st.data_editor(
        view, hide_index=True, use_container_width=True, key="picks_ed",
        disabled=[c for c in view.columns if c != "status"],
        column_config={"id": "#", "created": "Guardado", "sport": "Deporte", "match": "Partido", "market": "Mercado",
                       "selection": "Selección",
                       "status": st.column_config.SelectboxColumn("Estado ✏️", options=db.STATUSES, required=True),
                       "odds": st.column_config.NumberColumn("Momio", format="%.2f"),
                       "stake": st.column_config.NumberColumn("Monto", format="$%.2f"),
                       "ev": st.column_config.NumberColumn("EV", format="%.3f"),
                       "profit": st.column_config.NumberColumn("Resultado", format="$%.2f")})
    changed = edited[edited.status != view.status]
    if not changed.empty:
        for r in changed.itertuples():
            db.set_status(r.id, r.status)
        st.rerun()

    if len(settled):
        f1, f2 = charts.history(picks, bankroll)
        a, b = st.columns(2)
        a.plotly_chart(f1, use_container_width=True)
        b.plotly_chart(f2, use_container_width=True)

    with st.expander("🗑️ Eliminar un pick"):
        pid = st.selectbox("Pick", picks.id, format_func=lambda i: f"#{i} · " + " · ".join(
            picks.loc[picks.id == i, ["match", "selection"]].iloc[0]))
        if st.button("Eliminar"):
            db.delete_pick(pid)
            st.rerun()


# ---------------- Pestaña Ingesta ----------------
def ingest_tab(match):
    st.markdown("""Importa partidos en **JSON** (mismo formato que las plantillas) o **CSV** (una fila por partido:
`sport, league, home, away, date`, una columna por estadística y columnas `odds:<Mercado>:<Selección>`).
Fuentes gratuitas para exportar CSV: FBref (xG fútbol), nflverse (EPA/play NFL), Basketball-Reference (NBA).""")
    up = st.file_uploader("Archivo CSV o JSON", type=["csv", "json"])
    if up:
        text = up.getvalue().decode("utf-8-sig")
        try:
            new = ingest.from_csv(text) if up.name.lower().endswith(".csv") else ingest.from_json(text)
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            st.error(f"Archivo inválido: {e}")
        else:
            st.dataframe(pd.DataFrame(new)[["sport", "league", "home", "away"]], hide_index=True)
            if st.button(f"Importar {len(new)} partido(s)", type="primary"):
                for m in new:
                    db.save_match({**m, "id": None})
                st.success("Importado. Selecciónalo en la barra lateral.")
    st.markdown("#### Plantillas y exportación")
    c = st.columns(3)
    if match:
        tpl = {k: v for k, v in match.items() if k != "id"}
        c[0].download_button("Plantilla JSON (partido actual)", json.dumps(tpl, ensure_ascii=False, indent=2),
                             "plantilla.json", "application/json")
        c[1].download_button("Plantilla CSV (partido actual)", ingest.to_csv(tpl), "plantilla.csv", "text/csv")
    every = [{k: v for k, v in m.items() if k != "id"} for m in db.list_matches()]
    c[2].download_button("Exportar todos los partidos (JSON)", json.dumps(every, ensure_ascii=False, indent=2),
                         "partidos.json", "application/json")


# ---------------- Pestaña Picks del día y parlays ----------------
def day_tab():
    st.markdown("Todos los partidos cargados (de cualquier deporte) que aún no empiezan, analizados de una vez. "
                "Para tener más opciones, carga más ligas o días en la barra lateral.")
    c = st.columns([2, 1])
    sports = c[0].multiselect("Deportes", list(ENGINES), default=list(ENGINES), key="day-sports",
                              format_func=lambda s: SPORT_LABEL[s])
    days = c[1].number_input("Próximos días", 1, 14, 3, key="day-days")
    now = datetime.now()
    frames, metas = [], []
    for mt in db.list_matches():
        try:
            when = datetime.strptime(mt.get("date", ""), "%Y-%m-%d %H:%M")
        except ValueError:
            continue
        if mt["sport"] not in sports or not now - timedelta(hours=1) <= when <= now + timedelta(days=days):
            continue
        try:
            d = evaluate(ENGINES[mt["sport"]].analyze(mt)["rows"], frac, cap, weight)
        except (ValueError, KeyError, ZeroDivisionError):
            continue
        if not d.empty:
            frames.append(d.assign(match=f"{mt['home']} vs {mt['away']}", sport=mt["sport"]))
            metas.append(mt)
    if not frames:
        st.info("No hay partidos próximos con momios. Carga partidos en la barra lateral (⬇️ Cargar partidos).")
        return
    df = pd.concat(frames, ignore_index=True)
    st.caption(f"{len(frames)} partidos con momios analizados.")

    with st.spinner("Buscando qué dicen los tipsters de cada partido…"):
        for mt in metas:
            tip_signals(mt)

    st.markdown("#### 🔥 Modelo y tipsters coinciden")
    help_box("Picks donde el modelo ve valor (o precio justo) <b>y</b> la mayoría de los tipsters va al mismo lado "
             "(60% o más; en NBA/NFL, también los que más ganan). Es lo más “se repite mucho” del día.")
    ok_rows = []
    for i, r in parlay.sane(df).iterrows():
        s, kind = tip_for(r["match"], r["Mercado"], r["Selección"])
        if (r["ev"] > -0.03 and kind == "ok" and s["pct"] >= 60 and s["n"] >= (20 if s["src"] == "Covers" else 5)
                and (s.get("lead") is None or s["lead"] >= 55)):
            ok_rows.append(i)
    hot = df.loc[ok_rows].sort_values("ev", ascending=False).head(6)
    if hot.empty:
        st.caption("Hoy no hay picks donde coincidan. Los tipsters suelen publicar 1 o 2 días antes del partido.")
    for start in range(0, len(hot), 3):
        pick_cards(hot.iloc[start:start + 3], f"hot-{start}")

    st.markdown("#### 🎯 Mejores picks del día")
    tier_section(parlay.tiers(df, n=3), "day")

    st.markdown("#### 🔗 Parlays entre partidos")
    help_box("Una selección por partido. Como los partidos no dependen uno del otro, la probabilidad del parlay es "
             "multiplicar la de cada selección. Cada selección que agregas multiplica el premio <b>y también el riesgo</b>: "
             "un parlay de 4 con selecciones de 70% se pega solo 1 de cada 4 veces.")
    ok = parlay.sane(df)
    label = lambda pk: "Mixto" if len({r["sport"] for r in pk["legs"]}) > 1 else pk["legs"][0]["sport"]
    groups = [
        ("🛡️ Parlay de favoritos", "Puros favoritos (−400 a −150) combinados para que paguen momio positivo.",
         ok[(ok["us"] >= -400) & (ok["us"] <= -150) & (ok["ev"] > -0.03)], True),
        ("💎 Parlay de valor", "Selecciones que se pegan 5+ de cada 10 y donde la casa paga de más.",
         ok[(ok["ev"] > 0) & (ok["p"] >= 0.5)], False),
        ("🔥 Parlay modelo + tipsters", "Solo selecciones donde coinciden el modelo y la mayoría de los tipsters.",
         df.loc[ok_rows], False),
    ]
    for gi, (title, sub, cands, safe) in enumerate(groups):
        st.markdown(f"<div class='tier'>{title}<span>{sub}</span></div>", unsafe_allow_html=True)
        best = parlay.multi_game([r for _, r in cands.iterrows()], frac=frac, cap=cap, safe=safe)
        if not best:
            st.caption("No hay suficientes selecciones de partidos distintos para armarlo. Carga más partidos.")
            continue
        for c, (k, pk) in zip(st.columns(3), sorted(best.items())):
            parlay_card(c, pk, f"day-{gi}-{k}", label(pk), f"Parlay {k} partidos", multi=True)


tabs = st.tabs(["📊 Análisis", "🔗 Picks del día y parlays", "📒 Historial y resultados", "📥 Importar datos"])
with tabs[0]:
    if match:
        analysis_tab(match)
    else:
        st.markdown(f"""<div class='hero'><div class='lg'>{SPORT_LABEL[sport]}</div>
<div class='vs'>Aún no hay partidos cargados</div>
<div class='when'>👈 En la barra lateral pulsa <b>⬇️ Cargar partidos</b> para traer los partidos reales con sus momios.</div></div>""",
                    unsafe_allow_html=True)
with tabs[1]:
    day_tab()
with tabs[2]:
    history_tab()
with tabs[3]:
    ingest_tab(match)
