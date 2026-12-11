"""Gráficas Plotly, tema claro con paleta validada (azul = local / modelo, naranja = visita / casa)."""
import numpy as np
import plotly.graph_objects as go

SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
HOME, AWAY, GOOD, BAD = "#257de0", "#f47230", "#008a17", "#dc3c3d"
SEQ = [[0, "#ffffff"], [0.15, "#cce3fd"], [0.4, "#84b9f3"], [0.7, "#2370cd"], [1, "#0e3d7e"]]
FONT = "Inter, 'Segoe UI', system-ui, sans-serif"


def _layout(fig, title, height=380, **kw):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK, family=FONT), x=0, xanchor="left"),
        height=height, template="plotly_white", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=INK2, size=12), margin=dict(l=55, r=20, t=70, b=80),
        hoverlabel=dict(font_family=FONT, bgcolor="white"),
        legend=dict(orientation="h", y=-0.2, yanchor="top", x=0, xanchor="left"), **kw)
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    return fig


def model_vs_book(df):
    """Barra azul = lo que cree el modelo; naranja = lo que cree la casa (sin su comisión)."""
    d = df.sort_values("edge")
    label = d["Mercado"].str.replace("Over/Under ", "Goles ") + " · " + d["Selección"]
    fig = go.Figure()
    fig.add_bar(y=label, x=d["fair"] * 100, orientation="h", name="Casa (sin comisión)",
                marker=dict(color=AWAY, cornerradius=4), hovertemplate="Casa: %{x:.1f}%<extra></extra>")
    fig.add_bar(y=label, x=d["p"] * 100, orientation="h", name="Modelo",
                marker=dict(color=HOME, cornerradius=4), hovertemplate="Modelo: %{x:.1f}%<extra></extra>",
                text=[f"{e:+.1%} EV" if e > 0 else "" for e in d["ev"]], textposition="outside",
                textfont=dict(color=GOOD, size=11))
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    fig.update_xaxes(title="Probabilidad (%)", ticksuffix="%", range=[0, max(d["p"].max(), d["fair"].max()) * 118])
    return _layout(fig, "Modelo vs Casa: ¿quién le da más probabilidad?", max(320, 46 * len(d) + 140))


def heatmap(m, home, away):
    z = m * 100
    fig = go.Figure(go.Heatmap(
        z=z, x=list(range(6)), y=list(range(6)), colorscale=SEQ, xgap=2, ygap=2, showscale=False,
        text=[[f"{v:.1f}%" for v in r] for r in z], texttemplate="%{text}", textfont=dict(size=12),
        hovertemplate=f"{home} %{{y}} – %{{x}} {away}<br>%{{z:.2f}}%<extra></extra>"))
    fig.update_xaxes(title=f"Goles de {away}", dtick=1, side="bottom")
    fig.update_yaxes(title=f"Goles de {home}", dtick=1)
    return _layout(fig, "¿Cómo puede terminar? Probabilidad de cada marcador", 440)


def distribution(values, book_line, title, xlabel):
    """Histograma de las 10,000 simulaciones con la línea de la casa y la media del modelo."""
    lo, hi = np.percentile(values, [0.5, 99.5])
    above = None if book_line is None else (values > book_line).mean()
    counts, edges = np.histogram(values, bins=np.arange(np.floor(lo) - 0.5, np.ceil(hi) + 1.5))
    xs = (edges[:-1] + edges[1:]) / 2
    colors = HOME if book_line is None else np.where(xs > book_line, HOME, "#b6d5f8")
    fig = go.Figure(go.Bar(x=xs, y=counts / len(values) * 100, marker=dict(color=colors), width=0.85,
                           hovertemplate="%{x:.0f}: %{y:.2f}% de simulaciones<extra></extra>"))
    mu = float(np.mean(values))
    fig.add_vline(mu, line=dict(color=INK, width=2))
    sub = f"<br><sup>━ modelo {mu:.1f}"
    if book_line is not None:
        fig.add_vline(book_line, line=dict(color=AWAY, width=2.5, dash="dash"))
        sub += f"  ┅ casa {book_line:g}  ·  {above:.0%} a la derecha"
    fig.update_xaxes(title=xlabel, range=[lo - 1, hi + 1])
    fig.update_yaxes(title="% de simulaciones", ticksuffix="%")
    return _layout(fig, title + sub + "</sup>", showlegend=False)


def normal_curve(name, proj, sd, line):
    x = np.linspace(proj - 4 * sd, proj + 4 * sd, 300)
    y = np.exp(-0.5 * ((x - proj) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)) * 100
    fig = go.Figure()
    fig.add_scatter(x=x[x >= line], y=y[x >= line], fill="tozeroy", line=dict(color=HOME, width=2),
                    name="Over (más que la línea)", hovertemplate="%{x:.1f} pts<extra></extra>")
    fig.add_scatter(x=x[x <= line], y=y[x <= line], fill="tozeroy", line=dict(color=AWAY, width=2),
                    name="Under (menos)", hovertemplate="%{x:.1f} pts<extra></extra>")
    fig.add_vline(line, line=dict(color=INK, width=1, dash="dash"))
    fig.update_xaxes(title="Puntos del jugador")
    fig.update_yaxes(title="Probabilidad (%)")
    return _layout(fig, f"{name}: proyección {proj:.1f} pts · línea {line:g}", 340)


def radar(r, home, away):
    cats = r["categories"] + r["categories"][:1]
    fig = go.Figure()
    for name, vals, color in ((home, r["home"], HOME), (away, r["away"], AWAY)):
        fig.add_scatterpolar(r=vals + vals[:1], theta=cats, name=name, fill="toself", opacity=0.6,
                             line=dict(color=color, width=2),
                             hovertemplate="%{theta}: %{r:.0f}<extra>" + name + "</extra>")
    fig.update_polars(bgcolor=SURFACE, radialaxis=dict(gridcolor=GRID, linecolor=AXIS, showticklabels=False),
                      angularaxis=dict(gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=INK, size=12)))
    return _layout(fig, "Fuerza de cada equipo (100 = promedio de la liga; más grande = mejor)", 420)


def bankroll(sim):
    x, (p5, p25, p50, p75, p95) = sim["x"], sim["pct"]
    fig = go.Figure()
    fig.add_scatter(x=x, y=p95, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=x, y=p5, fill="tonexty", fillcolor="rgba(37,125,224,0.12)", line=dict(width=0),
                    name="9 de cada 10 escenarios", hoverinfo="skip")
    fig.add_scatter(x=x, y=p75, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=x, y=p25, fill="tonexty", fillcolor="rgba(37,125,224,0.25)", line=dict(width=0),
                    name="La mitad de los escenarios", hoverinfo="skip")
    fig.add_scatter(x=x, y=p50, line=dict(color=HOME, width=2.5), name="Escenario típico",
                    hovertemplate="Apuesta %{x}: $%{y:,.0f}<extra>Típico</extra>")
    fig.add_hline(sim["bank"], line=dict(color=AXIS, width=1, dash="dot"))
    fig.update_xaxes(title="Número de apuestas")
    fig.update_yaxes(title="Tu bankroll", tickprefix="$")
    return _layout(fig, "Si repitieras estas apuestas 100 veces (simulación)", 400, hovermode="x unified")


def history(df, bank):
    """Dos gráficas separadas (bankroll y yield acumulado) — sin doble eje."""
    s = df[df.status.isin(["Ganada", "Perdida", "Push"])].reset_index(drop=True)
    n = np.arange(1, len(s) + 1)
    profit, staked = s.profit.cumsum(), s.stake.cumsum()
    dt = 1 if len(s) < 25 else None
    f1 = go.Figure(go.Scatter(x=n, y=bank + profit, line=dict(color=HOME, width=2.5), mode="lines+markers",
                              marker=dict(size=9, color=[GOOD if p > 0 else BAD if p < 0 else INK2 for p in s.profit],
                                          line=dict(color=SURFACE, width=2)),
                              customdata=s[["match", "selection"]],
                              hovertemplate="Pick %{x}: $%{y:,.2f}<br>%{customdata[0]} · %{customdata[1]}<extra></extra>"))
    f1.add_hline(bank, line=dict(color=AXIS, width=1, dash="dot"))
    f1.update_xaxes(title="Picks liquidados", dtick=dt)
    f1.update_yaxes(title="Bankroll", tickprefix="$")
    f2 = go.Figure(go.Scatter(x=n, y=profit / staked * 100, line=dict(color=HOME, width=2.5), mode="lines+markers",
                              marker=dict(size=9, color=HOME, line=dict(color=SURFACE, width=2)),
                              hovertemplate="Pick %{x}: %{y:.2f}%<extra></extra>"))
    f2.add_hline(0, line=dict(color=AXIS, width=1, dash="dot"))
    f2.update_xaxes(title="Picks liquidados", dtick=dt)
    f2.update_yaxes(title="Yield", ticksuffix="%")
    return (_layout(f1, "Tu bankroll después de cada pick (verde = ganada, rojo = perdida)", 360, showlegend=False),
            _layout(f2, "Yield acumulado: ganancia por cada $100 apostados", 360, showlegend=False))
