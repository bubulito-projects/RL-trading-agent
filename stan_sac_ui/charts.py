"""Graphiques Plotly de l'app (une fonction = une figure, aucune dépendance à Streamlit)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import fmt

# Couleurs : une seule couleur forte (l'agent), le marché en gris.
AGENT = "#257de0"
MARKET = "#8c8c8c"
POSITION = "#f47230"
SECOND = "#6a4ce2"
BUY = "#0aac23"
SELL = "#dc3c3d"
REF = "#a8a8a8"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
INITIAL = 1000.0  # valeur de départ du portefeuille

PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def _base(fig: go.Figure, height: int, title: str | None = None, legend_bottom: bool = False,
          bottom: int = 64) -> go.Figure:
    """Mise en page commune. legend_bottom : légende sous le graphique, dans une marge de
    `bottom` px (sous les étiquettes de l'axe x, pour ne jamais les chevaucher)."""
    if legend_bottom:
        legend = dict(orientation="h", x=0, xanchor="left", yref="container", y=0.0, yanchor="bottom")
    else:
        legend = dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom")
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=56 if title else 30, b=bottom if legend_bottom else 8),
        hovermode="x unified",
        separators=", ",
        font=dict(family=FONT),
        uirevision="keep",  # garde le zoom entre deux rafraîchissements
        legend=dict(legend, bgcolor="rgba(0,0,0,0)"),
    )
    if title:
        fig.update_layout(title=dict(text=title, x=0, xanchor="left", font=dict(size=15)))
    for ann in fig.layout.annotations:  # titres des sous-graphes : discrets, alignés à gauche
        if getattr(ann, "yref", None) == "paper":
            ann.update(font=dict(size=12), x=0, xanchor="left")
    return fig


def _to_float(seq: Sequence[Any], n: int) -> np.ndarray:
    return pd.to_numeric(pd.Series(list(seq[:n])), errors="coerce").to_numpy(dtype=float)


def _to_dates(seq: Sequence[Any], n: int) -> pd.DatetimeIndex:
    x = pd.to_datetime(pd.Series(list(seq[:n])), errors="coerce", utc=False)
    x = pd.DatetimeIndex(x)
    if x.tz is not None:
        x = x.tz_localize(None)  # plotly affiche l'heure « murale »
    return x


def rangebreaks_for(x: pd.DatetimeIndex, max_gaps: int = 400) -> list[dict]:
    """Masque les trous de l'axe du temps (nuits et week-ends des actions / indices, coupure
    du week-end de l'or et de l'EURUSD...) pour éviter les longs segments plats.
    Rien pour les cryptos (cotées 24 h/24, 7 j/7)."""
    x = pd.DatetimeIndex(x[~x.isna()]).sort_values().unique()
    if len(x) < 3:
        return []
    diffs = np.diff(x.asi8)  # en ns
    step = int(np.median(diffs))
    if step <= 0:
        return []
    idx = np.where(diffs > 1.5 * step)[0]
    if len(idx) == 0 or len(idx) > max_gaps:
        return []
    groups: dict[int, list[str]] = {}
    for i in idx:
        hidden = int(diffs[i]) - step  # on garde un pas d'écart entre les deux côtés du trou
        start = x[i] + pd.Timedelta(step, unit="ns")
        groups.setdefault(hidden, []).append(start.isoformat())
    return [dict(values=v, dvalue=k // 1_000_000) for k, v in groups.items()]  # dvalue en ms


def _date_ticks(x: pd.DatetimeIndex) -> str:
    x = x[~x.isna()]
    if len(x) == 0:
        return "%d/%m"
    span_days = (x.max() - x.min()).total_seconds() / 86400
    return "%d/%m" if span_days <= 120 else "%m/%Y"


# --------------------------------------------------------------------------- agent
def agent_figure(dates, close, position, portfolio, buy_and_hold=None, *, deadband: float = 0.1,
                 position_range=(0.0, 1.0), title: str | None = None, height: int = 640,
                 max_markers: int = 600, uirevision: str | None = None) -> go.Figure:
    """Ce que fait l'agent : prix (+ achats/ventes), position, portefeuille vs buy & hold.
    uirevision : le zoom de l'utilisateur est gardé tant que cette valeur ne change pas
    (ex. « run-épisode ») ; None = « keep »."""
    n = min(len(dates), len(close), len(position), len(portfolio))
    x = _to_dates(dates, n)
    price = _to_float(close, n)
    pos = _to_float(position, n)
    pf = _to_float(portfolio, n)
    if buy_and_hold is not None and len(buy_and_hold) >= n:
        bh = _to_float(buy_and_hold, n)
    else:
        bh = pf[0] * price / price[0] if n else np.array([])

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.42, 0.2, 0.38],
        subplot_titles=("Prix de l'actif (▲ achat, ▼ vente)",
                        "Position de l'agent (part du portefeuille investie)",
                        "Valeur du portefeuille : agent vs buy & hold"),
    )
    fig.add_trace(go.Scatter(x=x, y=price, name="Prix", mode="lines", showlegend=False,
                             line=dict(color=MARKET, width=1.4),
                             hovertemplate="%{y:,.5~g}<extra>Prix</extra>"), row=1, col=1)

    # Marqueurs d'achat / vente : tous les changements de position (avec une bande morte, ils
    # font tous au moins `deadband` ; sans bande morte, même les plus petits sont des trades)
    if n > 1:
        diff = np.diff(pos, prepend=pos[0])
        thr = float(deadband) * 0.999 if deadband and float(deadband) > 0 else 1e-9
        prev = np.concatenate([[pos[0]], pos[:-1]]) * 100
        n_marks = int(np.sum(np.abs(np.nan_to_num(diff)) >= thr))
        size = 10 if n_marks <= 60 else 8 if n_marks <= 200 else 6  # plus petits quand il y en a beaucoup
        for mask_fn, name, symbol, color in (
            (lambda d: d >= thr, "Achat", "triangle-up", BUY),
            (lambda d: d <= -thr, "Vente", "triangle-down", SELL),
        ):
            idx = np.where(mask_fn(np.nan_to_num(diff)))[0]
            label = name
            if len(idx) > max_markers:  # trop de trades : on garde les plus gros
                idx = np.sort(idx[np.argsort(-np.abs(diff[idx]))[:max_markers]])
                label = f"{name} ({max_markers} plus gros)"
            if len(idx) == 0:
                continue
            fig.add_trace(go.Scatter(
                x=x[idx], y=price[idx], mode="markers", name=label,
                marker=dict(symbol=symbol, size=size, color=color,
                            line=dict(width=1 if size >= 8 else 0, color="white")),
                customdata=np.c_[prev[idx], pos[idx] * 100],
                hovertemplate=name + " : %{customdata[0]:.0f} % → %{customdata[1]:.0f} %<extra></extra>",
            ), row=1, col=1)

    fig.add_trace(go.Scatter(x=x, y=pos, name="Position", mode="lines", showlegend=False,
                             line=dict(color=POSITION, width=1.4, shape="hv"),
                             fill="tozeroy", fillcolor="rgba(244,114,48,0.22)",
                             hovertemplate="%{y:.0%}<extra>Position</extra>"), row=2, col=1)

    fig.add_trace(go.Scatter(x=x, y=bh, name="Buy & hold", mode="lines",
                             line=dict(color=MARKET, width=1.6, dash="dash"),
                             hovertemplate="%{y:,.0f}<extra>Buy & hold</extra>"), row=3, col=1)
    fig.add_trace(go.Scatter(x=x, y=pf, name="Agent", mode="lines",
                             line=dict(color=AGENT, width=2.2),
                             hovertemplate="%{y:,.0f}<extra>Agent</extra>"), row=3, col=1)

    lo, hi = (list(position_range) + [0.0, 1.0])[:2]
    fig.update_yaxes(range=[min(0.0, float(lo)) - 0.03, max(1.0, float(hi)) + 0.03],
                     tickformat=".0%", row=2, col=1)
    fig.update_yaxes(tickformat=",.0f", row=3, col=1)
    fig.update_xaxes(tickformat=_date_ticks(x), hoverformat="%d/%m/%Y %H:%M",
                     rangebreaks=rangebreaks_for(x), showspikes=True, spikemode="across",
                     spikesnap="cursor", spikethickness=1, spikedash="solid", spikecolor=REF)
    fig = _base(fig, height, title, legend_bottom=True, bottom=60)
    if uirevision is not None:
        fig.update_layout(uirevision=str(uirevision))
    return fig


def overview_figure(dates, portfolio, buy_and_hold, *, height: int = 300, max_points: int = 4000) -> go.Figure:
    """Vue d'ensemble légère (portefeuille vs buy & hold) sur une longue période."""
    n = min(len(dates), len(portfolio), len(buy_and_hold))
    step = max(1, math.ceil(n / max_points))
    x = _to_dates(dates, n)[::step]
    pf = _to_float(portfolio, n)[::step]
    bh = _to_float(buy_and_hold, n)[::step]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=bh, name="Buy & hold", mode="lines",
                             line=dict(color=MARKET, width=1.5, dash="dash"),
                             hovertemplate="%{y:,.0f}<extra>Buy & hold</extra>"))
    fig.add_trace(go.Scatter(x=x, y=pf, name="Agent", mode="lines", line=dict(color=AGENT, width=2),
                             hovertemplate="%{y:,.0f}<extra>Agent</extra>"))
    fig.update_xaxes(tickformat=_date_ticks(x), hoverformat="%d/%m/%Y %H:%M")
    fig.update_yaxes(tickformat=",.0f", title_text="Valeur (départ = 1 000)")
    return _base(fig, height)


# --------------------------------------------------------------------------- entraînement
def episodes_figure(episodes: list[dict], window: int = 20, height: int = 430) -> go.Figure | None:
    """Valeur du portefeuille en fin d'épisode d'entraînement + activité de trading."""
    df = pd.DataFrame(episodes)
    if df.empty or "final_valuation" not in df:
        return None
    if "step" not in df:
        df["step"] = np.arange(1, len(df) + 1)
    for col in ("step", "final_valuation", "market_return_pct", "trades_pct", "mean_position"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["step", "final_valuation"]).sort_values("step")
    if df.empty:
        return None
    w = int(min(window, max(1, len(df))))
    roll = lambda s: s.rolling(w, min_periods=1).mean()  # noqa: E731
    has_market = "market_return_pct" in df and df["market_return_pct"].notna().any()
    market = INITIAL * (1 + df["market_return_pct"] / 100) if has_market else None
    dataset = df["dataset"].map(fmt.dataset_label) if "dataset" in df else pd.Series([""] * len(df))

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, row_heights=[0.68, 0.32],
                        subplot_titles=("Valeur en fin d'épisode (départ = 1 000)",
                                        "Activité de trading (moyenne glissante)"))
    custom = np.c_[dataset.to_numpy(dtype=object),
                   (market if market is not None else pd.Series([np.nan] * len(df))).to_numpy()]
    fig.add_trace(go.Scatter(
        x=df["step"], y=df["final_valuation"], mode="markers", name="1 épisode",
        marker=dict(color=AGENT, size=6, opacity=0.5),
        customdata=custom,
        hovertemplate="%{y:,.0f} — %{customdata[0]} (marché : %{customdata[1]:,.0f})<extra>Épisode</extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["step"], y=roll(df["final_valuation"]), mode="lines",
                             name=f"Agent (moy. {w} épisodes)", line=dict(color=AGENT, width=2.5),
                             hovertemplate="%{y:,.0f}<extra>Agent (moy.)</extra>"), row=1, col=1)
    if market is not None:
        fig.add_trace(go.Scatter(x=df["step"], y=roll(market), mode="lines",
                                 name="Marché (moy.)",
                                 line=dict(color=MARKET, width=2, dash="dash"),
                                 hovertemplate="%{y:,.0f}<extra>Marché (moy.)</extra>"), row=1, col=1)
    fig.add_hline(y=INITIAL, line=dict(color=REF, width=1, dash="dot"), row=1, col=1)

    if "trades_pct" in df:
        fig.add_trace(go.Scatter(x=df["step"], y=roll(df["trades_pct"]), mode="lines",
                                 name="Heures avec trade", line=dict(color=POSITION, width=2),
                                 hovertemplate="%{y:.1f} %<extra>Trades</extra>"), row=2, col=1)
    if "mean_position" in df:
        fig.add_trace(go.Scatter(x=df["step"], y=roll(df["mean_position"] * 100), mode="lines",
                                 name="Position moyenne", line=dict(color=SECOND, width=2),
                                 hovertemplate="%{y:.0f} %<extra>Position moy.</extra>"), row=2, col=1)
    fig.update_yaxes(tickformat=",.0f", row=1, col=1)
    fig.update_yaxes(ticksuffix=" %", rangemode="tozero", row=2, col=1)
    fig.update_xaxes(tickformat=",.0f")
    return _base(fig, height, legend_bottom=True, bottom=78)


def evals_figure(evals: list[dict], buy_and_hold: float, height: int = 430) -> go.Figure | None:
    """Score moyen (9 datasets) à chaque évaluation intermédiaire, vs buy & hold."""
    df = pd.DataFrame(evals)
    if df.empty or "score" not in df or "step" not in df:
        return None
    df["step"] = pd.to_numeric(df["step"], errors="coerce")
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df.dropna(subset=["step", "score"]).sort_values("step")
    if df.empty:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["step"], y=df["score"], mode="lines+markers", name="Agent",
                             line=dict(color=AGENT, width=2.2), marker=dict(size=9, color=AGENT),
                             hovertemplate="%{y:,.0f}<extra>Agent</extra>"))
    best = df.loc[df["score"].idxmax()]
    fig.add_trace(go.Scatter(x=[best["step"]], y=[best["score"]], mode="markers", name="Meilleur",
                             marker=dict(symbol="star", size=16, color=AGENT, line=dict(width=1.5, color="white")),
                             hovertemplate="%{y:,.0f}<extra>Meilleur</extra>"))
    has_bh = buy_and_hold is not None and math.isfinite(buy_and_hold)
    if has_bh:
        fig.add_hline(y=buy_and_hold, line=dict(color=MARKET, width=1.6, dash="dash"),
                      annotation_text=f"Buy & hold {fmt.num(buy_and_hold)}", annotation_position="top left",
                      annotation_font=dict(color=MARKET, size=11))
    lo = min(df["score"].min(), buy_and_hold) if has_bh else df["score"].min()
    hi = max(df["score"].max(), buy_and_hold) if has_bh else df["score"].max()
    pad = max(50.0, 0.08 * (hi - lo))
    fig.update_yaxes(range=[lo - pad, hi + pad], tickformat=",.0f",
                     title_text="Valeur finale moyenne")
    fig.update_xaxes(title_text="Pas d'entraînement", tickformat=",.0f")
    if len(df) == 1:
        s = float(df["step"].iloc[0])
        fig.update_xaxes(range=[s * 0.5, s * 1.5])
    return _base(fig, height)


SAC_CURVES = [
    ("train/actor_loss", "Perte de l'acteur"),
    ("train/critic_loss", "Perte des critiques"),
    ("train/ent_coef", "Coefficient d'entropie (exploration)"),
    ("rollout/ep_rew_mean", "Récompense moyenne par épisode"),
]


def sac_figure(metrics: list[dict], height: int = 480) -> go.Figure | None:
    df = pd.DataFrame(metrics)
    if df.empty or "step" not in df:
        return None
    df["step"] = pd.to_numeric(df["step"], errors="coerce")
    df = df.dropna(subset=["step"]).sort_values("step")
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.16, horizontal_spacing=0.08,
                        subplot_titles=[t for _, t in SAC_CURVES])
    for i, (key, title) in enumerate(SAC_CURVES):
        r, c = divmod(i, 2)
        if key not in df:
            continue
        y = pd.to_numeric(df[key], errors="coerce")
        fig.add_trace(go.Scatter(x=df["step"], y=y, mode="lines", name=title, showlegend=False,
                                 line=dict(color=AGENT, width=1.8),
                                 hovertemplate="%{y:.4g}<extra>" + title + "</extra>"),
                      row=r + 1, col=c + 1)
    if "train/ent_coef" in df and (pd.to_numeric(df["train/ent_coef"], errors="coerce") > 0).all():
        fig.update_yaxes(type="log", row=2, col=1)
    fig.update_xaxes(tickformat=",.0f")
    fig.update_layout(hovermode="closest")
    return _base(fig, height)


def per_dataset_figure(datasets: list[str], agent: list[float], buy_and_hold: list[float] | None,
                       height: int = 360) -> go.Figure:
    """Barres groupées agent vs buy & hold par dataset (échelle log : DOGE écrase le reste)."""
    labels = [fmt.dataset_label(d) for d in datasets]
    fig = go.Figure()
    if buy_and_hold is not None:
        fig.add_trace(go.Bar(x=labels, y=buy_and_hold, name="Buy & hold", marker_color=MARKET,
                             hovertemplate="%{y:,.0f}<extra>Buy & hold</extra>"))
    fig.add_trace(go.Bar(x=labels, y=agent, name="Agent", marker_color=AGENT,
                         hovertemplate="%{y:,.0f}<extra>Agent</extra>"))
    fig.add_hline(y=INITIAL, line=dict(color=REF, width=1, dash="dot"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06)
    fig.update_yaxes(type="log", tickformat=",.0f", title_text="Valeur finale (échelle log)")
    return _base(fig, height)



# --------------------------------------------------------------------------- comparaison de runs
# Couleurs des groupes de seeds : ordre fixe (validé daltonisme, palette de référence de
# l'app), jamais recyclé. Au-delà de 8 groupes : gris.
GROUP_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER = "#8c8c8c"
# Échelle divergente : rouge (pire que le buy & hold) <-> gris neutre (0) <-> bleu (mieux)
DIVERGING = [[0.0, "#a3191b"], [0.25, "#ec4647"], [0.5, "#efefef"], [0.75, "#519ced"], [1.0, "#1757ac"]]
BH2 = "#5c5c5c"


def group_color(i: int) -> str:
    return GROUP_COLORS[i] if 0 <= i < len(GROUP_COLORS) else OTHER


def _ref_lines(fig: go.Figure, buy_and_hold: float | None, bh_x2: float | None) -> int:
    """Lignes horizontales de référence (au-dessus des barres) : buy & hold, et buy & hold avec
    levier ×2. Leur valeur est dans la légende (pas d'étiquette sur le graphique : elle
    chevaucherait les barres). Renvoie le nombre de lignes ajoutées."""
    n = 0
    for value, name, color, dash in (
        (buy_and_hold, "Buy & hold {}", MARKET, "dash"),
        (bh_x2, "Buy & hold avec levier ×2 ≈ {} (borne haute)", BH2, "dot"),
    ):
        if value is None or not math.isfinite(value):
            continue
        fig.add_hline(y=value, line=dict(color=color, width=1.6, dash=dash), layer="above")
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=name.format(fmt.num(value)),
                                 line=dict(color=color, width=1.6, dash=dash), hoverinfo="skip"))
        n += 1
    return n


def _wrap_label(label: str) -> str:
    return str(label).replace(" · ", "<br>")


def compare_runs_figure(runs: list[str], scores: list[float], groups: list[str], colors: dict[str, str],
                        buy_and_hold: float | None, bh_x2: float | None = None,
                        height: int = 440) -> go.Figure:
    """Score final par run (une barre par run, couleur = groupe de seeds) + buy & hold.
    `runs` est déjà dans l'ordre d'affichage (runs d'un même groupe côte à côte)."""
    fig = go.Figure()
    for g in dict.fromkeys(groups):  # une trace par groupe (légende), dans l'ordre d'apparition
        idx = [i for i, x in enumerate(groups) if x == g]
        fig.add_trace(go.Bar(
            x=[runs[i] for i in idx], y=[scores[i] for i in idx], name=g,
            marker=dict(color=colors.get(g, OTHER), line=dict(width=0)),
            texttemplate="%{y:,.0f}", textposition="outside", cliponaxis=False,
            textfont=dict(size=11),
            hovertemplate="<b>%{x}</b><br>Score : %{y:,.0f}<extra>" + g + "</extra>",
        ))
    n_refs = _ref_lines(fig, buy_and_hold, bh_x2)
    vals = [v for v in list(scores) + [buy_and_hold or 0, bh_x2 or 0] if v is not None and math.isfinite(v)]
    top = max(vals) if vals else 1.0
    fig.update_xaxes(categoryorder="array", categoryarray=list(runs), tickangle=-30)
    fig.update_yaxes(range=[0, top * 1.14], tickformat=",.0f", title_text="Valeur finale moyenne")
    fig.update_layout(barmode="overlay", bargap=0.35)
    n_items = len(set(groups)) + n_refs  # lignes de la légende (verticale, sous le graphique)
    fig = _base(fig, height + 22 * n_items, legend_bottom=True, bottom=100 + 22 * n_items)
    fig.update_layout(hovermode="closest", legend=dict(orientation="v"))
    return fig


def compare_groups_figure(labels: list[str], means: list[float], stds: list[float], ns: list[int],
                          colors: dict[str, str], points: list[tuple[str, str, float]],
                          buy_and_hold: float | None, bh_x2: float | None = None,
                          height: int = 440) -> go.Figure:
    """Moyenne par groupe de seeds avec barres d'erreur (± 1 écart-type) et chaque run en point.
    points : (libellé du groupe, nom du run, score)."""
    x = [_wrap_label(lab) + f"<br><i>n = {n}</i>" for lab, n in zip(labels, ns)]
    xmap = dict(zip(labels, x))
    err = [s if s is not None and math.isfinite(s) else 0.0 for s in stds]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=x, y=means, name="Moyenne du groupe", showlegend=False,
        marker=dict(color=[colors.get(lab, OTHER) for lab in labels], line=dict(width=0)),
        error_y=dict(type="data", array=err, visible=True, color="#3d3d3d", thickness=1.5, width=8),
        customdata=np.c_[err, ns],
        hovertemplate="<b>Moyenne %{y:,.0f}</b> ± %{customdata[0]:,.0f}<br>n = %{customdata[1]} run(s)<extra></extra>",
    ))
    if points:
        fig.add_trace(go.Scatter(
            x=[xmap.get(p[0], p[0]) for p in points], y=[p[2] for p in points], mode="markers",
            name="1 run (1 seed)",
            marker=dict(size=9, color="#262626", opacity=0.75, line=dict(width=1.5, color="white")),
            customdata=[p[1] for p in points],
            hovertemplate="%{customdata} : %{y:,.0f}<extra></extra>",
        ))
    _ref_lines(fig, buy_and_hold, bh_x2)
    vals = [v for v in [m + e for m, e in zip(means, err)] + [p[2] for p in points]
            + [buy_and_hold or 0, bh_x2 or 0] if v is not None and math.isfinite(v)]
    top = max(vals) if vals else 1.0
    fig.update_yaxes(range=[0, top * 1.1], tickformat=",.0f", title_text="Valeur finale moyenne")
    fig.update_xaxes(tickfont=dict(size=11))
    fig.update_layout(bargap=0.45)
    fig = _base(fig, height)
    fig.update_layout(hovermode="closest")
    return fig


def train_test_gap_figure(runs: list[str], train_gaps: list[float], test_gaps: list[float],
                          height: int = 420) -> go.Figure:
    """Runs avec test hors échantillon : écart au buy & hold (%) sur la partie entraînement
    (déjà vue) et sur la partie test (jamais vue), côte à côte pour chaque run."""
    fig = go.Figure()
    for name, vals, color in (("Partie entraînement (déjà vue)", train_gaps, MARKET),
                              ("Partie test (jamais vue)", test_gaps, AGENT)):
        fig.add_trace(go.Bar(
            x=list(runs), y=list(vals), name=name, marker=dict(color=color, line=dict(width=0)),
            texttemplate="%{y:+.1f} %", textposition="outside", cliponaxis=False, textfont=dict(size=11),
            hovertemplate="<b>%{x}</b><br>Écart vs buy & hold : %{y:+.1f} %<extra>" + name + "</extra>",
        ))
    fig.add_hline(y=0, line=dict(color=REF, width=1.2))
    vals = [v for v in list(train_gaps) + list(test_gaps) if v is not None and math.isfinite(v)]
    lo, hi = (min(vals + [0.0]), max(vals + [0.0])) if vals else (-10.0, 10.0)
    pad = max(5.0, 0.15 * (hi - lo))
    fig.update_yaxes(range=[lo - pad, hi + pad], ticksuffix=" %", title_text="Écart vs buy & hold")
    fig.update_xaxes(categoryorder="array", categoryarray=list(runs), tickangle=-30)
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig = _base(fig, height, legend_bottom=True, bottom=120)
    fig.update_layout(hovermode="closest")
    return fig


def gap_heatmap_figure(datasets: list[str], runs: list[str], z, height: int | None = None) -> tuple[go.Figure, float]:
    """Carte de chaleur dataset × run de l'écart au buy & hold (en %). Échelle divergente
    centrée sur 0, saturée à ± `sat` % (renvoyé) pour que les valeurs extrêmes n'écrasent
    pas les autres ; les vraies valeurs sont écrites dans les cases."""
    z = np.asarray(z, dtype=float)
    finite = np.abs(z[np.isfinite(z)])
    sat = float(max(10.0, np.percentile(finite, 90))) if finite.size else 10.0
    sat = float(10 * math.ceil(sat / 10))
    labels = [fmt.dataset_label(d) for d in datasets]
    # texte des cases : 1 décimale sous 10 % (évite « -0 % »), entier au-delà
    text = [[fmt.pct(v, 1 if abs(v) < 10 else 0, sign=True) if math.isfinite(v) else "" for v in row]
            for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=list(runs), y=labels, zmin=-sat, zmax=sat, colorscale=DIVERGING,
        text=text, texttemplate="%{text}", textfont=dict(size=11), xgap=2, ygap=2,
        colorbar=dict(title=dict(text="Écart vs<br>buy & hold", side="top"), ticksuffix=" %",
                      thickness=12, len=0.9),
        hovertemplate="<b>%{y}</b> · %{x}<br>Écart vs buy & hold : %{z:+.1f} %<extra></extra>",
        hoverongaps=False,
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-30, side="bottom")
    fig = _base(fig, height or (90 + 36 * max(1, len(labels))))
    fig.update_layout(hovermode="closest")
    return fig, sat
