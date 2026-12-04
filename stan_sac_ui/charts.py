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
    fig.add_hline(y=buy_and_hold, line=dict(color=MARKET, width=1.6, dash="dash"),
                  annotation_text=f"Buy & hold {fmt.num(buy_and_hold)}", annotation_position="top left",
                  annotation_font=dict(color=MARKET, size=11))
    lo = min(df["score"].min(), buy_and_hold)
    hi = max(df["score"].max(), buy_and_hold)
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

