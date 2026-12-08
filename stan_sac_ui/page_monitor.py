"""Page « Suivi en direct » : état, progression et comportement d'un run d'entraînement."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from stan_sac_ui import backend as B
from stan_sac_ui import charts as C
from stan_sac_ui import fmt as F

REFRESH_S = 3
LAUNCH_PAGE = "stan_sac_ui/page_launch.py"
REPLAY_PAGE = "stan_sac_ui/page_replay.py"

flash = st.session_state.pop("flash", None)
if flash:
    st.toast(flash, icon=":material/info:")


# =========================================================================== helpers
def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _delta_vs(value, ref, suffix: str):
    """Écart relatif en % (même unité que le tableau final et la page replay)."""
    if value is None or not ref:
        return None
    return f"{F.pct(100 * (value / ref - 1), 1, sign=True)} {suffix}"


def _ep_hours(cfg: dict) -> int:
    return int(_num(cfg.get("episode_len")) or 720)


def _ep_txt(cfg: dict) -> str:
    """Durée d'un épisode d'entraînement en texte : « 1 mois », « 7 jours », « 100 h »."""
    h = _ep_hours(cfg)
    if h == 720:
        return "1 mois"
    if h % 24 == 0:
        d = h // 24
        return f"{d} jour{'s' if d > 1 else ''}"
    return f"{h} h"


def _run_label(r: dict) -> str:
    label = B.STATE_INFO.get(r["state"], B.STATE_INFO["unknown"])[0]
    extra = ""
    if not B.is_active(r["state"]) and _num(r.get("score")) is not None:
        what = "score test" if (_num(r.get("holdout")) or 0) > 0 else "score"
        extra = f" · {what} {F.num(_num(r['score']))}"
    return f"{r['name']}  —  {label}{extra}"


def _holdout_pct(cfg: dict) -> str:
    """« 20 % » pour un run qui garde en moyenne 20 % de chaque dataset pour le test."""
    return F.pct(100 * B.holdout_of(cfg), 0)


def _test_start_txt(cfg: dict, *sources) -> str:
    """Date de début de la période test (« 26/05/2025 »), lue dans final_eval / status si
    possible, sinon recalculée depuis les données."""
    for src in sources:
        if isinstance(src, dict) and src.get("test_start"):
            d = F.day(str(src["test_start"]))
            if d != "—":
                return d
    t = B.test_start(cfg)
    return t.strftime("%d/%m/%Y") if t is not None else "?"


def _age_text(seconds) -> str:
    if seconds is None:
        return "—"
    return "à l'instant" if seconds < 5 else f"il y a {F.duration(seconds)}"


# =========================================================================== sections
def section_status(name: str, run_dir: Path, status: dict | None, state: str, cfg: dict) -> None:
    label, color, icon = B.STATE_INFO.get(state, B.STATE_INFO["unknown"])
    status = status or {}
    started = B.parse_iso(status.get("started_at"))
    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        st.badge(label, icon=icon, color=color)
        st.markdown(f"**{name}**")
        bits = []
        if started:
            bits.append(f"lancé le {F.short_dt(started)}")
        if B.is_active(state):
            bits.append(f"dernier signal {_age_text(B.seconds_since(status.get('updated_at')))}")
        if cfg.get("notes"):
            bits.append(f"« {cfg['notes']} »")
        if bits:
            st.caption(" · ".join(bits))

    timesteps = int(_num(status.get("timesteps")) or _num(cfg.get("timesteps")) or 0)
    step = int(_num(status.get("step")) or 0)
    frac = min(1.0, step / timesteps) if timesteps else 0.0
    fps = _num(status.get("fps"))
    eta = _num(status.get("eta_seconds"))
    file_state = status.get("state")  # état écrit par train.py (sans "stopping" / "stalled")
    learning_starts = int(_num(cfg.get("learning_starts")) or 0)
    progress_txt = f"Pas {F.steps(step)} / {F.steps(timesteps)} ({F.pct(100 * frac, 0)})"
    if state in ("training", "stopping") and file_state == "training" and fps:
        progress_txt += f" · {F.num(fps)} pas/s"
    if B.is_active(state) and eta:
        progress_txt += f" · fin dans ≈ {F.duration(eta)}"
    if B.is_active(state) and file_state == "training" and step < learning_starts:
        progress_txt += f" · actions aléatoires jusqu'à {F.steps(learning_starts)} pas"
    if state == "starting":
        progress_txt = "Démarrage du processus (chargement de torch, SB3 et des données)…"
    st.progress(frac, text=progress_txt)

    ev = status.get("eval_progress") if B.is_active(state) else None
    message = str(status.get("message") or "").strip()
    # ce que fait le processus en ce moment, sauf quand la barre de progression (entraînement
    # ou évaluation) dit déjà la même chose
    if B.is_active(state) and message and not isinstance(ev, dict) and file_state != "training":
        st.caption(f":material/info: {message}")

    if isinstance(ev, dict) and _num(ev.get("total")):
        kinds = {"buy_and_hold": "Calcul du buy & hold", "intermediate": "Évaluation intermédiaire",
                 "final": "Évaluation finale"}
        kind = kinds.get(ev.get("kind"), "Évaluation")
        if ev.get("model"):
            kind += f" ({ev['model']})"
        elif ev.get("part"):
            kind += f" ({ev['part']})"
        elif ev.get("kind") == "intermediate" and B.holdout_of(cfg) > 0:
            kind += " (partie entraînement)"
        done, total = int(_num(ev.get("done")) or 0), int(_num(ev.get("total")))
        last = F.dataset_label(ev.get("dataset") or "")
        st.progress(min(1.0, done / total),
                    text=f"{kind} : {done} / {total} datasets" + (f" (dernier : {last})" if last and done else ""))
    elif state == "evaluating":
        st.caption("Évaluation sur les 9 datasets en cours (≈ 2 à 6 min) : l'entraînement reprend ensuite.")
    elif state == "final_eval":
        st.caption("Entraînement fini : évaluation finale sur les 9 datasets (≈ 3 à 10 min).")
    elif state == "baseline":
        st.caption("Calcul du buy & hold de référence (une seule fois, ensuite il est en cache).")

    if B.holdout_of(cfg) > 0:
        date = _test_start_txt(cfg, status)
        st.info(f"**Run avec test hors échantillon.** Toutes les heures à partir du **{date}** (en moyenne "
                f"{_holdout_pct(cfg)} de chaque dataset) sont mises de côté, pour les 9 actifs : l'agent "
                "s'entraîne, est évalué et son meilleur modèle est choisi uniquement sur les heures d'avant "
                "(partie entraînement). Le modèle retenu est joué **une seule fois**, à la fin, sur la période "
                "test, qu'il n'a jamais vue. Son score est celui de la période test : il n'est pas comparable au "
                "score officiel (tout l'historique).", icon=":material/science:")

    for w in status.get("warnings") or []:
        st.warning(str(w), icon=":material/warning:")


def section_problems(name: str, run_dir: Path, status: dict | None, state: str) -> None:
    status = status or {}
    if state == "error":
        st.error(f"**Le run a échoué.** {status.get('error') or status.get('message') or ''}",
                 icon=":material/error:")
        tb = status.get("traceback") or status.get("error")
        if tb:
            with st.expander("Traceback (détail de l'erreur)", expanded=True, icon=":material/bug_report:"):
                st.code(str(tb), language="text", wrap_lines=True)
    elif state == "stalled":
        age = B.seconds_since(status.get("updated_at"))
        st.warning(
            f"**Aucun signal depuis {F.duration(age)}**, mais le processus d'entraînement existe encore "
            "(PC en veille, processus suspendu ou très ralenti ?). La page reprendra toute seule dès qu'il "
            "repartira : inutile de relancer un run.",
            icon=":material/hourglass_disabled:",
        )
    elif state == "crashed":
        age = B.seconds_since(status.get("updated_at"))
        detail = " (son processus n'existe plus"
        if age is not None and age >= B.HEARTBEAT_TIMEOUT:
            detail += f", dernier signal {_age_text(age)}"
        detail += ")"
        st.error(
            "**Le processus d'entraînement ne répond plus**" + detail
            + ". Il a probablement été tué (fermeture du terminal, redémarrage du PC, manque de mémoire…). "
            "Le meilleur modèle intermédiaire, s'il existe, est dans "
            f"`runs/{name}/model_best.zip`. La fin du journal est affichée en bas de page.",
            icon=":material/heart_broken:",
        )
    elif state == "created":
        st.info("Ce run a été créé mais jamais lancé (pas de status.json).", icon=":material/draft:")
    elif state == "stopping":
        st.info("**Arrêt demandé.** L'agent sauvegarde le modèle, puis fait quand même l'évaluation "
                "finale (quelques minutes) avant de s'arrêter.", icon=":material/pause_circle:")
    elif state == "stopped":
        st.info("Run arrêté avant la fin, à ta demande : le modèle a été sauvegardé et évalué.",
                icon=":material/stop_circle:")


def section_kpis(status: dict | None, evals: list[dict], episodes: list[dict], final: dict | None,
                 cfg: dict) -> float:
    status = status or {}
    holdout = B.holdout_of(cfg) > 0
    final_train = (final or {}).get("train")
    final_train = final_train if isinstance(final_train, dict) else {}
    if holdout:
        # évaluations intermédiaires sur la partie entraînement, score final sur la partie test
        bh = _num(status.get("buy_and_hold")) or _num(final_train.get("buy_and_hold"))
        bh_final = _num((final or {}).get("buy_and_hold")) or _num(status.get("buy_and_hold_test"))
    else:
        bh = _num(status.get("buy_and_hold")) or _num((final or {}).get("buy_and_hold")) or B.BUY_AND_HOLD_REF
        bh_final = bh
    scores = [_num(e.get("score")) for e in evals if _num(e.get("score")) is not None]
    last = _num(status.get("last_eval_score")) or (scores[-1] if scores else None)
    best = _num(status.get("best_eval_score")) or (max(scores) if scores else None)
    n_ep = int(_num(status.get("episodes")) or len(episodes))
    part = " (entraînement)" if holdout else ""
    part_help = (f" Run avec test : calculé seulement sur la partie entraînement (heures avant le "
                 f"{_test_start_txt(cfg, status, final)})." if holdout else "")

    cols = st.columns(5)
    cols[0].metric(f"Dernière éval.{part}" if holdout else "Dernière évaluation", F.num(last),
                   _delta_vs(last, bh, "vs buy & hold"), border=True,
                   help="Valeur finale moyenne du portefeuille sur les 9 datasets parcourus en entier "
                        "(départ 1 000)." + (part_help or " C'est le score officiel du projet."))
    cols[1].metric(f"Meilleure éval.{part}" if holdout else "Meilleure évaluation", F.num(best),
                   _delta_vs(best, bh, "vs buy & hold"), border=True,
                   help="Meilleur score vu pendant les évaluations intermédiaires (sauvegardé dans "
                        "model_best.zip)." + part_help)
    cols[2].metric(f"Buy & hold{part}", F.num(bh, 2), border=True,
                   help="Score obtenu en restant investi à 100 % du début à la fin de chaque dataset. "
                        "C'est la barre à battre." + part_help)
    cols[3].metric("Épisodes", F.num(n_ep), border=True,
                   help=f"Nombre d'épisodes d'entraînement terminés (un épisode = {_ep_txt(cfg)} tiré "
                        "au hasard dans un des 9 datasets" + (", partie entraînement" if holdout else "") + ").")
    if final and _num(final.get("score")) is not None:
        score = _num(final["score"])
        cols[4].metric("Score test" if holdout else "Score final", F.num(score),
                       _delta_vs(score, bh_final, "vs buy & hold"), border=True,
                       help=(f"Modèle retenu (« {final.get('model', 'model')} ») joué une seule fois sur la "
                             f"période test (à partir du {_test_start_txt(cfg, final, status)}), jamais vue, "
                             "comparé au buy & hold sur la même période." if holdout else
                             f"Score retenu (modèle « {final.get('model', 'model')} ») après l'évaluation finale."))
    else:
        recent = episodes[-20:]
        vals = [_num(e.get("final_valuation")) for e in recent]
        vals = [v for v in vals if v is not None]
        mkt = [1000 * (1 + _num(e.get("market_return_pct")) / 100) for e in recent
               if _num(e.get("market_return_pct")) is not None]
        mean_v = float(np.mean(vals)) if vals else None
        mean_m = float(np.mean(mkt)) if mkt else None
        cols[4].metric("20 derniers épisodes", F.num(mean_v), _delta_vs(mean_v, mean_m, "vs marché"),
                       border=True,
                       help="Valeur moyenne en fin d'épisode (départ 1 000) sur les 20 derniers épisodes "
                            "d'entraînement, comparée au buy & hold sur les mêmes périodes.")
    return bh


def _rows_df(rows) -> pd.DataFrame:
    """final_eval["per_dataset"] (ou ["train"]["per_dataset"]) -> DataFrame propre."""
    if isinstance(rows, dict):  # tolérance : {dataset: {...}}
        rows = [dict(v, dataset=k) for k, v in rows.items() if isinstance(v, dict)]
    df = pd.DataFrame([r for r in rows or [] if isinstance(r, dict)])
    if df.empty or "portfolio_valuation" not in df:
        return pd.DataFrame()
    if "dataset" not in df:
        df["dataset"] = [f"dataset {i + 1}" for i in range(len(df))]
    for col in ("portfolio_valuation", "buy_and_hold", "market_return_%", "mean_position", "trades_%"):
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df else np.nan
    if "bankrupt" not in df:
        df["bankrupt"] = False
    return df


def _period(start, end) -> str:
    return f"{F.day(start)} → {F.day(end)}" if start and end else "—"


def _final_table(df: pd.DataFrame, chart_key: str, show_period: bool = False) -> None:
    """Tableau par dataset (agent, buy & hold, écart...) + barres, pour une évaluation finale."""
    table = pd.DataFrame({
        "Dataset": df["dataset"].map(F.dataset_label),
        "Agent": df["portfolio_valuation"],
        "Buy & hold": df["buy_and_hold"],
        "Écart vs B&H": 100 * (df["portfolio_valuation"] / df["buy_and_hold"] - 1),
        "Marché": df["market_return_%"],
        "Position moy.": 100 * df["mean_position"],
        "Heures avec trade": df["trades_%"],
        "Faillite": df["bankrupt"].map(lambda b: "oui" if bool(b) else "non"),
    })
    if show_period:  # juste après le dataset : sinon cachée à droite du tableau
        table.insert(1, "Période", [_period(s, e) for s, e in zip(df.get("start", [None] * len(df)),
                                                                 df.get("end", [None] * len(df)))])
    mean = {
        "Dataset": "Moyenne (score)",
        "Agent": table["Agent"].mean(),
        "Buy & hold": table["Buy & hold"].mean() if table["Buy & hold"].notna().any() else np.nan,
        "Marché": table["Marché"].mean(),
        "Position moy.": table["Position moy."].mean(),
        "Heures avec trade": table["Heures avec trade"].mean(),
        "Faillite": f"{int((table['Faillite'] == 'oui').sum())} / {len(table)}",
    }
    if show_period:
        mean["Période"] = ""
    mean["Écart vs B&H"] = 100 * (mean["Agent"] / mean["Buy & hold"] - 1) if mean["Buy & hold"] else np.nan
    table = pd.concat([table, pd.DataFrame([mean])], ignore_index=True)

    try:
        dark = st.context.theme.type == "dark"
    except Exception:
        dark = False
    good, bad = ("#53c556", "#f07475") if dark else ("#006c10", "#b42324")

    def color_gap(v):
        if not isinstance(v, (int, float)) or not np.isfinite(v):
            return ""
        return (f"background-color: rgba(10,172,35,0.16); color: {good}" if v > 0
                else f"background-color: rgba(220,60,61,0.14); color: {bad}")

    def color_bankrupt(v):
        return f"color: {bad}; font-weight: 600" if v == "oui" else ""

    styler = (table.style
              .format({"Agent": lambda v: F.num(v), "Buy & hold": lambda v: F.num(v),
                       "Écart vs B&H": lambda v: F.pct(v, 1, sign=True),
                       "Marché": lambda v: F.pct(v, 0, sign=True),
                       "Position moy.": lambda v: F.pct(v, 0),
                       "Heures avec trade": lambda v: F.pct(v, 1)})
              .map(color_gap, subset=["Écart vs B&H"])
              .map(color_bankrupt, subset=["Faillite"]))
    c1, c2 = st.columns([1.25, 1])
    with c1:
        st.dataframe(styler, hide_index=True, width="stretch",
                     column_config={
                         "Agent": st.column_config.Column(help="Valeur finale du portefeuille de l'agent (départ 1 000)"),
                         "Écart vs B&H": st.column_config.Column(help="(agent / buy & hold − 1) en %"),
                         "Marché": st.column_config.Column(help="Variation du prix de l'actif sur toute la période"),
                         "Heures avec trade": st.column_config.Column(help="Part des heures où l'agent a changé de position"),
                         "Période": st.column_config.Column(help="Dates jouées (première et dernière heure)"),
                     })
    with c2:
        has_bh = df["buy_and_hold"].notna().any()
        fig = C.per_dataset_figure(df["dataset"].tolist(), df["portfolio_valuation"].tolist(),
                                   df["buy_and_hold"].tolist() if has_bh else None, height=380)
        st.plotly_chart(fig, key=chart_key, config=C.PLOTLY_CONFIG)


def _gap(score, bh):
    return 100 * (score / bh - 1) if score is not None and bh else None


def section_final(final: dict, bh_ref: float, cfg: dict | None = None) -> None:
    holdout = B.holdout_of(cfg) > 0 or final.get("eval_part") == "test"
    st.subheader("Résultat final" + (" : test hors échantillon" if holdout else ""), divider="gray")
    score = _num(final.get("score"))
    bh = _num(final.get("buy_and_hold")) or (None if holdout else bh_ref)
    model = final.get("model") or "model"
    if score is not None and bh:
        rel = _gap(score, bh)
        if holdout:
            txt = (f"**Score sur la période test (à partir du {_test_start_txt(cfg or {}, final)}, jamais vue) : "
                   f"{F.num(score, 2)}** (modèle « {model} ») — {F.pct(rel, 1, sign=True)} par rapport au buy & "
                   f"hold sur la même période ({F.num(bh, 2)}).")
        else:
            txt = (f"**Score retenu : {F.num(score, 2)}** (modèle « {model} ») — {F.pct(rel, 1, sign=True)} "
                   f"par rapport au buy & hold ({F.num(bh, 2)}).")
        if score > bh:
            st.success(txt + " L'agent fait **mieux** que le buy & hold.", icon=":material/trending_up:")
        else:
            st.warning(txt + " L'agent fait **moins bien** que le buy & hold.", icon=":material/trending_down:")

    train = final.get("train") if isinstance(final.get("train"), dict) else None
    if holdout and train:
        t_score, t_bh = _num(train.get("score")), _num(train.get("buy_and_hold"))
        g_train, g_test = _gap(t_score, t_bh), _gap(score, bh)
        lines = [f"Même modèle sur la **partie entraînement** (déjà vue) : {F.num(t_score, 2)} contre "
                 f"{F.num(t_bh, 2)} pour le buy & hold ({F.pct(g_train, 1, sign=True)})."]
        if g_train is not None and g_test is not None:
            lines.append(f"Écart au buy & hold : **{F.pct(g_train, 1, sign=True)} à l'entraînement → "
                         f"{F.pct(g_test, 1, sign=True)} en test**.")
            if g_test > 0 and g_train > 0:
                lines.append("L'agent bat le buy & hold à l'entraînement **et** sur des données qu'il n'a "
                             "jamais vues.")
            elif g_test > 0:
                lines.append("L'agent bat le buy & hold en test, mais pas sur la partie entraînement : la "
                             "période test a sans doute mieux convenu à sa stratégie.")
            elif g_train > 0:
                lines.append("L'agent bat le buy & hold sur les données vues à l'entraînement mais pas sur le "
                             "test : une partie de sa performance vient de l'historique appris (sur-apprentissage), "
                             "ou la période test est plus difficile pour sa stratégie.")
            else:
                lines.append("L'agent ne bat le buy & hold ni à l'entraînement ni en test.")
        st.markdown("  \n".join(lines))

    extra = []
    sel = " (partie entraînement)" if holdout else ""
    if _num(final.get("score_model")) is not None:
        extra.append(f"modèle de fin{sel} : {F.num(_num(final['score_model']))}")
    if _num(final.get("score_model_best")) is not None:
        extra.append(f"meilleur checkpoint{sel} : {F.num(_num(final['score_model_best']))}")
    if _num(final.get("train_minutes")) is not None:
        extra.append(f"entraînement : {F.duration(_num(final['train_minutes']) * 60)}")
    if extra:
        st.caption(" · ".join(extra) + (" — le modèle est choisi sur la partie entraînement, jamais sur le test."
                                        if holdout and len(extra) > 1 else ""))
    st.page_link(REPLAY_PAGE, label="Voir ce modèle jouer sur un dataset" + (" (partie test)" if holdout else " complet"),
                 icon=":material/replay:")

    df = _rows_df(final.get("per_dataset"))
    if df.empty:
        return
    _final_table(df, "final_bars", show_period=holdout)
    if holdout and train:
        df_train = _rows_df(train.get("per_dataset"))
        if not df_train.empty:
            with st.expander("Détail sur la partie entraînement (données déjà vues)", icon=":material/history:"):
                _final_table(df_train, "final_bars_train", show_period=True)


def _valid_episode(ep) -> bool:
    needed = ("dates", "close", "position", "portfolio")
    return isinstance(ep, dict) and all(isinstance(ep.get(k), list) and ep.get(k) for k in needed)


def section_agent(run_dir: Path, state: str, cfg: dict, status: dict | None) -> None:
    st.subheader("Ce que fait l'agent", divider="gray")
    ep_file = run_dir / "last_episode.json"
    latest = B.read_json(ep_file)
    latest = latest if _valid_episode(latest) else None
    active = B.is_active(state)
    fps = _num((status or {}).get("fps")) or 120.0
    ep_every = F.duration(_ep_hours(cfg) / fps)  # durée d'un épisode d'entraînement (≈ 6 s pour 1 mois)

    # « Figer » : pendant l'entraînement, last_episode.json change à chaque épisode (≈ toutes les
    # quelques secondes) ; on garde alors en mémoire l'épisode affiché pour pouvoir l'examiner.
    frozen = st.session_state.get("frozen_ep")
    frozen_ep = frozen.get("ep") if isinstance(frozen, dict) and frozen.get("run") == run_dir.name else None
    if latest is None and not _valid_episode(frozen_ep):
        if active:
            st.info(f"En attente du premier épisode d'entraînement (≈ {ep_every} après le début de "
                    "l'entraînement)…", icon=":material/hourglass_top:")
        else:
            st.info("Aucun épisode d'entraînement enregistré pour ce run.", icon=":material/info:")
        return
    freeze = False
    if active:
        freeze = st.toggle("Figer cet épisode", key="freeze_agent",
                           help=f"Arrête de remplacer le graphique à chaque nouvel épisode (≈ toutes les "
                                f"{ep_every}) pour pouvoir zoomer et l'examiner.")
    if freeze and _valid_episode(frozen_ep):
        ep = frozen_ep
    else:
        ep = latest if latest is not None else frozen_ep
        st.session_state["frozen_ep"] = {"run": run_dir.name, "ep": ep}

    learning_starts = int(_num(cfg.get("learning_starts")) or 0)
    ep_step = int(_num(ep.get("step")) or 0)
    ep_no = _num(ep.get("episode"))
    note = (f"Dernier épisode d'entraînement terminé ({_ep_txt(cfg)} tiré au hasard). Pendant l'entraînement, "
            "l'agent explore encore (actions bruitées) : c'est son comportement d'apprentissage, "
            "pas sa stratégie finale.")
    if learning_starts and ep_step and ep_step <= learning_starts:
        note += f" **Avant {F.steps(learning_starts)} pas, ses actions sont purement aléatoires.**"
    if active:
        latest_no = _num((latest or {}).get("episode"))
        if freeze and latest_no is not None and latest_no != ep_no:
            note += (f"  \n:material/pause_circle: Graphique figé sur l'épisode n° {F.num(ep_no)} : "
                     f"l'agent en est à l'épisode n° {F.num(latest_no)}.")
        else:
            try:
                age = time.time() - ep_file.stat().st_mtime
            except OSError:
                age = None
            done = f", terminé {_age_text(age)}" if age is not None and ep is latest else ""
            note += (f"  \nÉpisode n° {F.num(ep_no)}{done} : le graphique est remplacé à chaque nouvel "
                     f"épisode (≈ toutes les {ep_every}).")
    st.caption(note)

    dates = ep["dates"]
    title = (f"{F.dataset_label(ep.get('dataset', '?'))} — du {F.day(dates[0])} au {F.day(dates[-1])}"
             f" · épisode n° {F.num(ep_no)} (pas {F.steps(ep_step)})")
    deadband = _num(cfg.get("deadband"))
    fig = C.agent_figure(dates, ep["close"], ep["position"], ep["portfolio"], ep.get("buy_and_hold"),
                         deadband=0.1 if deadband is None else deadband,
                         position_range=cfg.get("position_range") or (0.0, 1.0), title=title, height=640,
                         uirevision=f"{run_dir.name}-{ep.get('episode')}")  # zoom gardé tant que l'épisode est le même
    st.plotly_chart(fig, key="agent_chart", config=C.PLOTLY_CONFIG)

    pf = [v for v in (_num(x) for x in ep["portfolio"]) if v is not None]
    bh = ep.get("buy_and_hold") or []
    bh = [v for v in (_num(x) for x in bh) if v is not None]
    pos = np.array([v for v in (_num(x) for x in ep["position"]) if v is not None])
    cols = st.columns(4)
    if pf:
        cols[0].metric("Agent en fin d'épisode", F.num(pf[-1]), F.pct(100 * (pf[-1] / pf[0] - 1), 1, sign=True))
    if bh:
        cols[1].metric("Buy & hold en fin d'épisode", F.num(bh[-1]), F.pct(100 * (bh[-1] / bh[0] - 1), 1, sign=True))
    if len(pos) > 1:
        n_trades = int(np.sum(np.diff(pos) != 0))
        cols[2].metric("Trades", F.num(n_trades), f"{F.pct(100 * n_trades / (len(pos) - 1), 1)} des heures",
                       delta_color="off", delta_arrow="off",
                       help="Nombre de changements de position. Chaque trade coûte 0,1 % du montant échangé.")
        cols[3].metric("Position moyenne", F.pct(100 * float(pos.mean()), 0),
                       help="0 % = tout en cash, 100 % = tout investi.")


def section_training(status: dict | None, state: str, cfg: dict, episodes: list[dict],
                     evals: list[dict], bh: float) -> None:
    st.subheader("Progression de l'entraînement", divider="gray")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Épisodes d'entraînement**")
        fig = C.episodes_figure(episodes)
        if fig is None:
            st.info("Pas encore d'épisode terminé.", icon=":material/hourglass_top:")
        else:
            st.plotly_chart(fig, key="episodes_chart", config=C.PLOTLY_CONFIG)
            st.caption("Axe horizontal : pas d'entraînement. Chaque point = la valeur du portefeuille à la fin "
                       f"d'un épisode ({_ep_txt(cfg)}). Si la courbe bleue passe au-dessus de la grise, l'agent "
                       "bat le marché sur ces périodes.")
    with c2:
        holdout = B.holdout_of(cfg) > 0
        st.markdown("**Évaluations sur les 9 datasets" + (" (partie entraînement)**" if holdout else "**"))
        fig = C.evals_figure(evals, bh)
        eval_every = int(_num(cfg.get("eval_every")) or 0)
        if fig is not None:
            st.plotly_chart(fig, key="evals_chart", config=C.PLOTLY_CONFIG)
            if holdout:
                st.caption("Moyenne des 9 datasets joués sur leur **partie entraînement** seulement (sans "
                           f"exploration), à chaque évaluation intermédiaire. ★ = meilleur modèle, gardé dans "
                           f"model_best.zip. La période test (à partir du {_test_start_txt(cfg, status)}) n'est "
                           "jamais utilisée ici : elle ne sert qu'une fois, à la fin.")
            else:
                st.caption("Score officiel (moyenne des 9 datasets parcourus en entier, sans exploration) "
                           "à chaque évaluation intermédiaire. ★ = meilleur modèle, gardé dans model_best.zip.")
            last = evals[-1]
            per = last.get("per_dataset") if isinstance(last.get("per_dataset"), dict) else {}
            if per:
                with st.expander(f"Détail de la dernière évaluation (pas {F.steps(_num(last.get('step')))})"):
                    bh_per = B.bh_per_dataset(cfg, B.eval_part_of(cfg))
                    trades = last.get("trades_pct") if isinstance(last.get("trades_pct"), dict) else {}
                    df = pd.DataFrame({
                        "Dataset": [F.dataset_label(k) for k in per],
                        "Agent": [F.num(_num(v)) for v in per.values()],
                        "Buy & hold": [F.num(bh_per.get(k)) for k in per],
                        "Heures avec trade": [F.pct(_num(trades.get(k)), 1) for k in per],
                    })
                    st.dataframe(df, hide_index=True, width="stretch")
        elif eval_every <= 0:
            st.info("Évaluations intermédiaires désactivées (eval_every = 0) : seule l'évaluation finale "
                    "sera faite.", icon=":material/info:")
        elif state == "evaluating":
            st.info("Première évaluation en cours…", icon=":material/hourglass_top:")
        else:
            step = _num((status or {}).get("step")) or 0
            fps = _num((status or {}).get("fps"))
            wait = f" (dans ≈ {F.duration((eval_every - step) / fps)})" if fps and step < eval_every else ""
            st.info(f"Première évaluation à {F.steps(eval_every)} pas{wait}." if B.is_active(state)
                    else "Aucune évaluation intermédiaire pour ce run.", icon=":material/schedule:")


def section_details(run_dir: Path, state: str, cfg: dict, status: dict | None) -> None:
    metrics = B.read_jsonl(run_dir / "metrics.jsonl")
    with st.expander("Courbes internes de SAC", icon=":material/insights:"):
        fig = C.sac_figure(metrics)
        if fig is None:
            st.info("Pas encore de métriques : elles apparaissent après `learning_starts` pas "
                    "(l'agent ne commence à apprendre qu'à ce moment-là).")
        else:
            st.plotly_chart(fig, key="sac_chart", config=C.PLOTLY_CONFIG)
            st.caption(
                "**Acteur** : réseau qui choisit la position (sa perte baisse quand il trouve des actions que "
                "les critiques jugent bonnes). **Critiques** : réseaux qui estiment la valeur d'une action "
                "(leur perte doit rester stable, une explosion = instabilité). **Entropie** : niveau "
                "d'exploration réglé automatiquement par SAC (il baisse quand l'agent devient sûr de lui). "
                + ("**Récompense** : somme des rendements du portefeuille MOINS ceux du marché (× reward_scale), "
                   "moins la pénalité de trading ; elle est > 0 quand l'agent bat le buy & hold."
                   if (cfg or {}).get("reward") == "excess_return" else
                   "**Récompense** : somme des log-rendements du portefeuille (× reward_scale) moins la "
                   "pénalité de trading."))

    log_open = state in ("error", "crashed")
    with st.expander("Journal du processus (train.log)", expanded=log_open, icon=":material/terminal:"):
        text = B.tail_text(run_dir / "train.log", max_lines=80)
        if text:
            st.code(text, language="text", height=360)
        else:
            st.caption("Journal vide pour l'instant.")
        st.caption(f"Fichier complet : `{run_dir / 'train.log'}`")

    with st.expander("Configuration du run", icon=":material/tune:"):
        if cfg:
            rows = [(k, ", ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)) for k, v in cfg.items()]
            st.dataframe(pd.DataFrame(rows, columns=["Réglage", "Valeur"]), hide_index=True, width="stretch")
        else:
            st.caption("config.json introuvable.")
        files = [p.name for p in sorted(run_dir.glob("*.zip"))]
        if files:
            st.caption("Modèles sauvegardés : " + ", ".join(f"`{f}`" for f in files) + f" dans `{run_dir}`")


def render_run(name: str, run_dir: Path, status: dict | None, state: str) -> None:
    cfg = B.load_run_config(run_dir)
    episodes = B.read_jsonl(run_dir / "episodes.jsonl")
    evals = B.read_jsonl(run_dir / "evals.jsonl")
    final = B.read_json(run_dir / "final_eval.json")
    final = final if isinstance(final, dict) else None

    section_status(name, run_dir, status, state, cfg)
    section_problems(name, run_dir, status, state)
    bh = section_kpis(status, evals, episodes, final, cfg)
    if final and state not in ("training", "evaluating", "starting", "baseline"):
        section_final(final, bh, cfg)
    section_agent(run_dir, state, cfg, status)
    section_training(status, state, cfg, episodes, evals, bh)
    section_details(run_dir, state, cfg, status)


# =========================================================================== nom, note, corbeille
def _show_messages(area, messages) -> None:
    for kind, text in messages or []:
        icon = {"success": ":material/check_circle:", "warning": ":material/warning:",
                "error": ":material/error:"}.get(kind, ":material/info:")
        getattr(area, kind if kind in ("success", "warning", "error") else "info")(text, icon=icon)


def _save_name_notes(run: dict, cfg: dict, url: str | None, msg_area) -> None:
    """Bouton « Enregistrer » : renomme le run et/ou change sa note (+ WandB si demandé)."""
    old = run["name"]
    new = str(st.session_state.get("rename_name") or "").strip()
    notes = str(st.session_state.get("rename_notes") or "").strip()
    sync = bool(url) and bool(st.session_state.get("rename_wandb"))
    err = B.validate_new_name(new, old)
    if err:
        msg_area.error(err, icon=":material/error:")
        return
    if new == old and notes == str(cfg.get("notes") or "").strip() and not sync:
        msg_area.info("Rien n'a changé : même nom et même note.", icon=":material/info:")
        return
    with st.spinner("Enregistrement…" + (" (WandB peut prendre quelques secondes)" if sync else "")):
        res = B.rename_run(run["dir"], new, notes, sync_wandb=sync)
    if not res["ok"]:
        msg_area.error(res["error"], icon=":material/error:")
        return
    done = []
    if res["name"] != old:
        done.append(f"Run renommé : « {old} » → « {res['name']} ».")
        # pour la page « Comparer les runs » : le run reste sélectionné sous son nouveau nom
        renamed = {k: (res["name"] if v == old else v)
                   for k, v in (st.session_state.get("renamed_runs") or {}).items()}
        renamed[old] = res["name"]
        st.session_state["renamed_runs"] = renamed
    if notes != str(cfg.get("notes") or "").strip():
        done.append("Note enregistrée." if notes else "Note effacée.")
    if res["wandb"] == "ok":
        done.append("WandB mis à jour aussi.")
    messages = [("success", " ".join(done))] if done else []
    messages += [("warning", w) for w in res["warnings"]]
    st.session_state["manage_msg"] = messages
    st.session_state["pending_run"] = res["name"]  # la page reste sur le run (nouveau nom)
    st.rerun()


def manage_run(run: dict, active: bool, url: str | None, msg_area) -> None:
    """Popovers « Nom et note » et « Mettre à la corbeille » du run sélectionné."""
    name = run["name"]
    # Run « Erreur » / « Terminé » dont le processus n'est pas encore fermé (fermeture de WandB...) :
    # il écrit encore dans son dossier, comme un run actif.
    closing = not active and B.run_is_busy(run.get("status"))
    if active or closing:
        with st.popover("Nom et note", icon=":material/edit:"):
            st.markdown("**Nom et note**")
            if closing:
                st.info("Le processus d'entraînement de ce run n'est pas encore fermé (il termine l'envoi à "
                        "WandB ou l'écriture de ses fichiers) : son nom et sa note pourront être changés ici "
                        "dans quelques secondes. Clique sur « Actualiser ». S'il reste bloqué, ferme ce "
                        "processus python dans le Gestionnaire des tâches.", icon=":material/lock_clock:")
            else:
                st.info("Le run tourne encore : son nom et sa note pourront être changés ici quand "
                        "l'entraînement sera terminé (en attendant, le processus écrit dans son dossier).",
                        icon=":material/lock_clock:")
        return

    cfg = B.load_run_config(run["dir"])
    # préremplissage quand on change de run (ou quand Streamlit a oublié les champs)
    if st.session_state.get("_rename_for") != name or "rename_name" not in st.session_state:
        st.session_state["rename_name"] = name
        st.session_state["rename_notes"] = str(cfg.get("notes") or "")
        st.session_state["rename_wandb"] = bool(url)
        st.session_state["_rename_for"] = name

    with st.popover("Nom et note", icon=":material/edit:"):
        with st.form("rename_form", border=False, enter_to_submit=False):
            st.text_input("Nom du run", key="rename_name", max_chars=100,
                          help=f"Renomme le dossier runs/<nom>/. {B.RUN_NAME_RULES[0].upper()}"
                               f"{B.RUN_NAME_RULES[1:]}.")
            st.text_area("Note", key="rename_notes", height=110,
                         placeholder="Ex. : levier x2, graine 1 — pour comparer avec la graine 0",
                         help="Texte libre pour te souvenir de ce que teste ce run (affiché dans le suivi).")
            st.checkbox("Mettre à jour aussi dans WandB", key="rename_wandb", disabled=not url,
                        help="Change aussi le nom et la note du run sur le site de WandB (les courbes "
                             "restent les mêmes)." if url else
                        "Ce run n'a pas de page WandB : seul le dossier local est modifié.")
            submitted = st.form_submit_button("Enregistrer", type="primary", icon=":material/save:",
                                              key="rename_save")
        st.caption("Les fichiers du run (modèles, courbes, résultats) ne changent pas : seul le nom "
                   "du dossier et la note de config.json sont modifiés.")
    if submitted:
        _save_name_notes(run, cfg, url, msg_area)

    with st.popover("Mettre à la corbeille", icon=":material/delete:"):
        st.markdown(f"**Mettre « {name} » à la corbeille ?**")
        st.caption("Le dossier est déplacé dans `runs/_corbeille/` : rien n'est supprimé définitivement "
                   "(pour le récupérer, remets le dossier dans `runs/` à la main). Le run WandB n'est "
                   "pas touché.")
        sure = st.checkbox("Oui, je veux mettre ce run à la corbeille", key=f"trash_confirm_{name}")
        if st.button("Mettre à la corbeille", type="primary", icon=":material/delete:", disabled=not sure,
                     key="trash_btn"):
            res = B.trash_run(run["dir"])
            if res["ok"]:
                st.session_state.pop("selected_run", None)  # retour au run le plus récent
                st.session_state["manage_msg"] = [(
                    "success", f"« {name} » a été mis à la corbeille : "
                               f"`runs/_corbeille/{Path(res['trash_dir']).name}`.")]
                st.rerun()
            else:
                msg_area.error(res["error"], icon=":material/error:")


# =========================================================================== page
st.title("Suivi en direct")
msg_area = st.container()  # messages de « Nom et note » / « Mettre à la corbeille »
_show_messages(msg_area, st.session_state.pop("manage_msg", None))

runs = B.run_summaries()
pending = st.session_state.pop("pending_run", None)
if pending:
    st.session_state["selected_run"] = pending
    if pending not in {r["name"] for r in runs} and B.run_dir_for(pending).exists():
        d = B.run_dir_for(pending)
        status = B.read_status(d)
        runs.insert(0, {"name": pending, "dir": d, "status": status, "step": 0, "timesteps": None,
                        "score": None, "started_at": None,
                        "state": B.effective_state(status, d)})

if not runs:
    st.info("Aucun run pour l'instant. Lance un premier entraînement pour le suivre ici.",
            icon=":material/info:")
    st.page_link(LAUNCH_PAGE, label="Lancer un entraînement", icon=":material/rocket_launch:")
    st.stop()

by_name = {r["name"]: r for r in runs}
names = list(by_name)
selected = st.session_state.get("selected_run")
if selected not in by_name:
    selected = names[0]
st.session_state["selected_run"] = selected  # partagé avec la page replay (modèle proposé par défaut)
st.session_state["monitor_run"] = selected


def _on_select():
    st.session_state["selected_run"] = st.session_state["monitor_run"]


with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
    st.selectbox("Run", names, key="monitor_run", on_change=_on_select,
                 format_func=lambda n: _run_label(by_name[n]), width=520,
                 help="Les runs sont dans le dossier runs/ du repo, du plus récent au plus ancien.")
    run = by_name[st.session_state["monitor_run"]]
    active = B.is_active(run["state"])
    auto = st.toggle("Actualisation auto", value=True, key="auto_refresh",
                     help=f"Rafraîchit la page toutes les {REFRESH_S} s tant que le run est actif.",
                     disabled=not active)
    st.button("Actualiser", icon=":material/refresh:", key="refresh_btn")
    if run["state"] == "final_eval":
        st.caption("Évaluation finale en cours : elle ne peut plus être interrompue.")
    elif B.can_stop(run["state"], run.get("status"), run["dir"]):
        with st.popover("Arrêter", icon=":material/stop_circle:"):
            st.markdown("**Arrêter cet entraînement ?**")
            st.caption("Le modèle actuel est sauvegardé, puis l'évaluation finale sur les 9 datasets "
                       "est faite quand même (quelques minutes) avant l'arrêt.")
            if st.button("Oui, arrêter", type="primary", key="confirm_stop", icon=":material/stop_circle:"):
                try:
                    B.request_stop(run["dir"])
                except Exception as exc:  # affiché proprement, sans traceback
                    st.error(f"Impossible de demander l'arrêt : {exc}")
                else:
                    st.session_state["flash"] = "Arrêt demandé : l'évaluation finale va démarrer."
                    st.rerun()
    url = (run.get("status") or {}).get("wandb_url")
    if url:
        st.link_button("WandB", url, icon=":material/open_in_new:", help="Ouvrir ce run dans WandB")
    manage_run(run, active, url, msg_area)


def live_panel(name: str, run_dir: str, page_state: str) -> None:
    """Partie rafraîchie toutes les REFRESH_S secondes tant que le run est actif."""
    run_dir = Path(run_dir)
    status = B.read_status(run_dir)
    state = B.effective_state(status, run_dir)
    if state != page_state and time.time() - st.session_state.get("_forced_rerun_at", 0.0) > 2:
        # Changement d'état (ex. entraînement -> évaluation -> terminé) : on recharge toute la
        # page pour mettre à jour la liste des runs, le bouton Arrêter et l'auto-refresh.
        # (au plus une fois toutes les 2 s : jamais de boucle de rechargements)
        st.session_state["_forced_rerun_at"] = time.time()
        st.rerun()
    render_run(name, run_dir, status, state)


interval = REFRESH_S if (active and auto) else None
st.fragment(run_every=interval)(live_panel)(run["name"], str(run["dir"]), run["state"])
