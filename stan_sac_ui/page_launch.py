"""Page « Lancer un entraînement » : formulaire de configuration + lancement en arrière-plan."""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta

import streamlit as st

from stan_sac.config import HOLDOUT_DEFAULT, HOLDOUT_MAX, HOLDOUT_MIN, REWARD_MODES
from stan_sac_ui import backend as B
from stan_sac_ui import fmt as F

MONITOR_PAGE = "stan_sac_ui/page_monitor.py"
EVAL_MINUTES = 3.0  # durée moyenne d'une évaluation complète sur les 9 datasets
PERSIST = "session"  # les réglages restent quand on change de page

DEFAULTS = B.config_defaults()
LR_CHOICES = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]
BATCH_CHOICES = [64, 128, 256, 512, 1024]


def _fresh_name() -> str:
    return B.TrainConfig().run_name


def _form_values(d: dict) -> dict:
    """Config (dict TrainConfig) -> valeurs des widgets (clés cfg_*)."""
    ent = d.get("ent_coef", "auto")
    is_auto = isinstance(ent, str) and ent.startswith("auto")
    holdout = B.holdout_of(d)
    lo, hi = (list(d.get("position_range") or (0.0, 1.0)) + [0.0, 1.0])[:2]
    return {
        "cfg_timesteps": int(d["timesteps"]),
        "cfg_pos_min": float(lo),
        "cfg_pos_max": float(hi),
        "cfg_episode_len": int(d["episode_len"]),
        "cfg_reward": str(d.get("reward") or "log_return"),
        "cfg_deadband": float(d["deadband"]),
        "cfg_trade_penalty": float(d["trade_penalty"]),
        "cfg_learning_rate": float(d["learning_rate"]),
        "cfg_gamma": float(d["gamma"]),
        "cfg_batch_size": int(d["batch_size"]),
        "cfg_buffer_size": int(d["buffer_size"]),
        "cfg_learning_starts": int(d["learning_starts"]),
        "cfg_ent_mode": "auto" if is_auto else "fixe",
        "cfg_ent_value": 0.1 if is_auto else float(ent),
        "cfg_net_arch": ", ".join(str(n) for n in d.get("net_arch") or [64, 64]),
        "cfg_seed": int(d["seed"]),
        "cfg_eval_every": int(d["eval_every"]),
        "cfg_tau": float(d["tau"]),
        "cfg_reward_scale": float(d["reward_scale"]),
        "cfg_torch_threads": int(d["torch_threads"]),
        "cfg_use_wandb": bool(d["use_wandb"]),
        "cfg_notes": str(d.get("notes") or ""),
        "cfg_holdout_on": holdout > 0,
        "cfg_holdout_pct": int(round(100 * holdout)) if holdout > 0 else int(round(100 * HOLDOUT_DEFAULT)),
    }


def _apply(values: dict) -> None:
    for k, v in values.items():
        st.session_state[k] = v


def _reset_defaults() -> None:
    _apply(_form_values(DEFAULTS))
    st.session_state["cfg_run_name"] = _fresh_name()


def _quick_test() -> None:
    _reset_defaults()
    _apply({"cfg_timesteps": 10_000, "cfg_eval_every": 0, "cfg_learning_starts": 2_000,
            "cfg_use_wandb": False, "cfg_notes": "Test rapide de la chaîne complète"})
    st.session_state["cfg_run_name"] = _fresh_name().replace("stan_sac_", "test_")


def _new_name() -> None:
    st.session_state["cfg_run_name"] = _fresh_name()


# Valeurs initiales (première visite) et nouveau nom après un lancement
for key, value in _form_values(DEFAULTS).items():
    st.session_state.setdefault(key, value)
st.session_state.setdefault("cfg_run_name", _fresh_name())
if st.session_state.pop("regen_run_name", False):
    st.session_state["cfg_run_name"] = _fresh_name()
# part de test mémorisée hors des bornes actuelles du curseur (ex. ancienne valeur) : ramenée dedans
st.session_state["cfg_holdout_pct"] = min(max(int(st.session_state["cfg_holdout_pct"]), int(round(100 * HOLDOUT_MIN))),
                                          int(round(100 * HOLDOUT_MAX)))
if st.session_state["cfg_learning_rate"] not in LR_CHOICES:
    LR_CHOICES = sorted(set(LR_CHOICES) | {st.session_state["cfg_learning_rate"]})
if st.session_state["cfg_batch_size"] not in BATCH_CHOICES:
    BATCH_CHOICES = sorted(set(BATCH_CHOICES) | {st.session_state["cfg_batch_size"]})

# =========================================================================== en-tête
st.title("Lancer un entraînement")
st.caption("Règle l'agent SAC puis lance-le : l'entraînement tourne en arrière-plan (tu peux fermer "
           "l'onglet), et se suit dans « Suivi en direct ». Les valeurs par défaut sont celles du notebook "
           "`sac_stan.ipynb`.")

with st.container(horizontal=True, gap="small"):
    st.button("Valeurs du notebook", icon=":material/restart_alt:", on_click=_reset_defaults,
              help="Remet tous les réglages aux valeurs par défaut (celles du notebook).")
    st.button("Test rapide", icon=":material/bolt:", on_click=_quick_test,
              help="10 000 pas, sans évaluation intermédiaire ni WandB : vérifie que tout marche "
                   "(≈ 2 min d'entraînement + l'évaluation finale).")

form_col, side_col = st.columns([2.6, 1], gap="large")

# =========================================================================== formulaire
with form_col:
    left, right = st.columns(2, gap="medium")

    with left:
        with st.container(border=True):
            st.markdown("##### :material/schedule: Durée et actions")
            st.number_input(
                "Nombre de pas d'entraînement (timesteps)", min_value=1_000, max_value=5_000_000,
                step=10_000, key="cfg_timesteps", persist_state=PERSIST,
                help="1 pas = 1 heure de marché vue par l'agent. Plus il y a de pas, plus il apprend "
                     "(et plus c'est long : ≈ 120 pas/s sur ce PC, donc 100 000 pas ≈ 14 min).")
            c1, c2 = st.columns(2)
            c1.number_input(
                "Position min", min_value=-1.0, max_value=3.0, step=0.5, format="%.1f",
                key="cfg_pos_min", persist_state=PERSIST,
                help="Position la plus basse que l'agent peut prendre. 0 = tout en cash. "
                     "Négatif = vente à découvert (pari à la baisse, risqué).")
            c2.number_input(
                "Position max", min_value=-1.0, max_value=3.0, step=0.5, format="%.1f",
                key="cfg_pos_max", persist_state=PERSIST,
                help="Position la plus haute. 1 = 100 % investi. Au-dessus de 1 = levier (emprunt, "
                     "avec intérêts et risque de faillite).")
            st.number_input(
                "Durée d'un épisode d'entraînement (heures)", min_value=24, max_value=24 * 365, step=24,
                key="cfg_episode_len", persist_state=PERSIST,
                help="Chaque épisode d'entraînement est une période tirée au hasard dans un des 9 datasets. "
                     "720 h = 1 mois. Des épisodes courts et variés apprennent mieux qu'un seul long.")

        with st.container(border=True):
            st.markdown("##### :material/emoji_events: Récompense")
            st.radio(
                "Ce que l'agent cherche à maximiser", options=list(REWARD_MODES),
                format_func=REWARD_MODES.get, key="cfg_reward", persist_state=PERSIST,
                help="**Rendement du portefeuille** (notebook) : l'agent est récompensé quand son "
                     "portefeuille gagne de l'argent. Rester en cash n'est jamais puni, même quand le "
                     "marché monte (d'où un agent souvent trop prudent).  \n"
                     "**Rendement par rapport au marché** : mon rendement moins celui de l'actif. Rester en "
                     "cash pendant une hausse est puni, sortir avant une baisse est récompensé, être "
                     "100 % investi rapporte ~0. L'agent apprend à battre le buy & hold. "
                     "Le score officiel ne change pas (valeur finale du portefeuille).")

        with st.container(border=True):
            st.markdown("##### :material/savings: Limiter les frais")
            st.slider(
                "Bande morte (deadband)", min_value=0.0, max_value=0.5, step=0.01, format="%.2f",
                key="cfg_deadband", persist_state=PERSIST,
                help="L'agent ne trade que si la position demandée s'écarte d'au moins cette valeur de la "
                     "position actuelle (0,10 = 10 points). Les petits ajustements sont ignorés : moins de "
                     "trades, moins de frais. 0 = désactivé.")
            st.number_input(
                "Pénalité de trading (trade_penalty)", min_value=0.0, max_value=0.1, step=0.001,
                format="%.4f", key="cfg_trade_penalty", persist_state=PERSIST,
                help="Retirée de la récompense à chaque changement de position (× la taille du changement), "
                     "pour que l'agent « sente » le coût des trades. 0,005 ≈ 5× les vrais frais (0,1 %). "
                     "Uniquement à l'entraînement. 0 = désactivée.")

        with st.container(border=True):
            st.markdown("##### :material/fact_check: Évaluation")
            st.number_input(
                "Évaluer tous les N pas (eval_every)", min_value=0, max_value=5_000_000, step=10_000,
                key="cfg_eval_every", persist_state=PERSIST,
                help="Toutes les N étapes, l'agent est évalué sur les 9 datasets en entier (score officiel, "
                     "≈ 3 min) et le meilleur modèle est gardé. 0 = jamais (seulement l'évaluation finale).")
            st.toggle(
                "Garder la fin des données pour un test hors échantillon", key="cfg_holdout_on",
                persist_state=PERSIST,
                help="Coupe les 9 datasets à une **même date** : l'agent s'entraîne (et le meilleur modèle est "
                     "choisi) uniquement sur les heures d'avant, puis il est joué **une seule fois**, à la fin, "
                     "sur les heures d'après, qu'il n'a jamais vues (ni sur cet actif, ni sur un autre). On voit "
                     "ainsi s'il sait trader un marché inconnu ou s'il a surtout appris cet historique. Le score "
                     "de ce run porte alors sur la période test : il n'est **pas** comparable au score officiel "
                     "(tout l'historique), à garder pour le rapport.")
            st.slider(
                "Part gardée pour le test (en moyenne par dataset)", min_value=int(round(100 * HOLDOUT_MIN)),
                max_value=int(round(100 * HOLDOUT_MAX)), step=5, format="%d %%", key="cfg_holdout_pct",
                disabled=not st.session_state["cfg_holdout_on"], persist_state=PERSIST,
                help="La date de coupe est choisie pour que chaque dataset garde en moyenne cette part de ses "
                     "heures en test. Les cryptos commencent en 2020 et les actions, l'or et les indices fin 2023 : "
                     "à date égale, la part de test est donc plus petite pour les cryptos.")
            if st.session_state["cfg_holdout_on"]:
                _preview = B.holdout_preview({**DEFAULTS, "holdout": st.session_state["cfg_holdout_pct"] / 100})
                if _preview and _preview.get("start") is not None:
                    _crypto = [v for k, v in _preview["shares"].items() if k.startswith("binance")]
                    _other = [v for k, v in _preview["shares"].items() if not k.startswith("binance")]

                    def _rng(vals):
                        lo, hi = 100 * min(vals), 100 * max(vals)
                        return F.pct(lo, 0) if round(lo) == round(hi) else f"{F.num(lo, 0)} à {F.pct(hi, 0)}"
                    _parts = ([f"{_rng(_crypto)} des heures des cryptos"] if _crypto else []) + \
                             ([f"{_rng(_other)} pour les actions, indices et or"] if _other else [])
                    st.caption(f"Test : toutes les heures à partir du **{_preview['start']:%d/%m/%Y}** "
                               f"({', '.join(_parts)}).")

    with right:
        with st.container(border=True):
            st.markdown("##### :material/psychology: Algorithme SAC")
            st.select_slider(
                "Taux d'apprentissage (learning_rate)", options=LR_CHOICES, key="cfg_learning_rate",
                format_func=lambda v: f"{v:.0e}".replace("e-0", "e-"), persist_state=PERSIST,
                help="Taille des pas de mise à jour des réseaux. Trop grand = instable, trop petit = "
                     "apprend lentement. 3e-4 est la valeur standard de SAC.")
            c1, c2 = st.columns(2)
            c1.number_input(
                "Horizon (gamma)", min_value=0.8, max_value=0.9999, step=0.005,
                format="%.4f", key="cfg_gamma", persist_state=PERSIST,
                help="Facteur d'actualisation : importance du futur. 0,99 ≈ l'agent regarde ~100 h devant "
                     "lui. Plus proche de 1 = plus long terme (mais apprentissage plus lent).")
            c2.selectbox(
                "Lots (batch_size)", BATCH_CHOICES, key="cfg_batch_size", persist_state=PERSIST,
                help="Nombre d'expériences passées utilisées à chaque mise à jour des réseaux.")
            c1, c2 = st.columns(2)
            c1.number_input(
                "Mémoire (buffer_size)", min_value=10_000, max_value=5_000_000, step=50_000,
                key="cfg_buffer_size", persist_state=PERSIST,
                help="Nombre d'expériences gardées en mémoire (replay buffer) pour apprendre. "
                     "Les plus anciennes sont oubliées.")
            c2.number_input(
                "Graine (seed)", min_value=0, max_value=1_000_000, step=1, key="cfg_seed",
                persist_state=PERSIST,
                help="Graine du hasard. Même graine + mêmes réglages = run reproductible. Changer la graine "
                     "permet de vérifier qu'un résultat n'est pas un coup de chance.")
            st.number_input(
                "Pas joués au hasard avant d'apprendre (learning_starts)", min_value=0, max_value=1_000_000,
                step=1_000, key="cfg_learning_starts", persist_state=PERSIST,
                help="L'agent joue au hasard pendant ces premiers pas pour remplir sa mémoire, "
                     "puis commence à apprendre.")
            c1, c2 = st.columns(2)
            c1.radio(
                "Exploration (ent_coef)", ["auto", "fixe"], key="cfg_ent_mode", horizontal=True,
                persist_state=PERSIST,
                format_func=lambda v: "auto" if v == "auto" else "fixe",
                help="SAC cherche à rester un peu aléatoire pour explorer. « auto » : SAC règle "
                     "lui-même ce niveau (recommandé). « fixe » : tu imposes le coefficient à droite.")
            c2.number_input(
                "Coefficient fixe", min_value=0.0001, max_value=1.0, step=0.01, format="%.4f",
                key="cfg_ent_value", disabled=st.session_state["cfg_ent_mode"] == "auto",
                persist_state=PERSIST,
                help="Coefficient d'entropie, utilisé seulement en mode « fixe ». Plus grand = plus "
                     "d'exploration.")
            st.text_input(
                "Réseau : neurones par couche (net_arch)", key="cfg_net_arch", persist_state=PERSIST,
                help="Taille des couches cachées des réseaux, séparées par des virgules. « 64, 64 » = 2 couches "
                     "de 64 neurones (rapide). « 256, 256 » = défaut de SAC, ~3× plus lent sur CPU.")
            with st.expander("Réglages avancés"):
                a1, a2, a3 = st.columns(3)
                a1.number_input(
                    "tau", min_value=0.0001, max_value=1.0, step=0.001, format="%.4f", key="cfg_tau",
                    persist_state=PERSIST,
                    help="Vitesse à laquelle les réseaux « cibles » suivent les critiques (stabilité). "
                         "0,005 = standard.")
                a2.number_input(
                    "reward_scale", min_value=0.1, max_value=10_000.0, step=10.0, format="%.1f",
                    key="cfg_reward_scale", persist_state=PERSIST,
                    help="Multiplie la récompense : les log-rendements horaires (~0,001) sont trop petits "
                         "pour le réseau sans ce facteur.")
                a3.number_input(
                    "Threads CPU", min_value=1, max_value=max(1, os.cpu_count() or 4), step=1,
                    key="cfg_torch_threads", persist_state=PERSIST,
                    help="Nombre de cœurs utilisés par torch. 4 est le plus rapide mesuré sur ce PC.")

    with st.container(border=True):
        st.markdown("##### :material/monitoring: Suivi")
        s1, s2 = st.columns(2, gap="medium")
        with s1:
            c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
            c1.text_input(
                "Nom du run", key="cfg_run_name", max_chars=100, persist_state=PERSIST,
                help="Dossier runs/<nom>/ et nom dans WandB. Lettres, chiffres, _ - . uniquement.")
            c2.button(":material/autorenew:", on_click=_new_name, help="Nouveau nom (date et heure)",
                      key="btn_new_name")
            st.toggle(
                "Envoyer dans WandB", key="cfg_use_wandb", persist_state=PERSIST,
                help=f"Envoie aussi les courbes dans le projet WandB de l'équipe "
                     f"({DEFAULTS.get('wandb_entity')}/{DEFAULTS.get('wandb_project')}). "
                     "Si WandB ne répond pas, le run continue sans.")
        with s2:
            st.text_area(
                "Notes", key="cfg_notes", height=100, persist_state=PERSIST,
                placeholder="Ex. : deadband 0.2 pour réduire encore les trades",
                help="Texte libre pour te souvenir de ce que tu testes (affiché dans le suivi).")


# =========================================================================== lecture du formulaire
def _parse_net_arch(text: str) -> list[int] | None:
    parts = [p.strip() for p in str(text).replace(";", ",").replace(" ", ",").split(",") if p.strip()]
    try:
        arch = [int(p) for p in parts]
    except ValueError:
        return None
    return arch if arch and all(0 < n <= 4096 for n in arch) and len(arch) <= 6 else None


ss = st.session_state
errors: list[str] = []
warnings: list[str] = []
net_arch = _parse_net_arch(ss["cfg_net_arch"])
if net_arch is None:
    errors.append("Réseau (net_arch) : écris des entiers séparés par des virgules, ex. « 64, 64 ».")
run_name = str(ss["cfg_run_name"] or "").strip()
if not B.RUN_NAME_RE.match(run_name):
    errors.append(f"Nom du run : {B.RUN_NAME_RULES}.")
elif B.run_exists(run_name):
    errors.append(f"Un run nommé « {run_name} » existe déjà : change le nom (bouton ↻).")
if ss["cfg_pos_min"] >= ss["cfg_pos_max"]:
    errors.append("Position : le min doit être plus petit que le max.")
if ss["cfg_batch_size"] > ss["cfg_buffer_size"]:
    errors.append("La taille des lots ne peut pas dépasser la mémoire (buffer_size).")
if ss["cfg_learning_starts"] >= ss["cfg_timesteps"]:
    warnings.append("learning_starts ≥ timesteps : l'agent ne fera que des actions aléatoires.")
if ss["cfg_eval_every"] > ss["cfg_timesteps"]:
    warnings.append("eval_every > timesteps : aucune évaluation intermédiaire n'aura lieu.")
if ss["cfg_pos_max"] > 1 or ss["cfg_pos_min"] < 0:
    warnings.append("Positions hors de [0, 1] : levier ou vente à découvert, l'agent peut faire faillite.")

values = {
    "run_name": run_name,
    "timesteps": int(ss["cfg_timesteps"]),
    "position_range": (float(ss["cfg_pos_min"]), float(ss["cfg_pos_max"])),
    "episode_len": int(ss["cfg_episode_len"]),
    "reward_scale": float(ss["cfg_reward_scale"]),
    "reward": str(ss["cfg_reward"]),
    "deadband": float(ss["cfg_deadband"]),
    "trade_penalty": float(ss["cfg_trade_penalty"]),
    "learning_rate": float(ss["cfg_learning_rate"]),
    "buffer_size": int(ss["cfg_buffer_size"]),
    "learning_starts": int(ss["cfg_learning_starts"]),
    "batch_size": int(ss["cfg_batch_size"]),
    "tau": float(ss["cfg_tau"]),
    "gamma": float(ss["cfg_gamma"]),
    "ent_coef": "auto" if ss["cfg_ent_mode"] == "auto" else float(ss["cfg_ent_value"]),
    "net_arch": net_arch or DEFAULTS.get("net_arch", [64, 64]),
    "seed": int(ss["cfg_seed"]),
    "eval_every": int(ss["cfg_eval_every"]),
    "holdout": int(ss["cfg_holdout_pct"]) / 100 if ss["cfg_holdout_on"] else 0.0,
    "torch_threads": int(ss["cfg_torch_threads"]),
    "use_wandb": bool(ss["cfg_use_wandb"]),
    "wandb_entity": DEFAULTS.get("wandb_entity"),
    "wandb_project": DEFAULTS.get("wandb_project"),
    "data_glob": DEFAULTS.get("data_glob", "data/*.pkl"),
    "notes": str(ss["cfg_notes"] or "").strip(),
}
cfg = None
if not errors:
    try:
        cfg = B.TrainConfig.from_dict(values)
    except Exception as exc:
        errors.append(f"Configuration invalide : {exc}")
    else:
        errors.extend(e for e in B.validate_config(cfg) if e not in errors)

# =========================================================================== récapitulatif
active_runs = [r for r in B.run_summaries() if B.is_active(r["state"])]
with side_col:
    with st.container(border=True):
        st.markdown("##### :material/timer: Durée estimée")
        biggest = max(values["net_arch"])
        fps = 120 if biggest <= 64 else 75 if biggest <= 128 else 40
        train_s = values["timesteps"] / fps
        n_inter = values["timesteps"] // values["eval_every"] if values["eval_every"] > 0 else 0
        n_final = 1 + (1 if n_inter > 0 else 0)
        n_base = 0 if B.bh_cached(values) else 1  # buy & hold à calculer au démarrage du run
        # Avec un test hors échantillon, les évaluations intermédiaires et le choix du modèle ne
        # jouent que la partie entraînement (1 − holdout), puis le modèle retenu joue la partie test.
        h = values["holdout"]
        if h > 0:  # part réelle des heures dans la période test (tous datasets confondus)
            h = (B.holdout_preview(values) or {}).get("test_weight", h)
        w_sel = 1 - h
        n_evals = n_inter + n_final + n_base + (1 if h > 0 else 0)
        eval_s, n_measured = B.typical_eval_seconds(values["data_glob"], default=EVAL_MINUTES * 60)
        evals_s = ((n_inter + n_final) * w_sel + h + n_base) * eval_s
        total_s = train_s + evals_s
        if active_runs:
            total_s *= 2
        st.metric("Durée estimée", f"≈ {F.duration(total_s)}", label_visibility="collapsed")
        details = [f"Entraînement ≈ {F.duration(train_s)} (≈ {fps} pas/s)",
                   f"{n_evals} évaluation{'s' if n_evals > 1 else ''} ≈ {F.duration(evals_s)}"
                   f" ({n_inter} intermédiaire{'s' if n_inter > 1 else ''}, {n_final} finale{'s' if n_final > 1 else ''}"
                   + (", 1 sur la partie test" if h > 0 else "")
                   + (", 1 buy & hold" if n_base else "") + ")",
                   (f"Une évaluation sur tout l'historique ≈ {F.duration(eval_s)}, mesurée sur tes runs "
                    f"({n_measured} mesures)" if n_measured
                    else f"Durée d'une évaluation supposée (~{EVAL_MINUTES:.0f} min) : elle sera mesurée "
                         "dès ton premier run avec évaluations")]
        if active_runs:
            details.append("× 2 car un autre run utilise déjà le CPU")
        end = datetime.now() + timedelta(seconds=total_s)
        details.append(f"Fin prévue vers {end:%H:%M}" + (" (demain)" if end.date() > datetime.now().date() else ""))
        st.caption("  \n".join(details))

    if active_runs:
        names = ", ".join(f"**{r['name']}**" for r in active_runs)
        st.warning(f"Déjà en cours : {names}. Les runs se partageront le CPU : chacun ira environ "
                   "deux fois moins vite.", icon=":material/warning:")

    changed = []
    labels = {"timesteps": "timesteps", "position_range": "positions", "episode_len": "épisode",
              "deadband": "deadband", "trade_penalty": "pénalité", "learning_rate": "learning_rate",
              "gamma": "gamma", "batch_size": "batch_size", "buffer_size": "buffer_size",
              "learning_starts": "learning_starts", "ent_coef": "ent_coef", "net_arch": "net_arch",
              "seed": "seed", "eval_every": "eval_every", "tau": "tau", "reward_scale": "reward_scale",
              "torch_threads": "threads", "use_wandb": "WandB", "reward": "récompense",
              "holdout": "test hors échantillon"}

    def _show(v):
        """Valeur à la française : 100 000, 0,1, 3e-4 ; listes avec « ; » si décimales."""
        if isinstance(v, bool):
            return "oui" if v else "non"
        if isinstance(v, (list, tuple)):
            decimals = any(isinstance(x, float) and not float(x).is_integer() for x in v)
            return "[" + (" ; " if decimals else ", ").join(_show(x) for x in v) + "]"
        if isinstance(v, int):
            return F.num(v, 0)
        if isinstance(v, float):
            if v.is_integer():
                return F.num(v, 0)
            s = f"{v:.6g}"
            return s.replace("e-0", "e-") if "e" in s else s.replace(".", ",")
        if v in REWARD_MODES:
            return REWARD_MODES[v].lower()
        return str(v)

    def _show_holdout(v):
        return f"{F.pct(100 * v, 0)} des données" if v and v > 0 else "non"

    for k, lab in labels.items():
        a, b = DEFAULTS.get(k), values.get(k)
        if isinstance(a, (list, tuple)):
            a, b = [float(x) for x in a], [float(x) for x in (b or [])]
        if a != b:
            show = _show_holdout if k == "holdout" else _show
            changed.append(f"{lab} : {show(DEFAULTS.get(k))} → **{show(values.get(k))}**")
    with st.container(border=True):
        st.markdown("##### :material/difference: Par rapport au notebook")
        st.caption("  \n".join(changed) if changed else "Aucun changement : réglages du notebook.")

    for e in errors:
        st.error(e, icon=":material/error:")
    for w in warnings:
        st.warning(w, icon=":material/warning:")

    # Rappel (non bloquant) : un nom automatique et une note vide se retrouvent mal ensuite
    auto_name = B.is_auto_name(run_name)
    no_notes = not values["notes"]
    if auto_name or no_notes:
        what, examples, why = [], [], []
        if auto_name:
            what.append("un nom parlant")
            examples.append("`stan_sac_levier3_seed1`")
            why.append(f"« {run_name} » est un nom automatique (date et heure)")
        if no_notes:
            what.append("une note")
            examples.append("« levier x3 pour voir si le risque paie »")
            why.append("la note est vide")
        st.warning(
            f"Pense à donner {' et '.join(what)} à ce run (ex. {', '.join(examples)}) : "
            f"{' et '.join(why)}. Tu t'y retrouveras mieux dans le suivi, la comparaison et WandB. "
            "Tu pourras aussi les changer après coup dans « Suivi en direct ».",
            icon=":material/edit_note:")

    launch = st.button("Lancer l'entraînement", type="primary", icon=":material/rocket_launch:",
                       width="stretch", disabled=bool(errors) or cfg is None,
                       key="btn_launch")
    if launch and cfg is not None:
        run_dir = None
        try:
            with st.spinner("Lancement…"):
                run_dir = B.create_run(cfg)
                B.launch(run_dir)
        except Exception as exc:
            if run_dir is not None:
                B.discard_unlaunched(run_dir)  # le nom reste libre pour réessayer
            st.error(f"Impossible de lancer l'entraînement : {exc}", icon=":material/error:")
        else:
            st.session_state["pending_run"] = cfg.run_name
            st.session_state["regen_run_name"] = True
            st.session_state["flash"] = f"Entraînement « {cfg.run_name} » lancé."
            time.sleep(0.3)
            st.switch_page(MONITOR_PAGE)
