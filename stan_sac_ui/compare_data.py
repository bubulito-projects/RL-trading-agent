"""Logique de la page « Comparer les runs » (aucune dépendance à Streamlit : testable seule).

Un « record » = un run lu sur le disque (voir ``make_record`` / ``load_records``) :
nom, état, date de lancement, config normalisée et final_eval.json (ou None).

Tous les calculs partent de ``final_eval.json["per_dataset"]`` : le score d'un run est la
moyenne des valeurs finales du portefeuille sur les datasets retenus, le buy & hold la
moyenne des buy & hold de ces mêmes datasets. Exclure un dataset (ex. DOGEEUR) recalcule
donc tout sans lui. Sans exclusion, on retrouve exactement ``final_eval["score"]``.

Groupes de seeds : des runs dont la config est identique à part la seed et les réglages
sans effet sur le résultat (nom, notes, WandB, threads torch) forment un groupe ; on donne
pour chaque groupe moyenne ± écart-type. La fréquence des évaluations intermédiaires
(eval_every) compte : sans elles, pas de meilleur checkpoint (model_best) que l'évaluation
finale pourrait retenir. Un run arrêté avant la fin n'est groupé qu'avec des runs arrêtés
au même nombre de pas (jamais avec des runs allés au bout).

Runs avec test hors échantillon (config « holdout » > 0) : leur final_eval.json porte sur la
partie test (les heures les plus récentes, jamais vues) et, dans « train », sur la partie
entraînement. Leurs scores ne sont pas comparables au score officiel (tout l'historique) :
la page les montre à part (``is_holdout``, ``holdout_table``, ``holdout_groups_table``).

Tests : .venv\\Scripts\\python tests_ui\\test_compare.py
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from stan_sac.config import REWARD_MODES, TrainConfig
from stan_sac_ui import fmt as F

INITIAL = 1000.0  # valeur de départ du portefeuille (imposée par le sujet)

# Réglages ignorés pour former les groupes de seeds (sans effet sur le résultat, ou la seed
# elle-même). Les clés qui commencent par "wandb_" sont ignorées aussi. eval_every n'en fait
# PAS partie : model_best n'est sauvegardé que pendant les évaluations intermédiaires, et
# l'évaluation finale garde le meilleur de model / model_best (voir stan_sac/train.py).
GROUP_IGNORED = ("seed", "run_name", "notes", "use_wandb", "torch_threads")
# Réglages jamais montrés dans « Ce qui diffère » (ils diffèrent toujours ou c'est du texte libre)
DIFF_IGNORED = ("run_name", "notes")
# Préfixes de noms de runs de test, exclus de la sélection par défaut
TEST_PREFIXES = ("test_", "ui_test_")

REWARD_SHORT = {"log_return": "portefeuille", "excess_return": "marché"}

# clé de config -> libellé français (ordre = ordre d'affichage)
SETTING_LABELS = {
    "reward": "Récompense",
    "position_range": "Positions min–max",
    "deadband": "Bande morte",
    "trade_penalty": "Pénalité par trade",
    "timesteps": "Pas d'entraînement",
    "seed": "Seed",
    "episode_len": "Durée d'un épisode (h)",
    "reward_scale": "Échelle de la récompense",
    "learning_rate": "Taux d'apprentissage",
    "buffer_size": "Taille du replay buffer",
    "learning_starts": "Actions aléatoires au début (pas)",
    "batch_size": "Taille du batch",
    "tau": "tau (mise à jour des cibles)",
    "gamma": "gamma (actualisation)",
    "ent_coef": "Coefficient d'entropie",
    "net_arch": "Architecture du réseau",
    "data_glob": "Datasets (data_glob)",
    "eval_every": "Évaluation tous les (pas)",
    "holdout": "Part gardée pour le test",
    "torch_threads": "Threads torch",
    "use_wandb": "Suivi WandB",
    "wandb_entity": "WandB : entité",
    "wandb_project": "WandB : projet",
}
# Toujours dans le libellé d'un groupe
LABEL_BASE_KEYS = ("reward", "position_range", "deadband")
# Morceau de libellé d'un groupe pour un réglage qui varie entre les groupes ("{}" = valeur)
LABEL_TEMPLATES = {
    "trade_penalty": "pénalité {}",
    "timesteps": "{} pas",
    "learning_rate": "lr {}",
    "episode_len": "épisodes de {} h",
    "reward_scale": "échelle {}",
    "buffer_size": "buffer {}",
    "learning_starts": "apprend après {} pas",
    "batch_size": "batch {}",
    "tau": "tau {}",
    "gamma": "gamma {}",
    "ent_coef": "entropie {}",
    "net_arch": "réseau {}",
    "data_glob": "données {}",
    "eval_every": "éval. tous les {} pas",   # 0 : « sans éval. intermédiaire » (voir _label_part)
    "holdout": "test {}",                    # 0 : « sans test » (voir _label_part)
}


# =========================================================================== petits outils
def _num(x: Any) -> float | None:
    """Float fini ou None (bool exclus)."""
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _nan(x: Any) -> float:
    v = _num(x)
    return float("nan") if v is None else v


def short_num(x: Any) -> str:
    """Nombre court à la française : 2.0 -> '2', 0.005 -> '0,005', 100000 -> '100 000'."""
    v = _num(x)
    if v is None:
        return str(x)
    if v == int(v) and abs(v) < 1e15:
        return F.num(v, 0)
    return f"{v:.6g}".replace(".", ",")


def positions_text(pr: Any) -> str:
    """[0.0, 2.0] -> '0–2'."""
    try:
        lo, hi = list(pr)[:2]
        return f"{short_num(lo)}–{short_num(hi)}"
    except (TypeError, ValueError):
        return str(pr)


def reward_label(reward: Any) -> str:
    return REWARD_MODES.get(str(reward), str(reward))


def setting_text(key: str, value: Any) -> str:
    """Valeur d'un réglage en texte lisible (pour les tableaux et les libellés)."""
    if key == "reward":
        return reward_label(value)
    if key == "position_range":
        return positions_text(value)
    if key == "deadband":
        v = _num(value)
        return F.num(v, 2) if v is not None else str(value)
    if key == "holdout":
        v = _num(value)
        return F.pct(100 * v, 0) if v else "non"
    if key == "net_arch" and isinstance(value, (list, tuple)):
        return " × ".join(str(int(n)) if _num(n) is not None else str(n) for n in value)
    if isinstance(value, bool):
        return "oui" if value else "non"
    if _num(value) is not None:
        return short_num(value)
    return "—" if value is None else str(value)


def setting_label(key: str) -> str:
    return SETTING_LABELS.get(key, key)


def _ordered_keys(keys: Iterable[str]) -> list[str]:
    order = list(SETTING_LABELS)
    return sorted(set(keys), key=lambda k: (order.index(k) if k in order else len(order), k))


def _is_group_ignored(key: str) -> bool:
    return key in GROUP_IGNORED or key.startswith("wandb_")


def _canon(v: Any) -> str:
    return json.dumps(v, sort_keys=True, default=str, ensure_ascii=False)


def normalize_config(cfg: dict | None) -> dict:
    """Config complétée avec les défauts de TrainConfig et remise dans les bons types (une
    vieille config sans "reward" vaut "log_return", position_range devient [0.0, 1.0]...).
    Les clés inconnues de TrainConfig sont gardées telles quelles."""
    cfg = dict(cfg or {})
    try:
        base = TrainConfig.from_dict(cfg).to_dict()
    except Exception:  # noqa: BLE001  (config illisible : défauts + valeurs brutes)
        base = {**TrainConfig().to_dict(), **cfg}
    known = set(base)
    base.update({k: v for k, v in cfg.items() if k not in known})
    base["run_name"] = cfg.get("run_name", "")
    return base


# =========================================================================== records
def make_record(name: str, config: dict | None, final: dict | None = None, state: str = "unknown",
                state_label: str | None = None, started_at: datetime | None = None,
                run_dir: Any = None) -> dict:
    """Un run prêt pour les calculs de comparaison."""
    raw = config if isinstance(config, dict) else {}
    return {
        "name": str(name),
        "dir": Path(run_dir) if run_dir is not None else None,
        "state": state,
        "state_label": state_label or state,
        "started_at": started_at,
        "raw_config": raw,
        "config": normalize_config(raw),
        "notes": str(raw.get("notes") or ""),
        "final": final if isinstance(final, dict) else None,
    }


def load_records(state_fn: Callable[[dict | None, Path], str] | None = None,
                 state_labels: dict[str, str] | None = None) -> list[dict]:
    """Tous les runs de runs/ (lecture seule), du plus récent au plus ancien.
    state_fn(status, run_dir) -> état affiché (défaut : celui de stan_sac.runs.list_runs) ;
    state_labels : état -> libellé."""
    from stan_sac import runs as R
    from stan_sac.io_utils import parse_iso

    out = []
    for info in R.list_runs():
        d = Path(info["dir"])
        state = info.get("state") or "unknown"
        if state_fn is not None:
            state = state_fn(R.read_status(d), d)
        cfg = R.read_json(d / "config.json")
        final = R.read_json(d / "final_eval.json")
        started = parse_iso(info.get("started_at"))
        out.append(make_record(info["name"], cfg if isinstance(cfg, dict) else {}, final, state,
                               (state_labels or {}).get(state, state), started, d))
    return out


def dataset_rows(rec: dict) -> list[dict]:
    """Lignes de final_eval["per_dataset"] avec des noms de champs simples."""
    final = rec.get("final") or {}
    rows = []
    for r in final.get("per_dataset") or []:
        if not isinstance(r, dict) or "dataset" not in r:
            continue
        rows.append({
            "dataset": str(r["dataset"]),
            "value": _nan(r.get("portfolio_valuation")),
            "bh": _nan(r.get("buy_and_hold")),
            "market_pct": _nan(r.get("market_return_%")),
            "mean_position": _nan(r.get("mean_position")),
            "trades_pct": _nan(r.get("trades_%")),
            "bankrupt": bool(r.get("bankrupt")),
        })
    return rows


def has_result(rec: dict) -> bool:
    """True si le run a une évaluation finale exploitable."""
    final = rec.get("final")
    if not isinstance(final, dict):
        return False
    return bool(dataset_rows(rec)) or _num(final.get("score")) is not None


def all_datasets(records: Iterable[dict]) -> list[str]:
    """Datasets présents dans au moins une évaluation finale (triés)."""
    names: set[str] = set()
    for rec in records:
        names.update(r["dataset"] for r in dataset_rows(rec))
    return sorted(names)


def _mean(values: list[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def run_metrics(rec: dict, excluded: Iterable[str] = ()) -> dict:
    """Score, buy & hold et indicateurs d'un run sur les datasets non exclus.
    Toutes les valeurs valent NaN si le run n'a pas de résultat."""
    excluded = set(excluded)
    nan = float("nan")
    out = {"score": nan, "bh": nan, "gap_pct": nan, "n_beaten": nan, "n_datasets": 0,
           "trades_pct": nan, "mean_position": nan, "bh_x2": nan, "n_bankrupt": 0, "beats": False}
    if not has_result(rec):
        return out
    rows = [r for r in dataset_rows(rec) if r["dataset"] not in excluded]
    final = rec["final"]
    if rows:
        values = [r["value"] for r in rows]
        bhs = [r["bh"] for r in rows]
        out["score"] = _mean(values)
        out["bh"] = _mean(bhs) if not any(math.isnan(b) for b in bhs) else nan
        with_bh = [r for r in rows if not math.isnan(r["bh"]) and not math.isnan(r["value"])]
        out["n_beaten"] = sum(r["value"] > r["bh"] for r in with_bh) if with_bh else nan
        out["n_datasets"] = len(rows)
        out["trades_pct"] = _mean([r["trades_pct"] for r in rows])
        out["mean_position"] = _mean([r["mean_position"] for r in rows])
        out["n_bankrupt"] = sum(r["bankrupt"] for r in rows)
        # Buy & hold avec levier ×2 (position 2 achetée au début puis gardée) : rendement doublé,
        # 1000 · (1 + 2 r) = 2 · BH − 1000 par dataset (faillite = 0), sans intérêts d'emprunt.
        if not math.isnan(out["bh"]):
            out["bh_x2"] = float(np.mean([max(0.0, 2 * b - INITIAL) for b in bhs]))
    elif not excluded and not dataset_rows(rec):
        # vieille évaluation sans détail par dataset : seulement le score global
        out["score"] = _nan(final.get("score"))
        out["bh"] = _nan(final.get("buy_and_hold"))
    if not math.isnan(out["score"]) and not math.isnan(out["bh"]) and out["bh"] > 0:
        out["gap_pct"] = 100 * (out["score"] / out["bh"] - 1)
        out["beats"] = bool(out["score"] > out["bh"])
    return out


# =========================================================================== test hors échantillon
def holdout_of(rec: dict) -> float:
    """Part de chaque dataset gardée pour le test (0.0 = run classique)."""
    v = _num(rec["config"].get("holdout"))
    return v if v and 0 < v < 1 else 0.0


def is_holdout(rec: dict) -> bool:
    """True pour un run avec test hors échantillon : son résultat porte sur la partie test et
    ne doit jamais être mélangé aux scores sur tout l'historique."""
    final = rec.get("final")
    return holdout_of(rec) > 0 or (isinstance(final, dict) and final.get("eval_part") == "test")


def _test_start_day(rec: dict) -> str:
    """Date de début de la période test (« 26/05/2025 »), lue dans final_eval.json."""
    final = rec.get("final")
    start = final.get("test_start") if isinstance(final, dict) else None
    return F.day(str(start)) if start else "—"


def train_record(rec: dict) -> dict:
    """Le même run vu sur sa partie entraînement (final_eval["train"]) : pour run_metrics."""
    final = rec.get("final")
    train = final.get("train") if isinstance(final, dict) else None
    return {**rec, "final": train if isinstance(train, dict) else None}


def holdout_table(records: list[dict], excluded: Iterable[str] = (), n_datasets: int | None = None) -> pd.DataFrame:
    """Runs avec test : score et écart au buy & hold sur la partie test (jamais vue) et sur la
    partie entraînement, pour voir ce que l'agent garde sur des données inconnues."""
    excluded = list(excluded)
    if n_datasets is None:
        n_datasets = len([d for d in all_datasets(records) if d not in set(excluded)])
    rows = []
    for rec in records:
        c = rec["config"]
        test = run_metrics(rec, excluded)
        train = run_metrics(train_record(rec), excluded)
        started = rec.get("started_at")
        if isinstance(started, datetime) and started.tzinfo is not None:
            started = started.astimezone().replace(tzinfo=None)
        drop = (test["gap_pct"] - train["gap_pct"]
                if not (math.isnan(test["gap_pct"]) or math.isnan(train["gap_pct"])) else float("nan"))
        rows.append({
            "Run": rec["name"],
            "État": rec["state_label"],
            "Test : agent": test["score"],
            "Test : buy & hold": test["bh"],
            "Test : écart vs B&H (%)": test["gap_pct"],
            f"Test : datasets battus (/{n_datasets})": test["n_beaten"],
            "Entraînement : agent": train["score"],
            "Entraînement : buy & hold": train["bh"],
            "Entraînement : écart vs B&H (%)": train["gap_pct"],
            "Écart test − entraînement (points)": drop,
            "Test à partir du": _test_start_day(rec),
            "Part test (%)": 100 * holdout_of(rec),
            "Récompense": reward_label(c.get("reward")),
            "Positions": positions_text(c.get("position_range")),
            "Seed": _nan(c.get("seed")),
            "Pas d'entraînement": _nan(c.get("timesteps")),
            "Lancé le": started,
            "Notes": rec["notes"],
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["Lancé le"] = pd.to_datetime(df["Lancé le"], errors="coerce")
    return df


def holdout_groups_table(groups: list[dict], excluded: Iterable[str] = ()) -> pd.DataFrame:
    """Groupes de seeds de runs avec test : moyenne ± écart-type du score test, écart moyen au
    buy & hold en test et à l'entraînement (du meilleur au moins bon écart en test)."""
    rows = []
    for g in groups:
        s = group_stats(g, excluded)
        train_gaps = [run_metrics(train_record(r), excluded)["gap_pct"] for r in g["records"]]
        test_gaps = [run_metrics(r, excluded)["gap_pct"] for r in g["records"]]
        mean_txt = F.num(s["mean"]) if s["n"] else "—"
        if s["n"] > 1:
            mean_txt += f" ± {F.num(s['std'])}"
        rows.append({
            "Groupe": s["label"],
            "Runs": s["n"],
            "Test : moyenne ± écart-type": mean_txt,
            "Test : moyenne": s["mean"],
            "Test : buy & hold": s["bh"],
            "Test : écart moyen vs B&H (%)": _mean(test_gaps),
            "Entraînement : écart moyen vs B&H (%)": _mean(train_gaps),
            "Battent le B&H en test": s["n_beats"],
            "Seeds": ", ".join(setting_text("seed", x) for x in s["seeds"]),
            "Noms des runs": ", ".join(s["runs"]),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Test : écart moyen vs B&H (%)", ascending=False, na_position="last",
                            kind="stable").reset_index(drop=True)
    return df


def position_max(rec: dict) -> float:
    try:
        return float(list(rec["config"].get("position_range") or (0, 1))[1])
    except (TypeError, ValueError, IndexError):
        return 1.0


def default_selection(records: Iterable[dict]) -> list[str]:
    """Runs comparés par défaut : terminés, avec résultat, hors runs de test."""
    return [r["name"] for r in records
            if has_result(r) and r["state"] == "finished" and not r["name"].startswith(TEST_PREFIXES)]


def stopped_at(rec: dict) -> int | str | None:
    """Nombre de pas réellement faits par un run arrêté AVANT sa cible (final_eval « step »
    inférieur aux timesteps de la config), "?" s'il a été arrêté avant la fin sans nombre de pas
    connu (vieille évaluation), None s'il est allé au bout (ou n'a pas de résultat)."""
    final = rec.get("final")
    if not isinstance(final, dict):
        return None
    step = _num(final.get("step"))
    target = _num(rec["config"].get("timesteps"))
    if step is not None and target is not None:
        return int(step) if step < target else None
    if final.get("stopped_early") is True or rec.get("state") == "stopped":
        return "?"
    return None


def stopped_text(stop: int | str | None) -> str:
    """Texte court pour un run arrêté avant la fin (vide s'il est allé au bout)."""
    if stop is None:
        return ""
    return "arrêté avant la fin" if stop == "?" else f"arrêté à {F.steps(stop)} pas"


# =========================================================================== groupes de seeds
def group_key(cfg: dict) -> str:
    """Clé de groupe : la config sans la seed ni les réglages sans effet sur le résultat."""
    return _canon({k: v for k, v in sorted(cfg.items()) if not _is_group_ignored(k)})


def record_group_key(rec: dict) -> str:
    """Clé de groupe d'un run : celle de sa config, plus le nombre de pas réellement faits s'il
    a été arrêté avant la fin (la config garde toujours la cible de timesteps)."""
    key = group_key(rec["config"])
    stop = stopped_at(rec)
    return key if stop is None else _canon({"config": key, "stopped_at": stop})


def make_groups(records: Iterable[dict]) -> list[dict]:
    """Groupes de seeds parmi les runs qui ont un résultat. Ordre stable : par date de
    lancement du premier run du groupe (sert aussi à attribuer les couleurs). Chaque
    groupe : key, config, stopped_at (voir stopped_at), records, label (voir group_labels)."""
    groups: dict[str, dict] = {}
    for rec in records:
        if not has_result(rec):
            continue
        k = record_group_key(rec)
        groups.setdefault(k, {"key": k, "config": rec["config"], "stopped_at": stopped_at(rec),
                              "records": []})["records"].append(rec)

    def first_start(g: dict) -> tuple:
        ts = [r["started_at"].timestamp() for r in g["records"] if r.get("started_at")]
        return (min(ts) if ts else float("inf"), g["records"][0]["name"])

    out = sorted(groups.values(), key=first_start)
    for g in out:
        g["records"].sort(key=lambda r: (_num(r["config"].get("seed")) or 0, r["name"]))
    for g, label in zip(out, group_labels(out)):
        g["label"] = label
    return out


def _label_part(key: str, value: Any) -> str:
    """Morceau de libellé de groupe pour un réglage qui varie, ex. « pénalité 0,01 »."""
    if key == "eval_every" and _num(value) == 0:
        return "sans éval. intermédiaire"
    if key == "holdout" and not _num(value):
        return "sans test"
    return LABEL_TEMPLATES.get(key, key + " {}").format(setting_text(key, value))


def group_labels(groups: list[dict]) -> list[str]:
    """Libellés lisibles et uniques, ex. « marché · positions 0–2 · deadband 0,10 ». On
    ajoute les autres réglages seulement s'ils varient d'un groupe à l'autre, et « arrêté à
    N pas » pour un groupe de runs arrêtés avant la fin."""
    cfgs = [g["config"] for g in groups]
    keys = _ordered_keys(k for c in cfgs for k in c if not _is_group_ignored(k))
    varying = [k for k in keys if k not in LABEL_BASE_KEYS
               and len({_canon(c.get(k)) for c in cfgs}) > 1]
    labels = []
    for g, c in zip(groups, cfgs):
        reward = c.get("reward")
        parts = [REWARD_SHORT.get(str(reward), reward_label(reward)),
                 f"positions {positions_text(c.get('position_range'))}",
                 f"deadband {setting_text('deadband', c.get('deadband'))}"]
        parts += [_label_part(k, c.get(k)) for k in varying]
        if g.get("stopped_at") is not None:
            parts.append(stopped_text(g["stopped_at"]))
        labels.append(" · ".join(parts))
    seen: dict[str, int] = {}
    for i, lab in enumerate(labels):  # filet de sécurité : jamais deux groupes au même nom
        seen[lab] = seen.get(lab, 0) + 1
        if seen[lab] > 1:
            labels[i] = f"{lab} (#{seen[lab]})"
    return labels


def group_stats(group: dict, excluded: Iterable[str] = ()) -> dict:
    """n, moyenne, écart-type (ddof=1, NaN si un seul run), min, max, nb de runs qui battent
    le buy & hold, buy & hold de référence et écart de la moyenne au buy & hold (%)."""
    excluded = list(excluded)
    mets = [run_metrics(r, excluded) for r in group["records"]]
    scores = np.array([m["score"] for m in mets if not math.isnan(m["score"])], dtype=float)
    bhs = [m["bh"] for m in mets if not math.isnan(m["bh"])]
    n = int(len(scores))
    mean = float(scores.mean()) if n else float("nan")
    bh = float(np.mean(bhs)) if bhs else float("nan")
    return {
        "label": group.get("label", ""),
        "n": n,
        "mean": mean,
        "std": float(scores.std(ddof=1)) if n > 1 else float("nan"),
        "min": float(scores.min()) if n else float("nan"),
        "max": float(scores.max()) if n else float("nan"),
        "n_beats": int(sum(m["beats"] for m in mets)),
        "bh": bh,
        "gap_pct": 100 * (mean / bh - 1) if n and bh and not math.isnan(bh) else float("nan"),
        "runs": [r["name"] for r in group["records"]],
        "seeds": [r["config"].get("seed") for r in group["records"]],
        "scores": [m["score"] for m in mets],
        "bh_x2": _mean([m["bh_x2"] for m in mets]),
    }


# =========================================================================== tableaux
def runs_table(records: list[dict], excluded: Iterable[str] = (), n_datasets: int | None = None) -> pd.DataFrame:
    """Tableau de tous les runs (colonnes en français, valeurs numériques non arrondies)."""
    excluded = list(excluded)
    if n_datasets is None:
        n_datasets = len([d for d in all_datasets(records) if d not in set(excluded)])
    beaten_col = f"Datasets battus (/{n_datasets})"
    rows = []
    for rec in records:
        c = rec["config"]
        m = run_metrics(rec, excluded)
        started = rec.get("started_at")
        if isinstance(started, datetime) and started.tzinfo is not None:
            started = started.astimezone().replace(tzinfo=None)
        rows.append({  # résultats d'abord (lisibles sans faire défiler), réglages ensuite
            "Run": rec["name"],
            "État": rec["state_label"],
            "Score final": m["score"],
            "Écart vs B&H (%)": m["gap_pct"],
            beaten_col: m["n_beaten"],
            "Heures tradées (%)": m["trades_pct"],
            "Position moyenne (%)": 100 * m["mean_position"],
            "Récompense": reward_label(c.get("reward")),
            "Positions": positions_text(c.get("position_range")),
            "Bande morte": _nan(c.get("deadband")),
            "Pénalité": _nan(c.get("trade_penalty")),
            "Seed": _nan(c.get("seed")),
            "Pas d'entraînement": _nan(c.get("timesteps")),
            "Lancé le": started,
            "Buy & hold": m["bh"],
            "Notes": rec["notes"],
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["Lancé le"] = pd.to_datetime(df["Lancé le"], errors="coerce")
    return df


def groups_table(groups: list[dict], excluded: Iterable[str] = ()) -> pd.DataFrame:
    """Tableau des groupes de seeds, du meilleur au moins bon (moyenne)."""
    rows = []
    for g in groups:
        s = group_stats(g, excluded)
        mean_txt = F.num(s["mean"]) if s["n"] else "—"
        if s["n"] > 1:
            mean_txt += f" ± {F.num(s['std'])}"
        rows.append({
            "Groupe": s["label"],
            "Runs": s["n"],
            "Moyenne ± écart-type": mean_txt,
            "Moyenne": s["mean"],
            "Écart-type": s["std"],
            "Min": s["min"],
            "Max": s["max"],
            "Battent le B&H": s["n_beats"],
            "Écart moyen vs B&H (%)": s["gap_pct"],
            "Buy & hold": s["bh"],
            "Seeds": ", ".join(setting_text("seed", x) for x in s["seeds"]),
            "Noms des runs": ", ".join(s["runs"]),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Moyenne", ascending=False, na_position="last", kind="stable").reset_index(drop=True)
    return df


def dataset_detail_table(records: list[dict], excluded: Iterable[str] = (),
                         group_of: dict[str, str] | None = None) -> pd.DataFrame:
    """Détail par dataset (format long : une ligne = un run × un dataset). Les datasets exclus
    sont gardés, marqués « non » dans la colonne « Inclus dans les moyennes »."""
    excluded = set(excluded)
    rows = []
    for rec in records:
        for r in dataset_rows(rec):
            gap = 100 * (r["value"] / r["bh"] - 1) if r["bh"] and not math.isnan(r["bh"]) else float("nan")
            rows.append({
                "Run": rec["name"],
                "Groupe": (group_of or {}).get(rec["name"], ""),
                "Dataset": F.dataset_label(r["dataset"]),
                "Fichier": r["dataset"],
                "Valeur finale agent": r["value"],
                "Buy & hold": r["bh"],
                "Écart vs B&H (%)": gap,
                "Bat le B&H": "oui" if r["value"] > r["bh"] else "non",
                "Rendement du marché (%)": r["market_pct"],
                "Position moyenne (%)": 100 * r["mean_position"],
                "Heures tradées (%)": r["trades_pct"],
                "Faillite": "oui" if r["bankrupt"] else "non",
                "Inclus dans les moyennes": "non" if r["dataset"] in excluded else "oui",
            })
    return pd.DataFrame(rows)


def gap_matrix(records: list[dict], excluded: Iterable[str] = ()) -> pd.DataFrame:
    """Écart à buy & hold en % : une ligne par dataset (non exclu), une colonne par run."""
    excluded = set(excluded)
    data: dict[str, dict[str, float]] = {}
    for rec in records:
        col = {}
        for r in dataset_rows(rec):
            if r["dataset"] in excluded:
                continue
            col[r["dataset"]] = (100 * (r["value"] / r["bh"] - 1)
                                 if r["bh"] and not math.isnan(r["bh"]) else float("nan"))
        if col:
            data[rec["name"]] = col
    df = pd.DataFrame(data)
    return df.sort_index() if not df.empty else df


def differences_table(records: list[dict]) -> pd.DataFrame:
    """Seuls réglages qui varient entre les runs : une ligne par réglage, une colonne par run."""
    if len(records) < 2:
        return pd.DataFrame()
    cfgs = {r["name"]: r["config"] for r in records}
    keys = _ordered_keys(k for c in cfgs.values() for k in c if k not in DIFF_IGNORED)
    rows = {}
    for k in keys:
        vals = [c.get(k) for c in cfgs.values()]
        if len({_canon(v) for v in vals}) > 1:
            rows[setting_label(k)] = {name: setting_text(k, c.get(k)) for name, c in cfgs.items()}
    # Pas réellement faits : la config garde la cible, un run arrêté avant la fin diffère quand même
    stops = {r["name"]: stopped_at(r) for r in records}
    if len({_canon(s) for s in stops.values()}) > 1:
        rows["Fin de l'entraînement"] = {n: stopped_text(s) or "allé au bout" for n, s in stops.items()}
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "Réglage"
    return df[list(cfgs)]


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV au format Excel français : séparateur « ; », virgule décimale, UTF-8 avec BOM."""
    return df.to_csv(index=False, sep=";", decimal=",", date_format="%d/%m/%Y %H:%M").encode("utf-8-sig")
