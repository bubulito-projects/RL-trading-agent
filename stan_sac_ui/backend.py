"""Accès aux runs pour l'app Streamlit : fine couche au-dessus de ``stan_sac.runs``.

``stan_sac.runs``, ``stan_sac.config`` et ``stan_sac.io_utils`` sont légers (ni torch, ni
SB3, ni gym_trading_env) : l'app les importe directement. Ce module n'ajoute que ce qui
est propre à l'interface (libellés et couleurs des états, état « Arrêt demandé »,
résumé des runs pour les listes déroulantes, buy & hold par dataset lu dans le cache,
renommage / corbeille, rappel « nom automatique »).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from stan_sac import runs as R
from stan_sac.config import CACHE_DIR, REPO_ROOT, RUN_NAME_RE, RUN_NAME_RULES, RUNS_DIR, TrainConfig  # noqa: F401
from stan_sac.io_utils import parse_iso, seconds_since  # noqa: F401  (utilisés par les pages)

ROOT = REPO_ROOT
BH_CACHE = CACHE_DIR / "buy_and_hold.json"   # écrit par stan_sac.evaluation.buy_and_hold

BUY_AND_HOLD_REF = 3327.52      # score du buy & hold sur les 9 datasets (référence du projet)
INITIAL_VALUE = 1000.0
HEARTBEAT_TIMEOUT = R.HEARTBEAT_TIMEOUT

# États écrits par train.py dans status.json pendant que le processus tourne
FILE_ACTIVE_STATES = set(R.ACTIVE_STATES)
# États où un fichier STOP est encore pris en compte par train.py (plus après model.learn)
STOPPABLE_FILE_STATES = ("starting", "baseline", "training", "evaluating")
# États « vivants » côté app : + "stopping" (STOP pris en compte, le run finit proprement)
# et "stalled" (plus de heartbeat depuis 30 s mais le processus existe encore : PC en veille,
# processus suspendu...). On continue alors à rafraîchir la page : elle repart toute seule.
ACTIVE_STATES = FILE_ACTIVE_STATES | {"stopping", "stalled"}

# état -> (libellé, couleur de badge, icône)
STATE_INFO: dict[str, tuple[str, str, str]] = {
    "starting": ("Démarrage…", "blue", ":material/hourglass_top:"),
    "baseline": ("Calcul du buy & hold…", "blue", ":material/calculate:"),
    "training": ("En cours", "blue", ":material/play_circle:"),
    "evaluating": ("Évaluation…", "violet", ":material/fact_check:"),
    "final_eval": ("Évaluation finale…", "violet", ":material/fact_check:"),
    "stopping": ("Arrêt demandé…", "orange", ":material/pause_circle:"),
    "stalled": ("Ne répond plus…", "orange", ":material/hourglass_disabled:"),
    "finished": ("Terminé", "green", ":material/check_circle:"),
    "stopped": ("Arrêté", "orange", ":material/stop_circle:"),
    "error": ("Erreur", "red", ":material/error:"),
    "crashed": ("Planté", "red", ":material/heart_broken:"),
    "created": ("Pas lancé", "gray", ":material/draft:"),
    "unknown": ("Inconnu", "gray", ":material/help:"),
}


# --------------------------------------------------------------------------- lecture / écriture
def read_json(path) -> Any:
    return R.read_json(path)


def read_jsonl(path) -> list[dict]:
    return [r for r in R.read_jsonl(path) if isinstance(r, dict)]


def read_status(run_dir) -> dict | None:
    return R.read_status(run_dir)


def is_alive(status: dict | None) -> bool:
    return R.is_alive(status)


def request_stop(run_dir) -> None:
    R.request_stop(run_dir)


def create_run(cfg: TrainConfig) -> Path:
    return Path(R.create_run(cfg))


def launch(run_dir) -> int:
    return int(R.launch(run_dir))


# --------------------------------------------------------------------------- helpers UI
def run_dir_for(name: str) -> Path:
    return RUNS_DIR / name


def effective_state(status: dict | None, run_dir) -> str:
    """État affiché : celui de stan_sac.runs.effective_state ("created" sans status.json,
    "crashed" si le processus a disparu), avec en plus :
    - "stalled" : plus de heartbeat depuis 30 s mais le processus existe encore ;
    - "stopping" : arrêt demandé ET encore pris en compte (un STOP posé pendant
      l'évaluation finale est ignoré par train.py : on n'affiche pas « Arrêt demandé »)."""
    state = R.effective_state(status)
    if state == "crashed" and R.process_exists(status):
        return "stalled"
    if state in FILE_ACTIVE_STATES and R.stop_requested(run_dir):
        if state != "final_eval" or (status or {}).get("stop_requested"):
            return "stopping"
    return state if state in STATE_INFO else "unknown"


def can_stop(state: str, status: dict | None, run_dir) -> bool:
    """True si le bouton « Arrêter » a un effet : train.py lit encore le fichier STOP
    (pas pendant l'évaluation finale) et aucun arrêt n'a déjà été demandé."""
    if state in STOPPABLE_FILE_STATES:
        return True
    return (state == "stalled" and (status or {}).get("state") in STOPPABLE_FILE_STATES
            and not R.stop_requested(run_dir))


def discard_unlaunched(run_dir) -> None:
    """Supprime le dossier d'un run créé mais dont le lancement a échoué (aucun
    status.json : aucun processus n'écrit dedans), pour ne pas bloquer son nom."""
    d = Path(run_dir)
    if d.parent.resolve() != RUNS_DIR.resolve() or (d / "status.json").exists():
        return
    import shutil
    shutil.rmtree(d, ignore_errors=True)


def is_active(state: str) -> bool:
    return state in ACTIVE_STATES


def run_summaries() -> list[dict]:
    """Runs (du plus récent au plus ancien, ordre de stan_sac.runs.list_runs) avec leur
    status.json complet et leur état affiché."""
    out = []
    for r in R.list_runs():
        run_dir = Path(r["dir"])
        status = R.read_status(run_dir)
        out.append({
            "name": r["name"],
            "dir": run_dir,
            "status": status,
            "state": effective_state(status, run_dir),
            "step": r.get("step"),
            "timesteps": r.get("timesteps"),
            "score": r.get("final_score"),
            "started_at": r.get("started_at"),
            "holdout": r.get("holdout") or 0.0,  # > 0 : le score est celui de la partie test
        })
    return out


def run_exists(name: str) -> bool:
    return (RUNS_DIR / name).exists()


def config_defaults() -> dict:
    return TrainConfig().to_dict()


def load_run_config(run_dir) -> dict:
    d = R.read_json(Path(run_dir) / "config.json")
    return d if isinstance(d, dict) else {}


def validate_config(cfg: TrainConfig) -> list[str]:
    return list(cfg.validate())


def holdout_of(cfg: dict | None) -> float:
    """Part de chaque dataset gardée pour le test (0.0 = pas de test hors échantillon)."""
    try:
        h = float((cfg or {}).get("holdout") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return h if 0 < h < 1 else 0.0


def test_start(cfg: dict | None):
    """Date de début de la période test d'un run avec test (pandas.Timestamp), None sinon ou si
    les données sont illisibles. Calculée depuis les données (mise en cache, voir stan_sac/holdout.py)."""
    if holdout_of(cfg) <= 0:
        return None
    try:
        return TrainConfig.from_dict(cfg).test_start()
    except Exception:  # noqa: BLE001  (données absentes ou illisibles : l'app ne doit pas planter)
        return None


def holdout_preview(cfg: dict | None) -> dict | None:
    """Pour la page de lancement : date de coupe et part de test de chaque dataset
    ({"start": Timestamp, "shares": {dataset: part de test}, "hours": {dataset: heures de test}})."""
    if holdout_of(cfg) <= 0:
        return None
    try:
        from stan_sac.holdout import part_sizes
        c = TrainConfig.from_dict(cfg)
        sizes = part_sizes(c.datasets(), c.holdout)
        total = sum(v["full"] for v in sizes.values())
        return {"start": c.test_start(), "shares": {k: v["test_share"] for k, v in sizes.items()},
                "hours": {k: v["test"] for k, v in sizes.items()},
                "test_weight": sum(v["test"] for v in sizes.values()) / total if total else 0.0}
    except Exception:  # noqa: BLE001
        return None


def eval_part_of(cfg: dict | None) -> str:
    """Données des évaluations intermédiaires : "full", ou "train" pour un run avec test."""
    return "train" if holdout_of(cfg) > 0 else "full"


def _bh_entry(cfg: dict, part: str = "full") -> dict | None:
    """Entrée du cache buy & hold pour cette config et cette partie (même clé que
    stan_sac.evaluation._bh_key, recopiée ici pour ne pas importer gym_trading_env)."""
    cache = R.read_json(BH_CACHE)
    if not isinstance(cache, dict):
        return None
    holdout = holdout_of(cfg)
    if part == "train" and holdout <= 0:
        part = "full"
    if part == "test" and holdout <= 0:
        return None
    try:
        key = {
            "data_glob": cfg.get("data_glob", "data/*.pkl"),
            "position_range": [float(x) for x in cfg.get("position_range", (0.0, 1.0))],
            "deadband": float(cfg.get("deadband", 0.1)),
        }
    except (TypeError, ValueError):
        return None
    if part != "full":
        start = test_start(cfg)
        if start is None:
            return None
        key.update(holdout=holdout, part=part, test_start=start.strftime("%Y-%m-%dT%H:%M:%S"))
    entry = cache.get(json.dumps(key, sort_keys=True))
    return entry if isinstance(entry, dict) and entry.get("rows") else None


def bh_cached(cfg: dict) -> bool:
    """True si le(s) buy & hold dont ce run a besoin sont déjà en cache (pas de calcul au
    lancement) : tout l'historique, ou parties entraînement et test pour un run avec test."""
    if holdout_of(cfg) > 0:
        return _bh_entry(cfg, "train") is not None and _bh_entry(cfg, "test") is not None
    return _bh_entry(cfg) is not None


def bh_per_dataset(cfg: dict, part: str = "full") -> dict[str, float]:
    """Buy & hold par dataset depuis le cache de stan_sac (vide si absent)."""
    entry = _bh_entry(cfg, part)
    out = {}
    for row in (entry or {}).get("rows") or []:
        try:
            out[str(row["dataset"])] = float(row["portfolio_valuation"])
        except (KeyError, TypeError, ValueError):
            continue
    return out


def tail_text(path: Path, max_lines: int = 80, max_bytes: int = 64_000) -> str:
    """Dernières lignes d'un fichier texte (vide si absent)."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            data = f.read()
    except OSError:
        return ""
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(text.split("\n")[-max_lines:]).strip("\n")



AUTO_NAME_RE = re.compile(r"^(?:stan_sac|test)_\d{4}_\d{6}$")  # noms générés : stan_sac_MMJJ_HHMMSS
TRASH_DIR = R.TRASH_DIR


def is_auto_name(name: str) -> bool:
    """True pour un nom de run automatique (stan_sac_1205_143000, test_1205_143000)."""
    return bool(AUTO_NAME_RE.match(str(name or "").strip()))


def validate_new_name(name: str, current: str | None = None) -> str | None:
    """Message d'erreur (FR) pour un nouveau nom de run, None s'il est accepté."""
    return R.validate_new_name(name, current)


def rename_run(run_dir, new_name: str | None = None, notes: str | None = None,
               sync_wandb: bool = True) -> dict:
    """Renomme le run et/ou change sa note (voir stan_sac.runs.rename_run pour le dict renvoyé)."""
    return R.rename_run(run_dir, new_name, notes, sync_wandb=sync_wandb)


def trash_run(run_dir) -> dict:
    """Déplace le run dans runs/_corbeille/ (voir stan_sac.runs.trash_run)."""
    return R.trash_run(run_dir)


def run_is_busy(status: dict | None) -> bool:
    """True si un processus utilise encore le dossier du run (renommage / corbeille refusés),
    y compris un run « Erreur » / « Terminé » dont le processus n'est pas encore fermé."""
    return R.run_is_busy(status)


def process_closing(status: dict | None) -> bool:
    """True si le run est terminé (ou en erreur) mais que son processus n'est pas encore fermé."""
    return R.process_closing(status)


def typical_eval_seconds(data_glob: str, default: float) -> tuple[float, int]:
    """Durée typique d'une évaluation complète mesurée sur les runs existants (voir
    stan_sac.runs.typical_eval_seconds) : (secondes, nb de mesures), (default, 0) sans mesure."""
    return R.typical_eval_seconds(data_glob, default)
