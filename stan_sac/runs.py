"""Gestion des runs, utilisée par l'app Streamlit (import léger : pas de torch / SB3).

Un run = un dossier runs/<run_name>/ (voir stan_sac/train.py pour la liste des fichiers).

    from stan_sac.config import TrainConfig
    from stan_sac import runs
    run_dir = runs.create_run(TrainConfig(timesteps=50_000))
    runs.launch(run_dir)             # lance l'entraînement en arrière-plan
    runs.list_runs()                 # tous les runs, du plus récent au plus ancien
    st = runs.read_status(run_dir)   # status.json (+ "alive", "effective_state")
    runs.request_stop(run_dir)       # arrêt propre (évaluation finale quand même)
"""

from __future__ import annotations

import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import psutil

from .config import REPO_ROOT, RUNS_DIR, TrainConfig
from .io_utils import atomic_write_json, now_iso, parse_iso, read_json, read_jsonl, seconds_since  # noqa: F401

ACTIVE_STATES = ("starting", "baseline", "training", "evaluating", "final_eval")
TERMINAL_STATES = ("finished", "stopped", "error")
HEARTBEAT_TIMEOUT = 30.0  # s sans heartbeat -> process considéré mort

STATE_LABELS = {
    "created": "Créé (pas lancé)",
    "starting": "Démarrage",
    "baseline": "Calcul du buy & hold",
    "training": "Entraînement",
    "evaluating": "Évaluation intermédiaire",
    "final_eval": "Évaluation finale",
    "finished": "Terminé",
    "stopped": "Arrêté",
    "error": "Erreur",
    "crashed": "Planté (process mort)",
}


def python_executable() -> str:
    """Python du projet (.venv) s'il existe, sinon celui qui exécute l'app."""
    candidates = [REPO_ROOT / ".venv" / "Scripts" / "python.exe", REPO_ROOT / ".venv" / "bin" / "python"]
    for c in candidates:
        if c.exists():
            return str(c)
    return sys.executable


PY = python_executable()
_PROCS: dict[int, subprocess.Popen] = {}  # garde une référence aux process lancés


def run_path(run_dir_or_name) -> Path:
    """Accepte un nom de run ("stan_sac_1204_163000"), un chemin relatif ("runs/...")
    ou absolu ; renvoie le chemin absolu du dossier."""
    p = Path(run_dir_or_name)
    if p.is_absolute():
        return p
    if len(p.parts) == 1:
        return RUNS_DIR / p
    return REPO_ROOT / p


def run_file(run_dir, name: str) -> Path:
    """Chemin d'un fichier du run, ex. run_file(run_dir, "metrics.jsonl")."""
    return run_path(run_dir) / name


# ---------------------------------------------------------------------------
# Créer / lancer / arrêter
# ---------------------------------------------------------------------------
def create_run(cfg: TrainConfig) -> str:
    """Crée runs/<run_name>/config.json. Lève ValueError si la config est invalide,
    FileExistsError si un run du même nom existe déjà. Renvoie le dossier (str absolu)."""
    errors = cfg.validate()
    if errors:
        raise ValueError("\n".join(errors))
    run_dir = RUNS_DIR / cfg.run_name
    if run_dir.exists():
        raise FileExistsError(f"Un run nommé « {cfg.run_name} » existe déjà : choisis un autre nom.")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=False, exist_ok=False)
    try:
        cfg.save(run_dir / "config.json")
    except BaseException:
        shutil.rmtree(run_dir, ignore_errors=True)  # jamais de dossier orphelin qui bloque le nom
        raise
    return str(run_dir)


def launch(run_dir) -> int:
    """Lance `python -m stan_sac.train --run-dir <run_dir>` en arrière-plan, détaché de
    Streamlit (survit à un refresh / à la fermeture de l'onglet). stdout + stderr ->
    run_dir/train.log. Renvoie le pid du process lancé."""
    run_dir = run_path(run_dir)
    if not (run_dir / "config.json").exists():
        raise FileNotFoundError(f"config.json introuvable dans {run_dir}")
    if (run_dir / "status.json").exists():
        raise RuntimeError(f"Le run « {run_dir.name} » a déjà été lancé (status.json existe).")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [PY, "-m", "stan_sac.train", "--run-dir", str(run_dir)]
    log = open(run_dir / "train.log", "ab")
    try:
        kwargs = dict(cwd=str(REPO_ROOT), stdout=log, stderr=subprocess.STDOUT,
                      stdin=subprocess.DEVNULL, env=env, close_fds=True)
        if os.name == "nt":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            try:
                # Sort du "job" Windows du parent si possible (sinon fermer le terminal
                # qui a lancé Streamlit pourrait tuer l'entraînement).
                proc = subprocess.Popen(cmd, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, **kwargs)
            except OSError:
                proc = subprocess.Popen(cmd, creationflags=flags, **kwargs)
        else:
            proc = subprocess.Popen(cmd, start_new_session=True, **kwargs)
    finally:
        log.close()
    _PROCS[proc.pid] = proc

    # Statut provisoire en attendant que le process écrive le sien (il l'écrase
    # dans la seconde qui suit, avec son propre pid). Le process est déjà lancé : un échec
    # ici ne doit pas faire croire à l'appelant que le lancement a échoué.
    try:
        _write_provisional_status(run_dir, proc.pid)
    except Exception as e:  # noqa: BLE001
        print(f"[launch] statut provisoire non écrit : {e}", file=sys.stderr)
    return proc.pid


def _write_provisional_status(run_dir: Path, pid: int) -> None:
    if not (run_dir / "status.json").exists():
        cfg = read_json(run_dir / "config.json") or {}
        atomic_write_json(run_dir / "status.json", {
            "state": "starting", "pid": pid, "step": 0,
            "timesteps": int(cfg.get("timesteps") or 0), "fps": 0.0, "eta_seconds": None,
            "started_at": now_iso(), "updated_at": now_iso(), "episodes": 0,
            "last_eval_score": None, "best_eval_score": None, "buy_and_hold": None,
            "final_score": None, "message": "Lancement du process…", "error": None,
            "traceback": None, "wandb_url": None, "warnings": [], "eval_progress": None,
            "stop_requested": False, "finished_at": None,
        })


def request_stop(run_dir) -> Path:
    """Demande l'arrêt propre du run (crée run_dir/STOP)."""
    p = run_path(run_dir) / "STOP"
    p.write_text(now_iso(), encoding="utf-8")
    return p


def stop_requested(run_dir) -> bool:
    return (run_path(run_dir) / "STOP").exists()


def delete_run(run_dir) -> None:
    """Supprime le dossier d'un run (refuse si le process tourne encore)."""
    run_dir = run_path(run_dir).resolve()
    if run_dir.parent != RUNS_DIR.resolve() or run_dir.name.startswith("_"):
        raise ValueError(f"{run_dir} n'est pas un dossier de run.")
    status = read_json(run_dir / "status.json")
    if is_alive(status) or process_exists(status):
        raise RuntimeError("Le run tourne encore : arrête-le d'abord.")
    shutil.rmtree(run_dir)


# ---------------------------------------------------------------------------
# Lire l'état
# ---------------------------------------------------------------------------
def is_alive(status) -> bool:
    """Process vivant : pid existant ET heartbeat (updated_at) de moins de 30 s.
    Toujours False pour un run terminé (finished / stopped / error)."""
    if not isinstance(status, dict):
        return False
    if status.get("state") in TERMINAL_STATES:
        return False
    pid = status.get("pid")
    if not pid:
        return False
    try:
        exists = psutil.pid_exists(int(pid))
    except Exception:
        exists = False
    age = seconds_since(status.get("updated_at"))
    return bool(exists and age is not None and age < HEARTBEAT_TIMEOUT)


def process_exists(status) -> bool:
    """True si le process du run (status["pid"]) existe encore, même s'il ne bat plus
    (PC en veille, process suspendu ou très ralenti). Protège contre la réutilisation du
    pid par un autre programme : le process doit avoir été créé avant le début du run.
    Toujours False pour un run terminé (finished / stopped / error)."""
    if not isinstance(status, dict) or status.get("state") in TERMINAL_STATES:
        return False
    try:
        proc = psutil.Process(int(status.get("pid")))
        if not proc.is_running():
            return False
        if os.name != "nt":
            try:
                if proc.status() == psutil.STATUS_ZOMBIE:
                    return False
            except psutil.Error:
                pass
        started = parse_iso(status.get("started_at"))
        return started is None or proc.create_time() <= started.timestamp() + 5
    except Exception:
        return False


def effective_state(status) -> str:
    """État à afficher : "created" si pas de status, "crashed" si le run devrait
    tourner mais que le process est mort (ou ne donne plus signe de vie).
    (L'app distingue en plus « figé » de « mort » avec process_exists.)"""
    if not isinstance(status, dict):
        return "created"
    state = status.get("state") or "created"
    if state in ACTIVE_STATES and not is_alive(status):
        return "crashed"
    return state


def read_status(run_dir) -> dict | None:
    """Contenu de status.json (None s'il n'existe pas encore), avec en plus :
    "alive" (bool) et "effective_state" (state, ou "crashed" si le process est mort)."""
    st = read_json(run_path(run_dir) / "status.json")
    if not isinstance(st, dict):
        return None
    st["alive"] = is_alive(st)
    st["effective_state"] = effective_state(st)
    return st


def read_config(run_dir) -> TrainConfig | None:
    d = read_json(run_path(run_dir) / "config.json")
    return TrainConfig.from_dict(d) if isinstance(d, dict) else None


def tail_log(run_dir, n_lines: int = 200) -> str:
    """Dernières lignes de train.log."""
    p = run_path(run_dir) / "train.log"
    try:
        with open(p, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 200_000))
            data = f.read()
    except OSError:
        return ""
    lines = data.decode("utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n_lines:])


def _sort_key(info: dict) -> float:
    d = parse_iso(info.get("started_at"))
    return d.timestamp() if d else 0.0


def list_runs() -> list[dict]:
    """Tous les runs (dossiers de runs/ sauf ceux qui commencent par '_' ou '.'),
    du plus récent au plus ancien. Chaque dict : name, dir, state (état effectif :
    "created", ..., "crashed"), started_at, step, timesteps, score (score final, sinon
    meilleure éval intermédiaire, sinon None), + raw_state, alive, updated_at,
    final_score, best_eval_score, last_eval_score, buy_and_hold, fps, eta_seconds,
    episodes, message, notes."""
    if not RUNS_DIR.exists():
        return []
    out = []
    for d in RUNS_DIR.iterdir():
        if not d.is_dir() or d.name.startswith(("_", ".")):
            continue
        cfg = read_json(d / "config.json")
        st = read_json(d / "status.json")
        if not isinstance(cfg, dict) and not isinstance(st, dict):
            continue
        cfg = cfg if isinstance(cfg, dict) else {}
        st = st if isinstance(st, dict) else {}
        started_at = st.get("started_at")
        if not started_at:
            try:
                from datetime import datetime
                started_at = datetime.fromtimestamp((d / "config.json").stat().st_mtime).astimezone() \
                    .isoformat(timespec="seconds")
            except OSError:
                started_at = None
        final_score = st.get("final_score")
        best = st.get("best_eval_score")
        out.append({
            "name": d.name,
            "dir": str(d),
            "state": effective_state(st or None),
            "started_at": started_at,
            "step": st.get("step", 0),
            "timesteps": st.get("timesteps") or cfg.get("timesteps"),
            "score": final_score if final_score is not None else best,
            "raw_state": st.get("state"),
            "alive": is_alive(st or None),
            "updated_at": st.get("updated_at"),
            "final_score": final_score,
            "best_eval_score": best,
            "last_eval_score": st.get("last_eval_score"),
            "buy_and_hold": st.get("buy_and_hold"),
            "fps": st.get("fps"),
            "eta_seconds": st.get("eta_seconds"),
            "episodes": st.get("episodes"),
            "message": st.get("message"),
            "notes": cfg.get("notes", ""),
        })
    out.sort(key=_sort_key, reverse=True)
    return out


def read_run(run_dir) -> dict:
    """Tout le contenu d'un run en une fois (pour l'app)."""
    d = run_path(run_dir)
    return {
        "dir": str(d),
        "name": d.name,
        "config": read_json(d / "config.json"),
        "status": read_status(d),
        "metrics": read_jsonl(d / "metrics.jsonl"),
        "episodes": read_jsonl(d / "episodes.jsonl"),
        "evals": read_jsonl(d / "evals.jsonl"),
        "last_episode": read_json(d / "last_episode.json"),
        "final_eval": read_json(d / "final_eval.json"),
        "has_model": (d / "model.zip").exists(),
        "has_model_best": (d / "model_best.zip").exists(),
        "stop_requested": (d / "STOP").exists(),
    }


def typical_eval_seconds(data_glob: str = "data/*.pkl", default: float = 180.0,
                         last_n: int = 20) -> tuple[float, int]:
    """Durée typique d'une évaluation complète (tous les datasets de `data_glob`) :
    médiane des `duration_s` des evals.jsonl des runs existants qui utilisent les mêmes
    datasets (les `last_n` dernières de chaque run). Renvoie (secondes, nb de mesures),
    ou (default, 0) s'il n'y a encore aucune mesure."""
    durations: list[float] = []
    if RUNS_DIR.exists():
        for path in RUNS_DIR.glob("*/evals.jsonl"):
            if path.parent.name.startswith(("_", ".")):
                continue
            cfg = read_json(path.parent / "config.json")
            if not isinstance(cfg, dict) or cfg.get("data_glob", "data/*.pkl") != data_glob:
                continue
            for row in read_jsonl(path)[-last_n:]:
                v = row.get("duration_s") if isinstance(row, dict) else None
                if isinstance(v, (int, float)) and v > 0:
                    durations.append(float(v))
    if not durations:
        return float(default), 0
    return float(statistics.median(durations)), len(durations)
