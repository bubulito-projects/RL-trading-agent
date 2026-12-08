"""Gestion des runs, utilisée par l'app Streamlit (import léger : pas de torch / SB3).

Un run = un dossier runs/<run_name>/ (voir stan_sac/train.py pour la liste des fichiers).

    from stan_sac.config import TrainConfig
    from stan_sac import runs
    run_dir = runs.create_run(TrainConfig(timesteps=50_000))
    runs.launch(run_dir)             # lance l'entraînement en arrière-plan
    runs.list_runs()                 # tous les runs, du plus récent au plus ancien
    st = runs.read_status(run_dir)   # status.json (+ "alive", "effective_state")
    runs.request_stop(run_dir)       # arrêt propre (évaluation finale quand même)
    runs.rename_run(run_dir, "stan_sac_levier3", notes="levier x3")  # nom + note (+ WandB)
    runs.trash_run(run_dir)          # déplace dans runs/_corbeille/ (réversible)

Dossiers spéciaux de runs/ (ignorés par list_runs, car ils commencent par « _ ») :
runs/_cache/ (buy & hold en cache) et runs/_corbeille/ (runs mis à la corbeille).
"""

from __future__ import annotations

import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import psutil

from .config import CACHE_DIR, REPO_ROOT, RUN_NAME_RE, RUN_NAME_RULES, RUNS_DIR, TrainConfig  # noqa: F401
from .io_utils import atomic_write_json, now_iso, parse_iso, read_json, read_jsonl, seconds_since  # noqa: F401

ACTIVE_STATES = ("starting", "baseline", "training", "evaluating", "final_eval")
TERMINAL_STATES = ("finished", "stopped", "error")
HEARTBEAT_TIMEOUT = 30.0  # s sans heartbeat -> process considéré mort
TRASH_DIR = RUNS_DIR / "_corbeille"
# Renommage / déplacement d'un dossier de run : sous Windows, os.rename échoue (PermissionError)
# tant qu'un fichier du dossier est ouvert (l'app qui lit status.json, OneDrive, un éditeur...).
RENAME_RETRIES = 10
RENAME_DELAY = 0.5  # s entre deux essais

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
    if run_is_busy(status):  # y compris un run « terminé » dont le process n'est pas encore fermé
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
    Toujours False pour un run terminé (finished / stopped / error) : voir process_running pour
    savoir si le process d'un run terminé n'est pas encore fermé."""
    if not isinstance(status, dict) or status.get("state") in TERMINAL_STATES:
        return False
    return process_running(status)


def process_running(status) -> bool:
    """Comme process_exists, mais QUEL QUE SOIT l'état écrit dans status.json. Après une erreur,
    train.py écrit « error » puis ferme WandB (plusieurs secondes) en continuant à réécrire
    status.json ; un run « terminé » peut donc encore avoir son process (et son dossier) en
    service. Même protection contre la réutilisation du pid que process_exists."""
    if not isinstance(status, dict):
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
        if started is None:  # sans date de début, pas de protection contre un pid réutilisé :
            return status.get("state") not in TERMINAL_STATES  # un run terminé est alors supposé fermé
        return proc.create_time() <= started.timestamp() + 5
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


def is_run_folder(d: Path) -> bool:
    """True pour un dossier de run ; False pour les dossiers spéciaux (runs/_cache,
    runs/_corbeille, tout ce qui commence par « _ » ou « . ») et les fichiers."""
    return d.is_dir() and not d.name.startswith(("_", "."))


def list_runs() -> list[dict]:
    """Tous les runs (dossiers de runs/ sauf ceux qui commencent par '_' ou '.', donc ni
    runs/_cache ni runs/_corbeille), du plus récent au plus ancien.
    Chaque dict : name, dir, state (état effectif :
    "created", ..., "crashed"), started_at, step, timesteps, score (score final, sinon
    meilleure éval intermédiaire, sinon None), + raw_state, alive, updated_at,
    final_score, best_eval_score, last_eval_score, buy_and_hold, fps, eta_seconds,
    episodes, message, notes."""
    if not RUNS_DIR.exists():
        return []
    out = []
    for d in RUNS_DIR.iterdir():
        if not is_run_folder(d):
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
            "holdout": _holdout(cfg),  # > 0 : score final = score sur la partie test
        })
    out.sort(key=_sort_key, reverse=True)
    return out


def _holdout(cfg) -> float:
    """Part gardée pour le test d'après une config (0.0 si absente ou illisible)."""
    try:
        h = float((cfg or {}).get("holdout") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return h if 0 < h < 1 else 0.0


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
    """Durée typique d'une évaluation complète (tous les datasets de `data_glob`, sur tout
    l'historique) : médiane des `duration_s` des evals.jsonl des runs existants qui utilisent
    les mêmes datasets (les `last_n` dernières de chaque run). Une évaluation faite sur la
    seule partie entraînement d'un run avec test (holdout) est ramenée à tout l'historique
    (`duration_full_s`, écrit par train.py). Renvoie (secondes, nb de mesures), ou (default, 0)
    s'il n'y a encore aucune mesure."""
    durations: list[float] = []
    if RUNS_DIR.exists():
        for path in RUNS_DIR.glob("*/evals.jsonl"):
            if path.parent.name.startswith(("_", ".")):
                continue
            cfg = read_json(path.parent / "config.json")
            if not isinstance(cfg, dict) or cfg.get("data_glob", "data/*.pkl") != data_glob:
                continue
            holdout = _holdout(cfg)
            for row in read_jsonl(path)[-last_n:]:
                if not isinstance(row, dict):
                    continue
                v = row.get("duration_full_s")
                if not isinstance(v, (int, float)):
                    v = row.get("duration_s")
                    if row.get("part") == "train" and holdout > 0:
                        continue  # partie entraînement sans durée ramenée : on ne sait pas la convertir
                if isinstance(v, (int, float)) and v > 0:
                    durations.append(float(v))
    if not durations:
        return float(default), 0
    return float(statistics.median(durations)), len(durations)


# ---------------------------------------------------------------------------
# Renommer / annoter / mettre à la corbeille
# ---------------------------------------------------------------------------
def run_is_busy(status) -> bool:
    """True si un processus d'entraînement utilise encore le dossier du run : état actif
    avec heartbeat frais, ou processus encore présent même s'il ne bat plus (PC en veille,
    processus suspendu), ou état terminé (« error », « finished »...) mais processus pas encore
    fermé (il peut encore réécrire status.json, ce qui recréerait l'ancien dossier après un
    renommage). Un tel run ne peut être ni renommé ni mis à la corbeille."""
    if not isinstance(status, dict):
        return False
    return effective_state(status) in ACTIVE_STATES or process_running(status)


def process_closing(status) -> bool:
    """True si le run est terminé dans status.json (finished / stopped / error) mais que son
    processus n'est pas encore fermé (cas particulier de run_is_busy)."""
    return (isinstance(status, dict) and status.get("state") in TERMINAL_STATES
            and process_running(status))


def closing_message(status, action: str) -> str:
    """Message FR pour process_closing : `action` = « changer son nom et sa note »…"""
    pid = status.get("pid") if isinstance(status, dict) else None
    return (f"Le processus d'entraînement de ce run (pid {pid}) n'est pas encore fermé : il termine "
            f"l'envoi à WandB ou l'écriture de ses fichiers. Impossible de {action} pour l'instant : "
            "réessaie dans quelques secondes (bouton Actualiser). S'il reste bloqué, ferme ce processus "
            "python dans le Gestionnaire des tâches.")


def _name_taken(name: str) -> bool:
    """Un dossier de runs/ porte déjà ce nom (sans tenir compte des majuscules : sous
    Windows, « Run_A » et « run_a » sont le même dossier)."""
    if not RUNS_DIR.exists():
        return False
    low = name.lower()
    return any(d.name.lower() == low for d in RUNS_DIR.iterdir())


def validate_new_name(name, current: str | None = None) -> str | None:
    """Vérifie un nouveau nom de run. Renvoie un message d'erreur en français, ou None si le
    nom est accepté. `current` = nom actuel du run (le garder tel quel est permis, de même
    que changer seulement les majuscules)."""
    name = "" if name is None else str(name).strip()
    if not name:
        return "Le nom du run ne peut pas être vide."
    if current is not None and name == current:
        return None
    if not RUN_NAME_RE.match(name):
        return f"Nom invalide : {RUN_NAME_RULES}."
    if current is not None and name.lower() == str(current).lower():
        return None  # seulement les majuscules changent : même dossier
    if _name_taken(name):
        return f"Un run nommé « {name} » existe déjà : choisis un autre nom."
    return None


def _check_run_folder(path: Path) -> str | None:
    """Message d'erreur si `path` n'est pas un dossier de run existant de runs/."""
    if path.parent != RUNS_DIR.resolve() or path.name.startswith(("_", ".")):
        return f"« {path} » n'est pas un dossier de run (runs/<nom>/)."
    if not path.is_dir():
        return f"Le run « {path.name} » n'existe plus (dossier introuvable)."
    return None


def _move_dir(src: Path, dst: Path) -> tuple[bool, int, Exception | None]:
    """os.rename(src, dst) avec réessais sur PermissionError (fichier du dossier ouvert par un
    autre programme, sous Windows) : RENAME_RETRIES essais espacés de RENAME_DELAY s.
    Jamais de copie + suppression (pas de dossier à moitié copié). Renvoie
    (réussi, nombre d'essais, dernière erreur)."""
    retries = max(1, int(RENAME_RETRIES))
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            os.rename(src, dst)
            return True, attempt, None
        except PermissionError as e:
            last = e
            if attempt < retries:
                time.sleep(RENAME_DELAY)
        except OSError as e:  # destination déjà prise, disque... : réessayer ne changera rien
            return False, attempt, e
    return False, retries, last


def _move_error(action: str, attempts: int, err: Exception | None) -> str:
    if isinstance(err, PermissionError):
        return (f"Impossible de {action} après {attempts} essais : un fichier du run est ouvert par un "
                "autre programme (explorateur Windows, éditeur, OneDrive, autre onglet de l'app…). "
                f"Ferme-le puis réessaie. (détail : {err})")
    return f"Impossible de {action} : {err}"


def wandb_run_path(wandb_url: str, cfg: dict | None = None) -> str | None:
    """'https://…/<entity>/<project>/runs/<id>' -> '<entity>/<project>/<id>' (chemin attendu
    par wandb.Api().run). Si l'URL n'a pas cette forme, l'id est le dernier segment et
    entity / project viennent de la config du run."""
    try:
        parts = [p for p in urlparse(str(wandb_url)).path.split("/") if p]
    except ValueError:
        return None
    if not parts:
        return None
    if "runs" in parts:
        i = len(parts) - 1 - parts[::-1].index("runs")
        if i >= 2 and i + 1 < len(parts):
            return f"{parts[i - 2]}/{parts[i - 1]}/{parts[i + 1]}"
    cfg = cfg if isinstance(cfg, dict) else {}
    defaults = TrainConfig.__dataclass_fields__
    entity = cfg.get("wandb_entity") or defaults["wandb_entity"].default
    project = cfg.get("wandb_project") or defaults["wandb_project"].default
    return f"{entity}/{project}/{parts[-1]}"


def _wandb_update(run_path_: str, name: str, notes: str | None) -> None:
    """Change le nom (et la note si `notes` n'est pas None) du run dans WandB."""
    import wandb  # import lourd : seulement si on synchronise
    api = wandb.Api(timeout=30)
    run = api.run(run_path_)
    run.name = name
    if notes is not None:
        run.notes = notes
    run.update()


def rename_run(run_dir_or_name, new_name: str | None = None, notes: str | None = None,
               sync_wandb: bool = True) -> dict:
    """Renomme un run et/ou change sa note.

    - `new_name` None (ou identique) : seule la note change ; `notes` None : note inchangée.
    - Refuse si le run tourne encore, si le nom est invalide ou déjà pris.
    - Renomme le dossier runs/<ancien>/ -> runs/<nouveau>/ (avec réessais sous Windows), puis met
      à jour run_name / notes dans config.json (écriture atomique ; si elle échoue, le dossier
      reprend son ancien nom).
    - Si `sync_wandb` et que status.json a un wandb_url : met aussi à jour le nom et la note du
      run dans WandB. Une erreur WandB n'annule PAS le renommage local : elle est renvoyée dans
      "wandb" et "warnings".

    Renvoie un dict : ok (bool), error (message FR si ok est False, sinon None), new_dir (dossier
    du run après l'opération), name, old_name, changed (le nom ou la note a changé),
    wandb ("ok" | "skipped" | "error: …"), warnings (liste de messages FR), attempts (essais de
    renommage du dossier)."""
    src = run_path(run_dir_or_name).resolve()
    res = {"ok": False, "error": None, "new_dir": str(src), "name": src.name, "old_name": src.name,
           "changed": False, "wandb": "skipped", "warnings": [], "attempts": 0}
    err = _check_run_folder(src)
    if err:
        res["error"] = err
        return res
    status = read_json(src / "status.json")
    if run_is_busy(status):
        res["error"] = (closing_message(status, "changer son nom et sa note") if process_closing(status)
                        else "Le run tourne encore : son nom et sa note pourront être changés quand "
                             "l'entraînement sera terminé.")
        return res

    current = src.name
    target = current if new_name is None else str(new_name).strip()
    err = validate_new_name(target, current)
    if err:
        res["error"] = err
        return res

    cfg = read_json(src / "config.json")
    old_notes = str(cfg.get("notes") or "") if isinstance(cfg, dict) else ""
    new_notes = None if notes is None else str(notes).strip()
    name_changed = target != current
    notes_changed = new_notes is not None and new_notes != old_notes

    dst = src
    if name_changed:
        dst = RUNS_DIR.resolve() / target
        ok, attempts, move_err = _move_dir(src, dst)
        res["attempts"] = attempts
        if not ok:
            res["error"] = _move_error("renommer le dossier", attempts, move_err)
            return res

    if name_changed or notes_changed:
        if isinstance(cfg, dict):
            new_cfg = dict(cfg, run_name=target)
            if new_notes is not None:
                new_cfg["notes"] = new_notes
            try:
                atomic_write_json(dst / "config.json", new_cfg, indent=2)
            except Exception as e:  # noqa: BLE001
                msg = f"config.json n'a pas pu être mis à jour ({type(e).__name__}: {e})"
                if name_changed:
                    back, _, _ = _move_dir(dst, src)
                    if back:
                        res["error"] = msg + " : renommage annulé, rien n'a changé."
                    else:
                        res["new_dir"], res["name"] = str(dst), target
                        res["error"] = (msg + f". Le dossier s'appelle maintenant « {target} » mais "
                                        "config.json contient encore l'ancien nom.")
                else:
                    res["error"] = msg + "."
                return res
        else:
            res["warnings"].append("config.json introuvable ou illisible : le nom et la note n'y ont "
                                   "pas été enregistrés.")
    res.update(ok=True, new_dir=str(dst), name=target, changed=name_changed or notes_changed)

    url = status.get("wandb_url") if isinstance(status, dict) else None
    if sync_wandb and url:
        path = wandb_run_path(url, cfg)
        try:
            if not path:
                raise ValueError(f"URL WandB non reconnue : {url}")
            _wandb_update(path, target, new_notes)
            res["wandb"] = "ok"
        except Exception as e:  # noqa: BLE001  (réseau, clé API, run supprimé...)
            detail = f"{type(e).__name__}: {e}"
            res["wandb"] = f"error: {detail}"
            res["warnings"].append(
                "Le run a bien été modifié en local, mais WandB n'a pas pu être mis à jour "
                f"({detail}). Réessaie plus tard (bouton Enregistrer) ou change le nom directement "
                "sur le site de WandB.")
    return res


def trash_run(run_dir_or_name) -> dict:
    """Met un run à la corbeille : déplace runs/<nom>/ dans runs/_corbeille/<nom>_<AAAAMMJJ_HHMMSS>/.
    Réversible (rien n'est supprimé : remettre le dossier dans runs/ suffit). Refuse si le run
    tourne encore. Ne touche pas à WandB.

    Renvoie un dict : ok, error (message FR ou None), trash_dir (dossier dans la corbeille),
    name, attempts."""
    src = run_path(run_dir_or_name).resolve()
    res = {"ok": False, "error": None, "trash_dir": None, "name": src.name, "attempts": 0}
    err = _check_run_folder(src)
    if err:
        res["error"] = err
        return res
    status = read_json(src / "status.json")
    if run_is_busy(status):
        res["error"] = (closing_message(status, "le mettre à la corbeille") if process_closing(status)
                        else "Le run tourne encore : arrête-le (ou attends la fin) avant de le mettre à "
                             "la corbeille.")
        return res
    try:
        TRASH_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        res["error"] = f"Impossible de créer le dossier corbeille {TRASH_DIR} : {e}"
        return res
    base = f"{src.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    dst, n = TRASH_DIR / base, 2
    while dst.exists():
        dst, n = TRASH_DIR / f"{base}_{n}", n + 1
    ok, attempts, move_err = _move_dir(src, dst)
    res["attempts"] = attempts
    if not ok:
        res["error"] = _move_error("mettre le run à la corbeille", attempts, move_err)
        return res
    res.update(ok=True, trash_dir=str(dst))
    return res
