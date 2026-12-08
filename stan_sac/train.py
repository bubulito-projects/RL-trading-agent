"""Entraînement d'un run en arrière-plan.

    python -m stan_sac.train --run-dir runs/<run_name>

Lit runs/<run_name>/config.json, entraîne SAC exactement comme le notebook
sac_stan.ipynb, et écrit dans runs/<run_name>/ :

- status.json       : état du run, réécrit toutes les secondes par un thread "heartbeat"
                      (il reste donc à jour pendant les évaluations bloquantes) ;
- metrics.jsonl     : une ligne par dump du logger SB3 (tous les 4 épisodes) ;
- episodes.jsonl    : une ligne par épisode d'entraînement terminé ;
- last_episode.json : séries (prix, position, portefeuille, buy & hold) du dernier épisode ;
- evals.jsonl       : une ligne par évaluation intermédiaire (tous les eval_every pas) ;
- final_eval.json   : évaluation finale (modèle de fin et meilleur checkpoint, on garde le meilleur) ;
- model.zip, model_best.zip ; train.log (stdout/stderr, redirigé par runs.launch).

Arrêt : si le fichier runs/<run_name>/STOP apparaît, l'entraînement s'arrête
proprement (vérifié toutes les 100 étapes ; une évaluation intermédiaire en cours est
interrompue), model.zip est sauvegardé, l'évaluation finale est faite quand même et
le run finit dans l'état "stopped" ; status.json contient alors "stop_requested": true.
Un STOP posé pendant l'évaluation finale n'a plus d'effet (le run finit en "finished").

Déroulé des états : starting -> baseline -> training (<-> evaluating) -> final_eval
-> finished | stopped ; toute exception -> error (avec traceback dans status.json).

Test hors échantillon (cfg.holdout > 0) : l'entraînement, les évaluations intermédiaires et le
choix entre model et model_best n'utilisent que la partie « train » (heures avant la date de
coupe T, commune aux 9 datasets, voir holdout.py) ; le modèle retenu est ensuite joué UNE fois
sur la partie « test » (heures à partir de T, jamais vues). final_eval.json : score / buy_and_hold / per_dataset = test,
"train" = mêmes champs sur la partie entraînement. Sans holdout, rien ne change.

Les imports lourds (torch, SB3, gym_trading_env) sont faits APRÈS le démarrage du
heartbeat, pour que l'app voie tout de suite que le process est vivant.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path

from .config import REPO_ROOT, TrainConfig
from .io_utils import append_jsonl, atomic_write_json, now_iso

HEARTBEAT_INTERVAL = 1.0      # s entre deux réécritures de status.json
STOP_CHECK_EVERY = 100        # vérifie le fichier STOP toutes les N étapes
DEFAULT_EVAL_SECONDS = 180.0  # durée estimée d'une évaluation tant qu'on n'en a pas mesuré

FILES = dict(
    config="config.json",
    status="status.json",
    metrics="metrics.jsonl",
    episodes="episodes.jsonl",
    last_episode="last_episode.json",
    evals="evals.jsonl",
    final_eval="final_eval.json",
    model="model",            # SB3 ajoute .zip
    model_best="model_best",  # idem
    stop="STOP",
    log="train.log",
)


def _fmt_int(n) -> str:
    return f"{int(n):,}".replace(",", " ")


def _fmt_duration(seconds) -> str:
    if seconds is None:
        return "?"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h} h {m:02d} min" if h else (f"{m} min {s:02d} s" if m else f"{s} s")


class EvalAborted(Exception):
    """Levée pour interrompre une évaluation intermédiaire quand STOP est demandé."""


def _remove(path: Path, retries: int = 20, delay: float = 0.05) -> None:
    """Supprime un fichier s'il existe. Sous Windows, la suppression échoue si l'app est
    en train de le lire au même instant : on réessaie."""
    for attempt in range(retries):
        try:
            Path(path).unlink(missing_ok=True)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay)


# ---------------------------------------------------------------------------
# status.json + heartbeat
# ---------------------------------------------------------------------------
class StatusWriter:
    """État partagé du run. Le thread heartbeat réécrit status.json toutes les
    HEARTBEAT_INTERVAL secondes ; `update(..., write=True)` l'écrit tout de suite."""

    def __init__(self, path: Path, timesteps: int = 0):
        self.path = Path(path)
        self._lock = threading.Lock()        # protège self._state
        self._write_lock = threading.Lock()  # sérialise les écritures disque
        self._stop = threading.Event()
        self._thread = None
        self._state = {
            "state": "starting",
            "pid": os.getpid(),
            "step": 0,
            "timesteps": int(timesteps),
            "fps": 0.0,
            "eta_seconds": None,
            "started_at": now_iso(),
            "updated_at": now_iso(),
            "episodes": 0,
            "last_eval_score": None,
            "best_eval_score": None,
            "buy_and_hold": None,      # sur la partie des évaluations intermédiaires (eval_part)
            "buy_and_hold_test": None,  # sur la partie test (run avec holdout > 0)
            "eval_part": None,         # "full" ou "train" (holdout > 0) : données des évaluations
            "test_start": None,        # date de coupe T (run avec holdout > 0)
            "final_score": None,
            "message": "Démarrage…",
            "error": None,
            "traceback": None,
            "wandb_url": None,
            "warnings": [],
            "eval_progress": None,     # {"kind", "done", "total", "dataset"} pendant une évaluation
            "stop_requested": False,   # True dès que l'entraînement a pris en compte le fichier STOP
            "finished_at": None,
        }

    def update(self, write: bool = False, **kw) -> None:
        with self._lock:
            self._state.update(kw)
        if write:
            self.write()

    def update_max(self, **kw) -> None:
        """Comme update, mais ne fait qu'augmenter les valeurs numériques."""
        with self._lock:
            for k, v in kw.items():
                if (self._state.get(k) or 0) < v:
                    self._state[k] = v

    def get(self, key, default=None):
        with self._lock:
            return self._state.get(key, default)

    def add_warning(self, text: str) -> None:
        with self._lock:
            self._state["warnings"] = list(self._state.get("warnings") or []) + [text]

    def write(self, retries: int = 10) -> bool:
        with self._write_lock:
            with self._lock:
                self._state["updated_at"] = now_iso()
                snapshot = dict(self._state)
            try:
                atomic_write_json(self.path, snapshot, retries=retries)
                return True
            except Exception as e:  # le heartbeat ne doit jamais tuer le run
                print(f"[status] écriture impossible : {e}", flush=True)
                return False

    def _loop(self) -> None:
        while not self._stop.wait(HEARTBEAT_INTERVAL):
            self.write()

    def start(self) -> None:
        self.write()
        self._thread = threading.Thread(target=self._loop, name="heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class Trainer:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir).resolve()
        self.status = StatusWriter(self.path("status"))
        self.cfg: TrainConfig | None = None
        self.wandb = None          # module wandb si actif
        self.wandb_run = None
        self.eval_duration_est: float | None = None
        self.has_best = False
        self._weights = None  # (sélection, test) : voir part_weights
        self.stop_requested = False
        self.episodes = 0

    def path(self, key: str) -> Path:
        return self.run_dir / FILES[key]

    # ------------------------------------------------------------------ utils
    def message(self, text: str, **kw) -> None:
        if self.cfg is not None and self.cfg.use_wandb and self.wandb_run is None \
                and self.status.get("state") not in ("starting", "baseline"):
            text += " [sans WandB]"
        self.status.update(message=text, **kw)

    def stop_file_exists(self) -> bool:
        return self.path("stop").exists()

    def _remove_stale_stop(self) -> None:
        """Supprime un fichier STOP laissé par une tentative précédente (créé AVANT le
        démarrage de ce process), sans perdre un arrêt demandé juste après le lancement."""
        stop = self.path("stop")
        try:
            import psutil
            if stop.exists() and stop.stat().st_mtime < psutil.Process().create_time():
                print("Fichier STOP d'une tentative précédente supprimé.", flush=True)
                _remove(stop)
        except Exception as e:  # ne doit jamais empêcher le run de démarrer
            print(f"[STOP] vérification impossible : {e}", flush=True)

    def part_weights(self) -> tuple[float, float]:
        """Durée d'une évaluation sur la partie de sélection et sur la partie test, en
        fraction d'une évaluation sur tout l'historique : (1, 0) sans holdout."""
        if self.cfg is None or not self.cfg.holdout > 0:
            return 1.0, 0.0
        if self._weights is None:
            try:
                from .holdout import test_weight
                w = test_weight(self.cfg.datasets(), self.cfg.holdout)
            except Exception:  # noqa: BLE001  (estimation de durée seulement)
                w = self.cfg.holdout
            self._weights = (1.0 - w, w)
        return self._weights

    def estimate_eta(self, step: int, fps: float) -> float | None:
        """Temps restant estimé jusqu'à la fin du run : entraînement restant
        + évaluations intermédiaires restantes + évaluation finale."""
        cfg = self.cfg
        if not fps or fps <= 0 or not math.isfinite(fps):
            return None
        remaining = max(cfg.timesteps - step, 0) / fps
        ev = self.eval_duration_est or DEFAULT_EVAL_SECONDS  # évaluation sur tout l'historique
        w_sel, w_test = self.part_weights()
        n_evals = (cfg.timesteps // cfg.eval_every - step // cfg.eval_every) if cfg.eval_every else 0
        will_have_best = self.has_best or (cfg.eval_every > 0 and cfg.timesteps >= cfg.eval_every)
        final = ev * (w_sel * (2 if will_have_best else 1) + w_test)
        return float(remaining + max(n_evals, 0) * ev * w_sel + final)

    # ------------------------------------------------------- épisodes d'entraînement
    def on_episode(self, summary: dict, series: dict) -> None:
        """Appelé par EpisodeRecorder à la fin de chaque épisode d'entraînement."""
        self.episodes = summary["episode"]
        append_jsonl(self.path("episodes"), summary)
        last = {
            "episode": summary["episode"],
            "step": summary["step"],
            "dataset": summary["dataset"],
            "final_valuation": summary["final_valuation"],
            "market_return_pct": summary["market_return_pct"],
            "trades_pct": summary["trades_pct"],
            "mean_position": summary["mean_position"],
            **series,
        }
        try:
            atomic_write_json(self.path("last_episode"), last, retries=20)
        except OSError as e:
            print(f"[last_episode] écriture impossible : {e}", flush=True)
        self.status.update_max(step=summary["step"])  # step >= step du dernier épisode
        self.status.update(episodes=self.episodes)

    # -------------------------------------------------------------- WandB
    def init_wandb(self, n_features: int) -> None:
        cfg = self.cfg
        try:
            import wandb
            run = wandb.init(
                entity=cfg.wandb_entity, project=cfg.wandb_project, name=cfg.run_name,
                notes=cfg.notes or None,
                tags=["sac", "stan"] + (["holdout"] if cfg.holdout > 0 else []),
                config=dict(algo="SAC", timesteps=cfg.timesteps, position_range=cfg.position_range,
                            episode_len=cfg.episode_len, reward=cfg.reward,
                            reward_scale=cfg.reward_scale, deadband=cfg.deadband,
                            trade_penalty=cfg.trade_penalty, seed=cfg.seed, holdout=cfg.holdout,
                            n_features=n_features, **cfg.sac_params()),
                settings=wandb.Settings(console="off", init_timeout=120),
            )
            self.wandb, self.wandb_run = wandb, run
            url = getattr(run, "url", None)
            self.status.update(wandb_url=url, write=True)
            print(f"WandB : {url}", flush=True)
        except Exception as e:
            self.wandb = self.wandb_run = None
            text = f"WandB indisponible ({type(e).__name__}: {e}) : entraînement sans WandB."
            print(text, flush=True)
            traceback.print_exc()
            self.status.add_warning(text)
            self.status.update(message=text, write=True)

    def wandb_log(self, data: dict, step: int) -> None:
        if self.wandb_run is None:
            return
        try:
            self.wandb.log(data, step=step)
        except Exception as e:
            print(f"[wandb] log impossible : {e}", flush=True)

    # -------------------------------------------------------------- main
    def run(self) -> int:
        self.status.start()
        try:
            self._run()
            return 0
        except BaseException as e:  # noqa: BLE001  (y compris KeyboardInterrupt)
            tb = traceback.format_exc()
            print(tb, flush=True)
            self.status.update(
                state="error",
                error=f"{type(e).__name__}: {e}",
                traceback=tb,
                message=f"Erreur : {type(e).__name__}: {e}",
                eta_seconds=None,
                eval_progress=None,
                finished_at=now_iso(),
            )
            if self.wandb_run is not None:
                try:
                    self.wandb_run.finish(exit_code=1)
                except Exception:
                    pass
            return 1
        finally:
            self.status.stop()
            if not self.status.write(retries=100):
                time.sleep(1.0)
                self.status.write(retries=100)

    def _run(self) -> None:
        # --- config ---
        self.message("Lecture de la config…")
        self.cfg = cfg = TrainConfig.load(self.path("config"))
        errors = cfg.validate()
        if errors:
            raise ValueError("Config invalide : " + " ; ".join(errors))
        holdout = cfg.holdout > 0
        sel_part = cfg.selection_part()  # "full", ou "train" si une partie test est gardée
        sel_txt = " (partie entraînement)" if holdout else ""
        w_sel, w_test = self.part_weights()
        test_start = cfg.test_start()  # None sans test ; lit les données (quelques secondes)
        test_start_iso = test_start.strftime("%Y-%m-%dT%H:%M:%S") if test_start is not None else None
        if holdout:
            print(f"Test hors échantillon : heures à partir du {test_start:%d/%m/%Y %H:%M} gardées pour le test",
                  flush=True)
        self.status.update(timesteps=cfg.timesteps, eval_part=sel_part, test_start=test_start_iso, write=True)
        n_datasets = len(cfg.datasets())
        # durée d'une évaluation pour l'ETA, avant la 1re mesure de ce run : celle des runs précédents
        from .runs import typical_eval_seconds
        past_eval_s, n_past = typical_eval_seconds(cfg.data_glob, DEFAULT_EVAL_SECONDS)
        if n_past:
            self.eval_duration_est = past_eval_s
        print(f"=== Run {cfg.run_name} ({self.run_dir}) ===", flush=True)
        print(f"Config : {cfg.to_dict()}", flush=True)
        # repart de fichiers vides (si le run est relancé à la main sur un dossier déjà utilisé) :
        # aucune sortie d'une tentative précédente ne doit compter dans ce run
        for key in ("metrics", "episodes", "evals", "last_episode", "final_eval"):
            _remove(self.path(key))
        _remove(Path(str(self.path("model_best")) + ".zip"))
        self._remove_stale_stop()

        # --- imports lourds (après le démarrage du heartbeat) ---
        self.message("Chargement des librairies (torch, Stable-Baselines3, gym-trading-env)…", write=True)
        import numpy as np
        import torch
        from stable_baselines3 import SAC
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.logger import HumanOutputFormat, KVWriter, Logger

        from . import envs  # noqa: F401  (corrige aussi le filtre de warnings de gym_trading_env)
        from .evaluation import buy_and_hold, evaluate, model_policy

        torch.set_num_threads(cfg.torch_threads)
        trainer = self

        # ============================ 1. Baseline buy & hold ============================
        self.status.update(state="baseline")

        def compute_bh(part: str, label: str):
            """Buy & hold sur la partie `part` (cache si possible) ; label pour l'affichage."""
            self.status.update(eval_progress={"kind": "buy_and_hold", "part": label or None, "done": 0,
                                              "total": n_datasets, "dataset": None})
            self.message(f"Buy & hold{label and ' (' + label + ')'} : calcul (ou lecture du cache)…",
                         write=True)
            t0 = time.time()

            def bh_progress(done, total, name):
                self.status.update(eval_progress={"kind": "buy_and_hold", "part": label or None,
                                                  "done": done, "total": total, "dataset": name})
                self.message(f"Buy & hold{label and ' (' + label + ')'} : {done}/{total} datasets ({name})")

            res = buy_and_hold(cfg, progress=bh_progress, part=part)
            score = float(res["portfolio_valuation"].mean())
            print(f"Buy & hold{label and ' (' + label + ')'} : {score:.2f} ({time.time() - t0:.0f} s)",
                  flush=True)
            return res, score

        res_bh, bh_score = compute_bh(sel_part, "partie entraînement" if holdout else "")
        self.status.update(buy_and_hold=bh_score, eval_progress=None, write=True)
        res_bh_test, bh_test = None, None
        if holdout:
            res_bh_test, bh_test = compute_bh("test", "partie test")
            self.status.update(buy_and_hold_test=bh_test, eval_progress=None, write=True)

        # ============================ 2. Entraînement SAC ==============================
        self.message("Création de l'environnement et du modèle SAC…")
        np.random.seed(cfg.seed)  # l'env tire le dataset et la date de départ avec np.random
        train_env = envs.make_train_env(cfg, recorder_callback=self.on_episode)
        n_features = int(train_env.observation_space.shape[0])
        if cfg.use_wandb:
            self.message("Connexion à WandB…", write=True)
            self.init_wandb(n_features)

        model = SAC("MlpPolicy", train_env, seed=cfg.seed, verbose=0, device="cpu", **cfg.sac_params())

        class JsonlOutput(KVWriter):
            # Écrit chaque dump du logger SB3 dans metrics.jsonl (valeurs numériques uniquement)
            def write(self, key_values, key_excluded, step=0):
                row = {"step": int(step), "time": time.time()}
                for k, v in key_values.items():
                    if isinstance(v, (bool, np.bool_)):
                        continue
                    if isinstance(v, (int, float, np.number)):
                        v = float(v)
                        row[k] = v if math.isfinite(v) else None
                try:
                    append_jsonl(trainer.path("metrics"), row)
                except OSError as e:
                    print(f"[metrics] écriture impossible : {e}", flush=True)

            def close(self):
                pass

        class WandbOutput(KVWriter):
            # Envoie les métriques internes de SB3 (pertes, entropie...) vers WandB
            def write(self, key_values, key_excluded, step=0):
                trainer.wandb_log({k: v for k, v in key_values.items()
                                   if isinstance(v, (int, float, np.number))}, step=step)

            def close(self):
                pass

        outputs = [HumanOutputFormat(sys.stdout), JsonlOutput()]
        if self.wandb_run is not None:
            outputs.append(WandbOutput())
        model.set_logger(Logger(folder=None, output_formats=outputs))

        class TradingCallback(BaseCallback):
            def __init__(self, eval_every):
                super().__init__()
                self.eval_every = eval_every
                self.best = -np.inf
                self.history = []
                self._last_update = 0.0
                self._samples = deque()

            def _on_training_start(self):
                self._samples.clear()
                self._samples.append((time.monotonic(), self.num_timesteps))

            def _update_progress(self, now):
                n = self.num_timesteps
                self._samples.append((now, n))
                while len(self._samples) > 2 and now - self._samples[0][0] > 30:
                    self._samples.popleft()
                t_old, n_old = self._samples[0]
                fps = (n - n_old) / (now - t_old) if now - t_old > 1 else trainer.status.get("fps")
                eta = trainer.estimate_eta(n, fps)
                if n < cfg.learning_starts:
                    text = (f"Entraînement : {_fmt_int(n)} / {_fmt_int(cfg.timesteps)} pas "
                            f"(actions aléatoires jusqu'à {_fmt_int(cfg.learning_starts)})")
                else:
                    text = f"Entraînement : {_fmt_int(n)} / {_fmt_int(cfg.timesteps)} pas"
                trainer.message(text, step=n, fps=float(fps or 0.0), eta_seconds=eta,
                                episodes=trainer.episodes)

            def _on_step(self):
                info = self.locals["infos"][0]
                if self.locals["dones"][0]:
                    self.logger.record_mean("train/episode_portfolio_valuation", info["portfolio_valuation"])
                now = time.monotonic()
                if now - self._last_update >= 0.5:
                    self._last_update = now
                    self._update_progress(now)
                if self.n_calls % STOP_CHECK_EVERY == 0 and trainer.stop_file_exists():
                    return self._stop()
                if self.eval_every and self.num_timesteps % self.eval_every == 0:
                    if not self._evaluate():
                        return self._stop()
                return True

            def _stop(self):
                trainer.stop_requested = True
                trainer.status.update(stop_requested=True)  # l'app affiche « Arrêt demandé » jusqu'à la fin
                print(f"[{self.num_timesteps} pas] Arrêt demandé (fichier STOP).", flush=True)
                trainer.message("Arrêt demandé : sauvegarde du modèle…", step=self.num_timesteps, write=True)
                return False

            def _evaluate(self) -> bool:
                """Évaluation intermédiaire. Renvoie False si interrompue par STOP."""
                n = self.num_timesteps
                trainer.status.update(state="evaluating", step=n,
                                      eval_progress={"kind": "intermediate", "done": 0,
                                                     "total": n_datasets, "dataset": None})
                trainer.message(f"Évaluation intermédiaire{sel_txt} ({_fmt_int(n)} pas)…", write=True)
                t0 = time.time()

                def progress(done, total, name):
                    trainer.status.update(eval_progress={"kind": "intermediate", "done": done,
                                                         "total": total, "dataset": name})
                    trainer.message(f"Évaluation intermédiaire{sel_txt} ({_fmt_int(n)} pas) : "
                                    f"{done}/{total} datasets ({name})")
                    if trainer.stop_file_exists():
                        raise EvalAborted()

                try:
                    res = evaluate(model_policy(self.model), cfg, progress=progress, part=sel_part)
                except EvalAborted:
                    print(f"[{n} pas] Évaluation intermédiaire interrompue (STOP).", flush=True)
                    trainer.status.update(state="training", eval_progress=None)
                    trainer.message("Évaluation intermédiaire interrompue : arrêt demandé…", write=True)
                    return False
                dur = time.time() - t0
                score = float(res["portfolio_valuation"].mean())
                self.history.append((n, score))
                print(f"[{n} pas] portfolio_valuation moyen{sel_txt} = {score:.2f} ({dur:.0f} s)", flush=True)
                append_jsonl(trainer.path("evals"), {
                    "step": n,
                    "score": score,
                    "part": sel_part,  # "full" ou "train" : jamais la partie test
                    "per_dataset": res["portfolio_valuation"].to_dict(),
                    "trades_pct": res["trades_%"].to_dict(),
                    "mean_position": res["mean_position"].to_dict(),
                    "duration_s": dur,
                    "duration_full_s": dur / w_sel,  # ramenée à une évaluation sur tout l'historique
                    "time": now_iso(),
                })
                # clé WandB distincte pour un run avec test : son score ne porte que sur la partie
                # entraînement, il ne doit pas se mélanger aux scores sur tout l'historique
                key = "eval_train_part" if holdout else "eval"
                trainer.wandb_log({f"{key}/portfolio_valuation_mean": score}, step=n)
                if score > self.best:
                    self.best = score
                    self.model.save(str(trainer.path("model_best")))
                    trainer.has_best = True
                trainer.eval_duration_est = dur / w_sel  # ramenée à une évaluation sur tout l'historique
                # la durée de l'éval ne doit pas compter dans le calcul des pas/s
                self._samples.clear()
                self._samples.append((time.monotonic(), n))
                trainer.status.update(state="training", last_eval_score=score,
                                      best_eval_score=float(self.best), eval_progress=None)
                trainer.message(f"Entraînement : {_fmt_int(n)} / {_fmt_int(cfg.timesteps)} pas "
                                f"(dernière éval{sel_txt} : {score:.2f})", write=True)
                return True

        callback = TradingCallback(cfg.eval_every)
        self.status.update(state="training")
        self.message(f"Entraînement : 0 / {_fmt_int(cfg.timesteps)} pas", write=True)
        t0 = time.time()
        model.learn(total_timesteps=cfg.timesteps, callback=callback, log_interval=4)
        train_minutes = (time.time() - t0) / 60
        print(f"Entraînement terminé en {train_minutes:.1f} min ({model.num_timesteps} pas)", flush=True)
        model.save(str(self.path("model")))
        self.status.update(step=int(model.num_timesteps), episodes=self.episodes, write=True)

        # ============================ 3. Évaluation finale =============================
        self.status.update(state="final_eval")
        has_best = self.has_best  # checkpoint sauvegardé par CE run (pas un fichier d'une tentative précédente)
        # Évaluations à faire et leur durée relative (fraction d'une évaluation sur tout l'historique) :
        # model, puis model_best s'il existe (sur la partie de sélection), puis le modèle retenu
        # sur la partie test (run avec holdout > 0).
        weights = [w_sel] + ([w_sel] if has_best else []) + ([w_test] if holdout else [])
        n_evals = len(weights)

        # ETA pondérée par la taille des fichiers (BTC ~ 46 000 h, AAPL ~ 3 500 h)
        sizes = [max(os.path.getsize(p), 1) for p in cfg.datasets()]

        def make_progress(label, index):
            # barre à 0/N dès le début de chaque évaluation (pas seulement après le 1er dataset)
            self.status.update(eval_progress={"kind": "final", "model": label, "done": 0,
                                              "total": n_datasets, "dataset": None})
            t_start = time.time()

            def progress(done, total, name):
                elapsed = time.time() - t_start
                frac = sum(sizes[:done]) / sum(sizes) if len(sizes) == total else done / total
                frac = min(max(frac, 1e-6), 1.0)
                eta = elapsed / frac * (1 - frac)
                rest = sum(weights[index:])  # évaluations qui restent après celle-ci
                if rest:
                    eta += elapsed / frac / weights[index - 1] * rest
                self.status.update(eval_progress={"kind": "final", "model": label, "done": done,
                                                  "total": total, "dataset": name},
                                   eta_seconds=eta)
                self.message(f"Évaluation finale ({label}, {index}/{n_evals}) : {done}/{total} datasets ({name})")
            return progress

        self.message(f"Évaluation finale (model{sel_txt}, 1/{n_evals})…", write=True,
                     eta_seconds=(self.eval_duration_est or DEFAULT_EVAL_SECONDS) * sum(weights))
        res_final = evaluate(model_policy(model), cfg, progress=make_progress(f"model{sel_txt}", 1),
                             part=sel_part)
        score_final = float(res_final["portfolio_valuation"].mean())
        print(f"Score modèle de fin{sel_txt} : {score_final:.2f}", flush=True)

        res_best, chosen, chosen_model, score_best_ckpt = res_final, "model", model, None
        if has_best:
            self.message(f"Évaluation finale (model_best{sel_txt}, 2/{n_evals})…", write=True)
            best_model = SAC.load(str(self.path("model_best")), device="cpu")
            res_tmp = evaluate(model_policy(best_model), cfg,
                               progress=make_progress(f"model_best{sel_txt}", 2), part=sel_part)
            score_best_ckpt = float(res_tmp["portfolio_valuation"].mean())
            print(f"Score meilleur checkpoint{sel_txt} : {score_best_ckpt:.2f}", flush=True)
            if score_best_ckpt > score_final:
                res_best, chosen, chosen_model = res_tmp, "model_best", best_model
        # score du modèle retenu sur la partie de sélection (= score officiel sans holdout)
        score_sel = float(res_best["portfolio_valuation"].mean())

        def per_dataset_rows(res, res_bh_part) -> list[dict]:
            bh_per = res_bh_part["portfolio_valuation"]
            rows = []
            for name, row in res.iterrows():
                rows.append({
                    "dataset": name,
                    "portfolio_valuation": float(row["portfolio_valuation"]),
                    "market_return_%": float(row["market_return_%"]),
                    "bankrupt": bool(row["bankrupt"]),
                    "mean_position": float(row["mean_position"]),
                    "trades_%": float(row["trades_%"]),
                    "buy_and_hold": float(bh_per[name]) if name in bh_per.index else None,
                    "start": row.get("start"),
                    "end": row.get("end"),
                })
            return rows

        if holdout:
            # Le modèle est déjà choisi (sur la partie entraînement) : la partie test n'est jouée
            # qu'une fois, ici, et son résultat ne change plus rien au choix.
            label = f"{chosen} · partie test"
            self.message(f"Évaluation finale ({label}, {n_evals}/{n_evals})…", write=True)
            res_out = evaluate(model_policy(chosen_model), cfg, progress=make_progress(label, n_evals),
                               part="test")
            res_bh_out, bh_out = res_bh_test, bh_test
        else:
            res_out, res_bh_out, bh_out = res_best, res_bh, bh_score
        score = float(res_out["portfolio_valuation"].mean())
        better = score > bh_out
        final = {
            "score": score,
            "buy_and_hold": bh_out,
            "model": chosen,
            "per_dataset": per_dataset_rows(res_out, res_bh_out),
            "eval_part": "test" if holdout else "full",   # données de score / buy_and_hold / per_dataset
            "holdout": float(cfg.holdout),
            "test_start": test_start_iso,                  # date de coupe T (None sans test)
            "selection_part": sel_part,                    # données du choix model / model_best
            "score_model": score_final,
            "score_model_best": score_best_ckpt,
            "beats_buy_and_hold": better,
            "step": int(model.num_timesteps),
            "stopped_early": self.stop_requested,
            "train_minutes": train_minutes,
            "finished_at": now_iso(),
        }
        if holdout:
            final["train"] = {  # le même modèle sur la partie entraînement (déjà vue)
                "score": score_sel,
                "buy_and_hold": bh_score,
                "beats_buy_and_hold": score_sel > bh_score,
                "per_dataset": per_dataset_rows(res_best, res_bh),
            }
        atomic_write_json(self.path("final_eval"), final, indent=2, retries=100)
        verdict = "MIEUX" if better else "MOINS BIEN"
        where = " sur la partie test" if holdout else ""
        print(f"Score retenu{where} : {score:.2f} ({chosen}) | buy & hold : {bh_out:.2f} -> {verdict} "
              f"que le buy & hold", flush=True)
        if holdout:
            print(f"Même modèle sur la partie entraînement : {score_sel:.2f} | buy & hold : {bh_score:.2f}",
                  flush=True)

        if self.wandb_run is not None:
            try:
                import pandas as pd
                run = self.wandb_run
                if holdout:
                    # clés distinctes : ces scores ne sont pas comparables au score officiel
                    run.summary["test/portfolio_valuation_mean"] = score
                    run.summary["test/buy_and_hold_mean"] = bh_out
                    run.summary["train_part/portfolio_valuation_mean"] = score_sel
                    run.summary["train_part/buy_and_hold_mean"] = bh_score
                    key_prefix = "test/"
                else:
                    run.summary["portfolio_valuation_mean"] = score
                    run.summary["buy_and_hold_mean"] = bh_score
                    key_prefix = ""
                run.summary["model_path"] = str(self.path(chosen))
                for name, v in res_out["portfolio_valuation"].items():
                    run.summary[f"{key_prefix}portfolio_valuation/{name}"] = v
                comparison = pd.DataFrame({
                    "buy_and_hold": res_bh_out["portfolio_valuation"],
                    "sac": res_out["portfolio_valuation"],
                    "sac_mean_position": res_out["mean_position"],
                    "sac_trades_%": res_out["trades_%"],
                })
                if holdout:
                    comparison["buy_and_hold_train_part"] = res_bh["portfolio_valuation"]
                    comparison["sac_train_part"] = res_best["portfolio_valuation"]
                comparison = comparison.round(2)
                table_key = "test/per_dataset" if holdout else "eval/per_dataset"
                run.log({table_key: self.wandb.Table(dataframe=comparison.reset_index())})
                run.finish()
            except Exception as e:
                print(f"[wandb] résumé final impossible : {e}", flush=True)
                traceback.print_exc()
            self.wandb_run = None

        final_state = "stopped" if self.stop_requested else "finished"
        prefix = "Arrêté" if self.stop_requested else "Terminé"
        what = "score test" if holdout else "score"
        bh_what = "buy & hold test" if holdout else "buy & hold"
        self.status.update(
            state=final_state,
            final_score=score,
            eta_seconds=0.0,
            eval_progress=None,
            finished_at=now_iso(),
            message=(f"{prefix} : {what} {score:.2f} ({chosen}) | {bh_what} {bh_out:.2f} -> "
                     f"{verdict} que le buy & hold"),
            write=True,
        )


def _disable_power_throttling() -> bool:
    """Windows 11 : un process sans fenêtre (lancé par l'app avec CREATE_NO_WINDOW) peut
    être classé "arrière-plan" et bridé (EcoQoS : cœurs basse consommation, fréquence
    réduite). On demande explicitement à ne pas l'être. Sans effet ailleurs."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class _PowerThrottlingState(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                        ("StateMask", wintypes.ULONG)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                   wintypes.DWORD]
        kernel32.SetProcessInformation.restype = wintypes.BOOL
        # ProcessPowerThrottling = 4 ; ControlMask = EXECUTION_SPEED (1) ; StateMask = 0 -> désactivé
        state = _PowerThrottlingState(1, 1, 0)
        return bool(kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), 4,
                                                   ctypes.byref(state), ctypes.sizeof(state)))
    except Exception:
        return False


def _resolve_run_dir(arg: str) -> Path:
    p = Path(arg)
    if p.is_absolute():
        return p
    if (Path.cwd() / p).exists():
        return (Path.cwd() / p).resolve()
    return (REPO_ROOT / p).resolve()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Entraîne un agent SAC (run en arrière-plan).")
    parser.add_argument("--run-dir", required=True, help="dossier du run, ex. runs/stan_sac_1204_163000")
    args = parser.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except (AttributeError, ValueError):
        pass
    run_dir = _resolve_run_dir(args.run_dir)
    if not run_dir.is_dir():
        print(f"Dossier de run introuvable : {run_dir}", file=sys.stderr)
        return 2
    os.chdir(REPO_ROOT)  # data/*.pkl, wandb/ ... relatifs à la racine du repo
    _disable_power_throttling()
    return Trainer(run_dir).run()


if __name__ == "__main__":
    sys.exit(main())
