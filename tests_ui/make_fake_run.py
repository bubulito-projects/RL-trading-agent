"""Génère un faux run conforme au contrat backend <-> app (pour tester l'app sans entraîner).

Usage (depuis la racine du repo) :

    .venv\\Scripts\\python tests_ui\\make_fake_run.py                    # runs/fake_demo, en cours
    .venv\\Scripts\\python tests_ui\\make_fake_run.py --state finished   # terminé, avec final_eval.json
    .venv\\Scripts\\python tests_ui\\make_fake_run.py --state error      # erreur avec traceback
    .venv\\Scripts\\python tests_ui\\make_fake_run.py --state crashed    # processus disparu
    .venv\\Scripts\\python tests_ui\\make_fake_run.py --live             # simule un run qui avance
    .venv\\Scripts\\python tests_ui\\make_fake_run.py --clean            # supprime runs/fake_demo

États possibles : starting, baseline, training, evaluating, final_eval, finished, stopped,
error, crashed. En mode --live, le script fait avancer le run (heartbeat, épisodes, évals,
évaluation finale) et respecte le fichier STOP créé par le bouton « Arrêter » de l'app.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUY_AND_HOLD = 3327.52
FPS = 118.5
EVAL_SECONDS = 180.0
DEAD_PID = 999_999  # aucun processus ne porte ce numéro (sous Windows, les pid sont des multiples de 4)

# Nom du dataset -> (volatilité horaire, buy & hold sur tout le dataset). Valeurs inventées,
# dont la moyenne vaut le vrai buy & hold de référence (3327.52).
DATASETS = {
    "binance-BTCUSD-1h": (0.006, 7200.0),
    "binance-DOGEEUR-1h": (0.011, 8547.68),
    "binance-ETHUSD-1h": (0.007, 6000.0),
    "yfinance-AAPL-1h": (0.004, 1400.0),
    "yfinance-CAC40-1h": (0.002, 1080.0),
    "yfinance-EURUSD-1h": (0.0008, 1050.0),
    "yfinance-GOLDUSD-1h": (0.002, 1950.0),
    "yfinance-S&P500-1h": (0.002, 1440.0),
    "yfinance-STOXX50-1h": (0.002, 1280.0),
}
NAMES = list(DATASETS)

DEFAULT_CONFIG = {
    "run_name": "fake_demo",
    "timesteps": 100_000,
    "position_range": [0.0, 1.0],
    "episode_len": 720,
    "reward_scale": 100.0,
    "deadband": 0.10,
    "trade_penalty": 0.005,
    "learning_rate": 3e-4,
    "buffer_size": 200_000,
    "learning_starts": 5_000,
    "batch_size": 256,
    "tau": 0.005,
    "gamma": 0.99,
    "ent_coef": "auto",
    "net_arch": [64, 64],
    "seed": 0,
    "eval_every": 50_000,
    "torch_threads": 4,
    "use_wandb": True,
    "wandb_entity": "louis-vincent-juju-le-tigre-bastien",
    "wandb_project": "devenir-riche",
    "data_glob": "data/*.pkl",
    "notes": "Faux run généré par tests_ui/make_fake_run.py",
}

FAKE_TRACEBACK = """Traceback (most recent call last):
  File "stan_sac/train.py", line 212, in main
    model.learn(total_timesteps=cfg.timesteps, callback=callback, log_interval=4)
  File ".venv/Lib/site-packages/stable_baselines3/sac/sac.py", line 307, in learn
    return super().learn(
  File ".venv/Lib/site-packages/stable_baselines3/common/off_policy_algorithm.py", line 347, in learn
    rollout = self.collect_rollouts(
ValueError: Expected parameter loc (Tensor of shape (1, 1)) to satisfy the constraint Real(), but found invalid values: tensor([[nan]])
"""


# --------------------------------------------------------------------------- écritures
def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def write_json(path: Path, obj) -> None:
    """Écriture atomique (tmp + os.replace). Sous Windows, os.replace échoue si l'app est
    en train de lire le fichier : on réessaie."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    for _ in range(100):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.02)
    tmp.unlink(missing_ok=True)


def append_jsonl(path: Path, obj) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- simulation
def simulate_episode(rng, episode: int, step: int, progress: float, deadband: float, n: int = 720):
    """Un épisode d'entraînement d'un mois : prix GBM, positions par paliers, portefeuille."""
    name = NAMES[rng.integers(len(NAMES))]
    vol = DATASETS[name][0]
    start = datetime(2023, 11, 22) + timedelta(hours=int(rng.integers(0, 15_000)))
    dates = [start + timedelta(hours=i) for i in range(n)]
    rets = rng.normal(0.00004, vol, n)
    rets[0] = 0.0
    close = 100.0 * np.exp(np.cumsum(rets))

    # Positions : l'agent change d'avis de moins en moins souvent au fil de l'entraînement,
    # et suit un peu la tendance récente.
    p_trade = 0.25 * (1 - progress) + 0.02
    pos = np.empty(n)
    pos[0] = rng.uniform(0, 1)
    for i in range(1, n):
        target = pos[i - 1]
        if rng.random() < p_trade:
            trend = np.tanh(np.sum(rets[max(0, i - 24): i]) / (vol * 5))
            target = float(np.clip(0.5 + 0.45 * trend + rng.normal(0, 0.3), 0, 1))
        pos[i] = target if abs(target - pos[i - 1]) >= deadband else pos[i - 1]

    portfolio = np.empty(n)
    portfolio[0] = 1000.0
    for i in range(1, n):
        growth = 1 + pos[i - 1] * (math.exp(rets[i]) - 1)
        fees = 0.001 * abs(pos[i] - pos[i - 1])
        portfolio[i] = portfolio[i - 1] * growth * (1 - fees)

    bh = 1000.0 * close / close[0]
    trades_pct = 100 * float(np.mean(np.diff(pos) != 0))
    summary = {
        "episode": episode,
        "step": step,
        "dataset": name,
        "start": dates[0].isoformat(timespec="seconds"),
        "end": dates[-1].isoformat(timespec="seconds"),
        "final_valuation": float(portfolio[-1]),
        "market_return_pct": float(100 * (close[-1] / close[0] - 1)),
        "trades_pct": trades_pct,
        "mean_position": float(pos.mean()),
        "reward_sum": float(100 * math.log(portfolio[-1] / 1000) - 100 * 0.005 * np.abs(np.diff(pos)).sum()),
    }
    detail = {
        "episode": episode,
        "step": step,
        "dataset": name,
        "dates": [d.isoformat(timespec="seconds") for d in dates],
        "close": [round(float(x), 6) for x in close],
        "position": [round(float(x), 4) for x in pos],
        "portfolio": [round(float(x), 4) for x in portfolio],
        "buy_and_hold": [round(float(x), 4) for x in bh],
    }
    return summary, detail


def metrics_line(rng, step: int, t: float, episodes: list[dict]) -> dict:
    s = step
    last = episodes[-4:] if episodes else [{"final_valuation": 1000.0, "reward_sum": 0.0}]
    return {
        "step": s,
        "time": round(t, 1),
        "time/fps": FPS + rng.normal(0, 3),
        "time/episodes": len(episodes),
        "train/actor_loss": -2 - 9 * (1 - math.exp(-s / 30_000)) + rng.normal(0, 0.4),
        "train/critic_loss": 0.04 + 0.6 * math.exp(-s / 25_000) + abs(rng.normal(0, 0.03)),
        "train/ent_coef": 0.01 + 0.8 * math.exp(-s / 12_000),
        "train/ent_coef_loss": rng.normal(-0.5, 0.3),
        "train/learning_rate": 3e-4,
        "train/n_updates": max(0, s - 5_000),
        "rollout/ep_len_mean": 720.0,
        "rollout/ep_rew_mean": float(np.mean([e["reward_sum"] for e in last])),
        "train/episode_portfolio_valuation": float(np.mean([e["final_valuation"] for e in last])),
    }


def eval_line(rng, step: int, timesteps: int) -> dict:
    quality = step / timesteps
    per, trades = {}, {}
    for name, (_, bh) in DATASETS.items():
        per[name] = float(bh * (0.75 + 0.35 * quality + rng.normal(0, 0.06)))
        trades[name] = float(max(0.2, 12 * (1 - quality) + rng.normal(0, 1)))
    return {
        "step": step,
        "score": float(np.mean(list(per.values()))),
        "per_dataset": per,
        "trades_pct": trades,
        "duration_s": EVAL_SECONDS + rng.normal(0, 20),
    }


def final_eval(rng, best: float | None) -> dict:
    rows = []
    for name, (_, bh) in DATASETS.items():
        val = float(bh * (0.95 + 0.2 * rng.random()))
        rows.append({
            "dataset": name,
            "portfolio_valuation": val,
            "market_return_%": float(100 * (bh / 1000 - 1) + rng.normal(0, 2)),
            "bankrupt": False,
            "mean_position": float(rng.uniform(0.4, 0.95)),
            "trades_%": float(rng.uniform(0.3, 4.0)),
            "buy_and_hold": bh,
        })
    score = float(np.mean([r["portfolio_valuation"] for r in rows]))
    return {"score": score, "buy_and_hold": BUY_AND_HOLD,
            "model": "model_best" if best is not None else "model", "per_dataset": rows}


def final_eval_holdout(rng, best: float | None, holdout: float) -> dict:
    """Évaluation finale d'un run avec test hors échantillon (format de stan_sac/train.py) :
    per_dataset = partie test, "train" = partie entraînement (où l'agent fait un peu mieux)."""
    def rows(frac: float, skill: tuple[float, float], start: str, end: str) -> list[dict]:
        out = []
        for name, (_, bh_full) in DATASETS.items():
            bh = float(1000 * (bh_full / 1000) ** frac)  # buy & hold sur cette partie seulement
            out.append({
                "dataset": name,
                "portfolio_valuation": float(bh * (skill[0] + skill[1] * rng.random())),
                "market_return_%": float(100 * (bh / 1000 - 1)),
                "bankrupt": False,
                "mean_position": float(rng.uniform(0.4, 0.95)),
                "trades_%": float(rng.uniform(0.3, 4.0)),
                "buy_and_hold": bh,
                "start": start,
                "end": end,
            })
        return out

    test = rows(holdout, (0.9, 0.2), "2025-05-26T14:00:00", "2025-11-20T20:30:00")
    train = rows(1 - holdout, (1.0, 0.3), "2023-11-29T10:00:00", "2025-05-26T13:00:00")

    def mean(rs, k):
        return float(np.mean([r[k] for r in rs]))

    score, bh = mean(test, "portfolio_valuation"), mean(test, "buy_and_hold")
    t_score, t_bh = mean(train, "portfolio_valuation"), mean(train, "buy_and_hold")
    return {"score": score, "buy_and_hold": bh, "model": "model_best" if best is not None else "model",
            "per_dataset": test, "eval_part": "test", "holdout": holdout, "test_start": "2025-05-26T14:00:00",
            "selection_part": "train",
            "score_model": t_score, "score_model_best": best, "beats_buy_and_hold": score > bh,
            "train": {"score": t_score, "buy_and_hold": t_bh, "beats_buy_and_hold": t_score > t_bh,
                      "per_dataset": train}}


def train_log_lines(metrics: list[dict]) -> str:
    out = []
    for m in metrics[-6:]:
        out.append("-" * 46)
        for k in ("rollout/ep_rew_mean", "train/actor_loss", "train/critic_loss", "train/ent_coef"):
            out.append(f"| {k:<32} | {m[k]:>9.4g} |")
        out.append(f"| {'time/total_timesteps':<32} | {m['step']:>9} |")
    out.append("-" * 46)
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- run statique
def status_dict(state: str, *, pid: int, step: int, timesteps: int, started: datetime,
                episodes: int, evals: list[dict], final: dict | None, message: str,
                error: str | None = None, updated: datetime | None = None,
                traceback: str | None = None, eval_progress: dict | None = None) -> dict:
    scores = [e["score"] for e in evals]
    remaining_evals = 0
    eta = (timesteps - step) / FPS + remaining_evals * EVAL_SECONDS if state in (
        "training", "evaluating", "baseline", "starting") else None
    return {
        "state": state,
        "pid": pid,
        "step": step,
        "timesteps": timesteps,
        "fps": FPS if state in ("training", "evaluating", "final_eval") else 0.0,
        "eta_seconds": eta,
        "started_at": started.isoformat(timespec="seconds"),
        "updated_at": (updated or datetime.now()).isoformat(timespec="seconds"),
        "episodes": episodes,
        "last_eval_score": scores[-1] if scores else None,
        "best_eval_score": max(scores) if scores else None,
        "buy_and_hold": BUY_AND_HOLD,
        "final_score": final["score"] if final else None,
        "message": message,
        "error": error,
        "traceback": traceback,
        "wandb_url": "https://wandb.ai/louis-vincent-juju-le-tigre-bastien/devenir-riche/runs/fake0000",
        "warnings": [],
        "eval_progress": eval_progress,  # {"kind", "done", "total", "dataset"} pendant une évaluation
        "finished_at": now_iso() if state in ("finished", "stopped", "error") else None,
    }


def make_fake_run(name: str = "fake_demo", state: str = "training", step: int | None = None,
                  timesteps: int = 100_000, pid: int | None = None, root: Path = ROOT,
                  seed: int = 0, holdout: float = 0.0) -> Path:
    """Crée runs/<name>/ dans l'état demandé (remplace un éventuel run du même nom)."""
    rng = np.random.default_rng(seed)
    run_dir = Path(root) / "runs" / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    cfg = dict(DEFAULT_CONFIG, run_name=name, timesteps=timesteps)
    if holdout:
        cfg["holdout"] = float(holdout)
    write_json(run_dir / "config.json", cfg)

    if step is None:
        step = {"starting": 0, "baseline": 0, "finished": timesteps, "final_eval": timesteps,
                "stopped": int(timesteps * 0.7),
                "evaluating": cfg["eval_every"]}.get(state, int(timesteps * 0.62))
    if pid is None:
        pid = os.getpid()
    if state in ("crashed", "finished", "stopped", "error"):
        # Processus disparu (planté) ou fermé (run terminé) : aucun processus ne porte ce numéro.
        # Un run terminé dont le processus vit encore (fermeture de WandB) est un cas à part,
        # que les tests construisent eux-mêmes (sinon le pid vivant du test le rendrait « occupé »).
        pid = DEAD_PID
    started = datetime.now() - timedelta(seconds=step / FPS + 200)

    if state in ("starting", "baseline"):
        msg = {"starting": "Démarrage du processus…",
               "baseline": "Calcul du buy & hold de référence…"}[state]
        write_json(run_dir / "status.json", status_dict(
            state, pid=pid, step=0, timesteps=timesteps, started=started, episodes=0, evals=[],
            final=None, message=msg))
        (run_dir / "train.log").write_text("Chargement des datasets…\n", encoding="utf-8")
        return run_dir

    episodes, metrics, evals = [], [], []
    detail = None
    n_ep = step // cfg["episode_len"]
    for i in range(1, n_ep + 1):
        s = i * cfg["episode_len"]
        summary, detail = simulate_episode(rng, i, s, s / timesteps, cfg["deadband"])
        episodes.append(summary)
        if i % 4 == 0 and s >= cfg["learning_starts"]:
            metrics.append(metrics_line(rng, s, s / FPS, episodes))
    for k in range(1, timesteps // cfg["eval_every"] + 1):
        s = k * cfg["eval_every"]
        # en état "evaluating", l'évaluation au pas courant n'est pas encore écrite
        if s < step or (s == step and state != "evaluating"):
            evals.append(eval_line(rng, s, timesteps))

    for e in episodes:
        append_jsonl(run_dir / "episodes.jsonl", e)
    for m in metrics:
        append_jsonl(run_dir / "metrics.jsonl", m)
    for e in evals:
        if holdout:
            e["part"] = "train"  # évaluations intermédiaires sur la partie entraînement seulement
        append_jsonl(run_dir / "evals.jsonl", e)
    if detail is not None:
        write_json(run_dir / "last_episode.json", detail)
    (run_dir / "train.log").write_text(train_log_lines(metrics) if metrics else "", encoding="utf-8")

    final = None
    error = None
    updated = None
    messages = {
        "training": "Entraînement en cours",
        "evaluating": "Évaluation intermédiaire sur les 9 datasets…",
        "final_eval": "Évaluation finale (modèle final puis meilleur modèle)…",
        "finished": "Terminé",
        "stopped": "Arrêté à la demande (modèle sauvegardé, évaluation finale faite)",
        "error": "Erreur pendant l'entraînement : ValueError",
        "crashed": "Entraînement en cours",
    }
    if state in ("finished", "stopped"):
        best = max((e["score"] for e in evals), default=None)
        final = final_eval_holdout(rng, best, holdout) if holdout else final_eval(rng, best)
        write_json(run_dir / "final_eval.json", final)
        (run_dir / "model.zip").write_bytes(b"fake")
    traceback = None
    if state == "error":
        error = "ValueError: Expected parameter loc to satisfy the constraint Real(), but found invalid values"
        traceback = FAKE_TRACEBACK
        with (run_dir / "train.log").open("a", encoding="utf-8") as f:
            f.write(FAKE_TRACEBACK)
    if state == "crashed":
        updated = datetime.now() - timedelta(minutes=5)
    file_state = "training" if state == "crashed" else state
    status = status_dict(
        file_state, pid=pid, step=step, timesteps=timesteps, started=started,
        episodes=len(episodes), evals=evals, final=final, message=messages[state],
        error=error, updated=updated, traceback=traceback,
        eval_progress={"kind": "intermediate", "done": 4, "total": 9, "dataset": NAMES[3]}
        if state == "evaluating" else None)
    if holdout:
        status.update(eval_part="train", test_start="2025-05-26T14:00:00",
                      buy_and_hold=(final or {}).get("train", {}).get("buy_and_hold"),
                      buy_and_hold_test=(final or {}).get("buy_and_hold"))
    write_json(run_dir / "status.json", status)
    return run_dir


# --------------------------------------------------------------------------- mode live
def live(name: str, timesteps: int, speed: float, seed: int = 0) -> None:
    """Simule un run complet qui avance en temps réel (accéléré `speed` fois)."""
    rng = np.random.default_rng(seed)
    run_dir = ROOT / "runs" / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    cfg = dict(DEFAULT_CONFIG, run_name=name, timesteps=timesteps)
    write_json(run_dir / "config.json", cfg)
    pid, started = os.getpid(), datetime.now()
    episodes, metrics, evals = [], [], []
    step, t0 = 0, time.time()

    def status(state, message, final=None):
        eta = None
        if state in ("training", "evaluating"):
            remaining = (timesteps - step) / (FPS * speed)
            n_left = len([k for k in range(1, timesteps // cfg["eval_every"] + 1)
                          if k * cfg["eval_every"] > step]) + 2
            eta = remaining + n_left * EVAL_SECONDS / speed
        st = status_dict(state, pid=pid, step=step, timesteps=timesteps, started=started,
                         episodes=len(episodes), evals=evals, final=final, message=message)
        st["eta_seconds"] = eta
        st["fps"] = FPS * speed if state == "training" else 0.0
        write_json(run_dir / "status.json", st)

    def pause(state, message, seconds):
        end = time.time() + seconds
        while time.time() < end:
            status(state, message)
            time.sleep(0.5)

    print(f"Run simulé : {run_dir} (Ctrl+C pour quitter)")
    pause("starting", "Démarrage du processus…", 2)
    pause("baseline", "Calcul du buy & hold de référence…", 2)
    stopped = False
    while step < timesteps:
        if (run_dir / "STOP").exists():
            stopped = True
            break
        step = min(timesteps, step + int(FPS * speed * 0.5))
        while (len(episodes) + 1) * cfg["episode_len"] <= step:
            i = len(episodes) + 1
            s = i * cfg["episode_len"]
            summary, detail = simulate_episode(rng, i, s, s / timesteps, cfg["deadband"])
            episodes.append(summary)
            append_jsonl(run_dir / "episodes.jsonl", summary)
            write_json(run_dir / "last_episode.json", detail)
            if i % 4 == 0 and s >= cfg["learning_starts"]:
                m = metrics_line(rng, s, time.time() - t0, episodes)
                metrics.append(m)
                append_jsonl(run_dir / "metrics.jsonl", m)
                with (run_dir / "train.log").open("a", encoding="utf-8") as f:
                    f.write(train_log_lines([m]))
        status("training", "Entraînement en cours")
        if cfg["eval_every"] and step // cfg["eval_every"] > len(evals):
            pause("evaluating", "Évaluation intermédiaire sur les 9 datasets…", EVAL_SECONDS / speed)
            e = eval_line(rng, (len(evals) + 1) * cfg["eval_every"], timesteps)
            evals.append(e)
            append_jsonl(run_dir / "evals.jsonl", e)
        time.sleep(0.5)
    (run_dir / "model.zip").write_bytes(b"fake")
    pause("final_eval", "Évaluation finale (modèle final puis meilleur modèle)…", 2 * EVAL_SECONDS / speed)
    final = final_eval(rng, max((e["score"] for e in evals), default=None))
    write_json(run_dir / "final_eval.json", final)
    status("stopped" if stopped else "finished",
           "Arrêté à la demande" if stopped else "Terminé", final=final)
    print("Run simulé terminé.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="fake_demo")
    p.add_argument("--state", default="training",
                   choices=["starting", "baseline", "training", "evaluating", "final_eval",
                            "finished", "stopped", "error", "crashed"])
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--timesteps", type=int, default=100_000)
    p.add_argument("--holdout", type=float, default=0.0,
                   help="part gardée pour le test hors échantillon (ex. 0.2) ; 0 = run classique")
    p.add_argument("--pid", type=int, default=None,
                   help="pid écrit dans status.json (défaut : celui du shell parent, pour rester « vivant »)")
    p.add_argument("--live", action="store_true", help="simule un run qui avance (Ctrl+C pour quitter)")
    p.add_argument("--speed", type=float, default=10.0, help="accélération du mode --live")
    p.add_argument("--clean", action="store_true", help="supprime runs/<name> et quitte")
    a = p.parse_args()
    if a.clean:
        shutil.rmtree(ROOT / "runs" / a.name, ignore_errors=True)
        print(f"runs/{a.name} supprimé")
        return
    if a.live:
        live(a.name, a.timesteps, a.speed)
        return
    pid = a.pid if a.pid is not None else os.getppid()
    run_dir = make_fake_run(a.name, a.state, a.step, a.timesteps, pid=pid, holdout=a.holdout)
    print(f"Faux run créé : {run_dir} (état {a.state}). Le heartbeat est frais pendant ~30 s.")


if __name__ == "__main__":
    main()
