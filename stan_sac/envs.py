"""Environnements (copie de la partie 3 du notebook sac_stan.ipynb) + EpisodeRecorder.

- Entraînement : MultiDatasetTradingEnv, épisodes de `episode_len` heures à une
  date de départ aléatoire, position initiale aléatoire.
  Pile de wrappers : env -> Deadband -> EpisodeRecorder (optionnel) -> ScaleReward -> Monitor
- Évaluation : TradingEnv sur UN dataset parcouru en entier, en partant de 100 % cash
  (initial_position=0.0), + Deadband.

Test hors échantillon (cfg.holdout > 0, ex. 0.2) : tous les datasets sont coupés à une même
date T (cfg.test_start(), voir holdout.py). L'entraînement ne voit que les heures < T (partie
« train ») ; les heures >= T (partie « test ») ne sont jouées qu'à l'évaluation finale.

Limiter les trades (chaque changement de position coûte 0.1 % du montant échangé) :
- bande morte (deadband) : appliquée à l'entraînement ET à l'évaluation ;
- pénalité (trade_penalty) dans la récompense : uniquement à l'entraînement.
"""

from __future__ import annotations

import functools
import traceback
import warnings
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

import gym_trading_env  # noqa: F401  (enregistre les environnements)
from gym_trading_env.environments import MultiDatasetTradingEnv, TradingEnv

# gym_trading_env fait `warnings.filterwarnings("error")` à l'import : n'importe
# quel warning (pandas, torch, SB3...) ferait alors planter le programme.
# On retire ce filtre pour revenir au comportement normal de Python.
warnings.filters[:] = [f for f in warnings.filters if f[0] != "error"]

from stable_baselines3.common.monitor import Monitor  # noqa: E402

from .config import (  # noqa: E402
    BORROW_INTEREST_RATE,
    PORTFOLIO_INITIAL_VALUE,
    TRADING_FEES,
    TrainConfig,
)
from .features import preprocess  # noqa: E402
from .holdout import PARTS, split_by_date  # noqa: E402

# Liste des datasets avec la config par défaut (pour la config d'un run : cfg.datasets()).
DATASETS = TrainConfig(run_name="_").datasets()


def get_datasets(cfg: TrainConfig) -> list[str]:
    """Chemins des datasets du run (triés), d'après cfg.data_glob."""
    return cfg.datasets()


# Parties d'un dataset : tout l'historique, ou partie entraînement / test (coupe à une même
# date pour tous les datasets, voir holdout.py)
DATA_PARTS = PARTS


def preprocess_part(df: pd.DataFrame, cutoff=None, part: str = "full") -> pd.DataFrame:
    """preprocess (features sur la série complète, sans données futures) puis partie `part`
    (heures < cutoff pour "train", >= cutoff pour "test"). Fonction de module (utilisée via
    functools.partial) pour rester picklable."""
    return split_by_date(preprocess(df), cutoff, part)


def _trade_cost(history, trade_penalty):
    # Pénalité de trading : proportionnelle à la part du portefeuille échangée à ce pas
    return trade_penalty * abs(history["position", -1] - history["position", -2])


def reward_log_return(history, trade_penalty=0.005):
    # Rendement log du portefeuille sur la dernière heure ; la somme sur un épisode
    # vaut log(valeur finale / valeur initiale), donc maximiser la récompense
    # revient à maximiser la valeur finale.
    log_return = np.log(history["portfolio_valuation", -1] / history["portfolio_valuation", -2])
    return log_return - _trade_cost(history, trade_penalty)


def reward_excess_return(history, trade_penalty=0.005):
    # Rendement du portefeuille MOINS celui de l'actif (le marché) sur la dernière heure.
    # La somme sur un épisode vaut log(valeur finale / buy & hold final) :
    # - rester en cash quand le marché monte est puni (on rate la hausse),
    # - sortir avant une baisse est récompensé (on évite la chute),
    # - être 100 % investi rapporte ~0 (on fait comme le marché).
    # => l'agent apprend à BATTRE le buy & hold, pas seulement à gagner de l'argent.
    log_return = np.log(history["portfolio_valuation", -1] / history["portfolio_valuation", -2])
    market = np.log(history["data_close", -1] / history["data_close", -2])
    return log_return - market - _trade_cost(history, trade_penalty)


REWARD_FUNCTIONS = {
    "log_return": reward_log_return,
    "excess_return": reward_excess_return,
}


def make_reward_function(trade_penalty: float, reward: str = "log_return"):
    # functools.partial (et pas une lambda) pour rester picklable.
    return functools.partial(REWARD_FUNCTIONS[reward], trade_penalty=trade_penalty)


class Deadband(gym.Wrapper):
    # Ignore les petits changements de position demandés par l'agent.
    def __init__(self, env, threshold):
        super().__init__(env)
        self.threshold = threshold

    def step(self, action):
        target = float(np.asarray(action, dtype=np.float32).reshape(-1)[0])
        current = self.unwrapped._position  # position actuellement visée par l'env
        if abs(target - current) < self.threshold:
            target = current  # même position -> l'env ne trade pas, aucun frais
        return self.env.step(np.array([target], dtype=np.float32))


class ScaleReward(gym.RewardWrapper):
    def __init__(self, env, scale):
        super().__init__(env)
        self.scale = scale

    def reward(self, reward):
        return float(reward) * self.scale


def _iso_dates(values) -> list[str]:
    idx = pd.DatetimeIndex(np.asarray(values, dtype="datetime64[ns]"))
    return [d.strftime("%Y-%m-%dT%H:%M:%S") for d in idx]


def episode_record(env, reward_sum_raw: float = 0.0, reward_scale: float = 1.0,
                   terminated: bool = False) -> tuple[dict, dict]:
    """Résumé + séries d'un épisode terminé, lus dans env.unwrapped.historical_info.

    Renvoie (summary, series) :
    - summary : dataset, start, end, final_valuation, market_return_pct, trades_pct,
      mean_position, reward_sum, reward_sum_raw, length, bankrupt, initial_position ;
    - series  : dates, close, position, portfolio, buy_and_hold (1000 * close / close[0]).
    """
    u = env.unwrapped
    h = u.historical_info
    positions = np.asarray(h["position"], dtype=float)
    close = np.asarray(h["data_close"], dtype=float)
    portfolio = np.asarray(h["portfolio_valuation"], dtype=float)
    dates = _iso_dates(h["date"])
    bh = PORTFOLIO_INITIAL_VALUE * close / close[0]
    summary = {
        "dataset": Path(str(u.name)).stem,
        "start": dates[0],
        "end": dates[-1],
        "final_valuation": float(portfolio[-1]),
        "market_return_pct": float(100 * (close[-1] / close[0] - 1)),
        # % des heures où la position a changé (= l'agent a tradé)
        "trades_pct": float(100 * np.mean(np.diff(positions) != 0)) if len(positions) > 1 else 0.0,
        "mean_position": float(positions.mean()),
        "reward_sum": float(reward_sum_raw * reward_scale),
        "reward_sum_raw": float(reward_sum_raw),
        "length": int(len(positions)),
        "bankrupt": bool(terminated),
        "initial_position": float(positions[0]),
    }
    series = {
        "dates": dates,
        "close": close.tolist(),
        "position": positions.tolist(),
        "portfolio": portfolio.tolist(),
        "buy_and_hold": bh.tolist(),
    }
    return summary, series


class EpisodeRecorder(gym.Wrapper):
    """Capture chaque épisode d'entraînement terminé (à placer entre Deadband et ScaleReward).

    Pourquoi un wrapper et pas le callback SB3 : le DummyVecEnv de SB3 fait un
    `reset()` automatique dès la fin d'un épisode, donc quand le callback est appelé
    l'historique de l'épisode terminé est déjà effacé. Ici on le lit juste avant.

    À la fin d'un épisode (terminated or truncated), appelle
    `on_episode(summary, series)` (voir `episode_record`), avec en plus dans summary :
    `episode` (n° d'épisode, à partir de 1) et `step` (nb total de pas d'env, égal au
    `num_timesteps` de SB3 au moment de l'appel du callback de ce pas).

    Récompense : ce wrapper est SOUS ScaleReward, il voit donc la récompense BRUTE
    (récompense choisie par cfg.reward, pénalité de trading comprise, avant reward_scale).
    `reward_sum_raw` = somme brute ;
    `reward_sum` = somme brute x reward_scale, c.-à-d. exactement la somme des
    récompenses vues par SAC (même échelle que `rollout/ep_rew_mean` du Monitor).

    Une erreur dans `on_episode` est affichée mais n'interrompt jamais l'entraînement.
    """

    def __init__(self, env, on_episode, reward_scale: float = 1.0):
        super().__init__(env)
        self.on_episode = on_episode
        self.reward_scale = float(reward_scale)
        self.episodes = 0
        self.total_steps = 0
        self._reward_sum = 0.0

    def reset(self, **kwargs):
        self._reward_sum = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.total_steps += 1
        self._reward_sum += float(reward)
        if terminated or truncated:
            self.episodes += 1
            try:
                summary, series = episode_record(self.env, self._reward_sum, self.reward_scale, terminated)
                summary = {"episode": self.episodes, "step": self.total_steps, **summary}
                self.on_episode(summary, series)
            except Exception:  # ne jamais faire planter l'entraînement pour un log
                traceback.print_exc()
        return obs, reward, terminated, truncated, info


def env_params(cfg: TrainConfig) -> dict:
    return dict(
        portfolio_initial_value=PORTFOLIO_INITIAL_VALUE,
        trading_fees=TRADING_FEES,
        borrow_interest_rate=BORROW_INTEREST_RATE,
        position_range=tuple(cfg.position_range),
        reward_function=make_reward_function(cfg.trade_penalty, cfg.reward),
        verbose=0,
    )


def make_train_env(cfg: TrainConfig, recorder_callback=None):
    """Env d'entraînement (identique au notebook). `recorder_callback(summary, series)` :
    si fourni, ajoute un EpisodeRecorder entre Deadband et ScaleReward.
    Avec cfg.holdout > 0, seule la partie « train » de chaque dataset est utilisée."""
    env = MultiDatasetTradingEnv(
        dataset_dir=cfg.data_glob_abs(),
        preprocess=(functools.partial(preprocess_part, cutoff=cfg.test_start(), part="train")
                    if cfg.holdout > 0 else preprocess),
        max_episode_duration=cfg.episode_len,
        initial_position="random",
        **env_params(cfg),
    )
    if cfg.deadband:
        env = Deadband(env, cfg.deadband)
    if recorder_callback is not None:
        env = EpisodeRecorder(env, recorder_callback, cfg.reward_scale)
    return Monitor(ScaleReward(env, cfg.reward_scale))


def make_eval_env(dataset_path, cfg: TrainConfig, part: str = "full"):
    """Env d'évaluation sur la partie `part` ("full", "train" ou "test", voir holdout.split_by_date)
    d'un dataset. Pour lire l'historique / le nom : env.unwrapped.historical_info,
    env.unwrapped.name"""
    df = preprocess_part(pd.read_pickle(dataset_path), cfg.test_start() if part != "full" else None, part)
    env = TradingEnv(df=df, name=Path(dataset_path).stem, initial_position=0.0, **env_params(cfg))
    return Deadband(env, cfg.deadband) if cfg.deadband else env
