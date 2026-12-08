"""Évaluation et baselines (copie de la partie 4 du notebook sac_stan.ipynb).

La métrique du projet : `portfolio_valuation` à la fin de chaque dataset parcouru
en entier, puis la moyenne sur les 9. On boucle sur les fichiers un par un (avec
MultiDatasetTradingEnv, 9 épisodes ne couvrent pas forcément les 9 datasets).

`part` : "full" = tout l'historique (protocole du sujet, défaut), "train" / "test" = heures
avant / après la date de coupe commune d'un run avec holdout > 0 (voir holdout.py). Chaque
partie est jouée comme un dataset à part : départ à 1 000, 100 % cash.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CACHE_DIR, PORTFOLIO_INITIAL_VALUE, TrainConfig
from .envs import make_eval_env
from .io_utils import atomic_write_json, now_iso, read_json

BUY_AND_HOLD_CACHE = CACHE_DIR / "buy_and_hold.json"
EVAL_COLUMNS = ["portfolio_valuation", "market_return_%", "bankrupt", "mean_position", "trades_%"]


def _iso(value) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%dT%H:%M:%S")


def evaluate(policy, cfg: TrainConfig, progress=None, part: str = "full") -> pd.DataFrame:
    """Évalue `policy` (fonction observation -> position) sur chaque dataset, en entier
    (ou sur sa partie `part` : "train" / "test", voir le docstring du module).

    Renvoie un DataFrame indexé par dataset, colonnes : portfolio_valuation,
    market_return_%, bankrupt, mean_position, trades_%, start, end (dates jouées).
    `progress(done, total, dataset_name)` est appelé après chaque dataset (une
    exception levée dedans interrompt l'évaluation).
    """
    rows = []
    paths = cfg.datasets()
    if not paths:
        raise FileNotFoundError(f"Aucun dataset trouvé avec data_glob = {cfg.data_glob!r}")
    for i, path in enumerate(paths):
        env = make_eval_env(path, cfg, part)
        obs, _ = env.reset(seed=cfg.seed)
        done = False
        terminated = False
        while not done:
            obs, _, terminated, truncated, _ = env.step(policy(obs))
            done = terminated or truncated
        h = env.unwrapped.historical_info
        positions = np.asarray(h["position"], dtype=float)
        rows.append({
            "dataset": env.unwrapped.name,
            "portfolio_valuation": float(h["portfolio_valuation", -1]),
            "market_return_%": float(100 * (h["data_close", -1] / h["data_close", 0] - 1)),
            "bankrupt": bool(terminated),
            "mean_position": float(positions.mean()),
            "trades_%": float(100 * np.mean(np.diff(positions) != 0)),  # % des heures où l'agent a tradé
            "start": _iso(h["date", 0]),
            "end": _iso(h["date", -1]),
        })
        if progress is not None:
            progress(i + 1, len(paths), env.unwrapped.name)
    return pd.DataFrame(rows).set_index("dataset")


def constant_policy(position: float):
    return lambda obs: np.array([position], dtype=np.float32)


# Alias du nom utilisé dans le notebook
constant = constant_policy


def model_policy(model):
    """Politique déterministe d'un modèle SB3 (comme dans le notebook)."""
    return lambda obs: model.predict(obs, deterministic=True)[0]


def load_model(model_path):
    """Charge un modèle SAC sauvegardé (chemin avec ou sans .zip)."""
    from stable_baselines3 import SAC
    return SAC.load(str(model_path), device="cpu")


# ---------------------------------------------------------------------------
# Buy & hold (avec cache)
# ---------------------------------------------------------------------------
def bh_part(cfg: TrainConfig, part: str = "full") -> str:
    """Partie réellement jouée : "train" sans holdout = tout l'historique ("full")."""
    return "full" if part == "train" and not cfg.holdout > 0 else part


def _bh_key(cfg: TrainConfig, part: str = "full") -> str:
    key = {
        "data_glob": cfg.data_glob,
        "position_range": [float(x) for x in cfg.position_range],
        "deadband": float(cfg.deadband),
    }
    part = bh_part(cfg, part)
    if part != "full":  # clé inchangée pour tout l'historique : le cache existant reste valable
        key["holdout"] = float(cfg.holdout)
        key["part"] = part
        key["test_start"] = test_start_iso(cfg)  # date de coupe (au cas où sa définition change)
    return json.dumps(key, sort_keys=True)


def test_start_iso(cfg: TrainConfig) -> str | None:
    """Date de début de la période test (texte ISO), None sans test."""
    t = cfg.test_start()
    return None if t is None else t.strftime("%Y-%m-%dT%H:%M:%S")


def _files_signature(cfg: TrainConfig) -> list:
    sig = []
    for p in cfg.datasets():
        try:
            st = os.stat(p)
            sig.append([Path(p).name, st.st_size, int(st.st_mtime)])
        except OSError:
            sig.append([Path(p).name, None, None])
    return sig


def _rows_to_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).set_index("dataset")[EVAL_COLUMNS]


def buy_and_hold(cfg: TrainConfig, progress=None, force: bool = False, part: str = "full") -> pd.DataFrame:
    """Résultat de evaluate(constant_policy(1.0), part=part) : DataFrame indexé par dataset
    (colonnes EVAL_COLUMNS). La moyenne est dans `res.attrs["score"]`
    (= res["portfolio_valuation"].mean()).

    Mis en cache dans runs/_cache/buy_and_hold.json, clé = (data_glob, position_range,
    deadband, + holdout et partie pour "train" / "test") ; recalculé si les fichiers de
    données ont changé (taille / date) ou si force=True.
    """
    part = bh_part(cfg, part)
    key = _bh_key(cfg, part)
    files = _files_signature(cfg)
    cache = read_json(BUY_AND_HOLD_CACHE)
    if not isinstance(cache, dict):
        cache = {}
    entry = cache.get(key)
    if not force and isinstance(entry, dict) and entry.get("files") == files and entry.get("rows"):
        try:
            res = _rows_to_df(entry["rows"])
            res.attrs["score"] = float(res["portfolio_valuation"].mean())
            return res
        except (KeyError, ValueError):
            pass  # cache corrompu -> on recalcule

    res = evaluate(constant_policy(1.0), cfg, progress=progress, part=part)[EVAL_COLUMNS]
    score = float(res["portfolio_valuation"].mean())
    res.attrs["score"] = score
    cache = read_json(BUY_AND_HOLD_CACHE)  # relu au cas où un autre run l'a modifié entre-temps
    if not isinstance(cache, dict):
        cache = {}
    cache[key] = {
        "score": score,
        "rows": res.reset_index().to_dict(orient="records"),
        "files": files,
        "computed_at": now_iso(),
    }
    try:
        atomic_write_json(BUY_AND_HOLD_CACHE, cache, indent=1)
    except OSError as e:  # le cache est un bonus : ne jamais planter pour lui
        print(f"[buy_and_hold] cache non écrit : {e}")
    return res


def buy_and_hold_score(cfg: TrainConfig, progress=None, part: str = "full") -> float:
    """Moyenne du buy & hold sur les datasets (float)."""
    return float(buy_and_hold(cfg, progress=progress, part=part).attrs["score"])


def cached_buy_and_hold(cfg: TrainConfig, part: str = "full") -> pd.DataFrame | None:
    """Buy & hold depuis le cache uniquement (None si pas encore calculé). Instantané."""
    entry = (read_json(BUY_AND_HOLD_CACHE) or {}).get(_bh_key(cfg, part))
    if not isinstance(entry, dict) or not entry.get("rows"):
        return None
    try:
        res = _rows_to_df(entry["rows"])
    except (KeyError, ValueError):
        return None
    res.attrs["score"] = float(res["portfolio_valuation"].mean())
    return res


# ---------------------------------------------------------------------------
# Replay : rejouer une politique sur un dataset (partie 7 du notebook)
# ---------------------------------------------------------------------------
def replay(policy, dataset: str, cfg: TrainConfig, part: str = "full") -> pd.DataFrame:
    """Rejoue `policy` sur tout le dataset dont le nom contient `dataset` (ex. "BTC"), ou
    sur sa partie `part` ("train" / "test" d'un run avec holdout > 0).

    `policy` : fonction obs -> position, ou modèle SB3, ou chemin d'un modèle .zip.
    Renvoie un DataFrame indexé par date : close, position, portfolio, buy_and_hold
    (df.attrs["name"] = nom du dataset, df.attrs["part"] = partie jouée).
    """
    if isinstance(policy, (str, Path)):
        policy = model_policy(load_model(policy))
    elif hasattr(policy, "predict"):
        policy = model_policy(policy)
    paths = cfg.datasets()
    path = next((p for p in paths if dataset.lower() in Path(p).stem.lower()), None)
    if path is None:
        raise ValueError(f"Dataset {dataset!r} introuvable parmi {[Path(p).stem for p in paths]}")
    env = make_eval_env(path, cfg, part)
    obs, _ = env.reset(seed=cfg.seed)
    done = False
    while not done:
        obs, _, terminated, truncated, _ = env.step(policy(obs))
        done = terminated or truncated
    h = env.unwrapped.historical_info
    df = pd.DataFrame({
        "close": np.asarray(h["data_close"], dtype=float),
        "position": np.asarray(h["position"], dtype=float),   # position tenue pendant l'heure écoulée
        "portfolio": np.asarray(h["portfolio_valuation"], dtype=float),
    }, index=pd.DatetimeIndex(np.asarray(h["date"], dtype="datetime64[ns]")))
    df["buy_and_hold"] = PORTFOLIO_INITIAL_VALUE * df["close"] / df["close"].iloc[0]
    df.attrs["name"] = env.unwrapped.name
    df.attrs["part"] = part
    return df
