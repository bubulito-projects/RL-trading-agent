"""Test hors échantillon : coupe de TOUS les datasets à une même date.

Pourquoi une date commune (et pas « les 20 % les plus récents de chaque dataset ») : les 9
datasets ne couvrent pas les mêmes années (cryptos 2020-2025, actions / indices / or
2023-2025). En coupant chacun à 80 % de ses lignes, la période test d'ETH (dès août 2024)
tombait en partie dans la période d'entraînement de BTC (jusqu'en novembre 2024), alors que
les deux bougent ensemble : l'agent avait déjà « vu » ces semaines-là par un autre actif.
Avec une date T commune : entraînement = toutes les heures < T, test = toutes les heures >= T,
pour tous les actifs. Rien de ce qui suit T n'est jamais vu pendant l'entraînement.

T est choisie pour que chaque dataset garde EN MOYENNE la part `holdout` de ses heures en
test (ex. 0.2 -> T ≈ fin mai 2025 : ≈ 5 à 10 % des heures des cryptos, ≈ 25 % pour les
actions, l'or et les indices, qui commencent plus tard).

Les dates sont celles des données prétraitées (features.preprocess, qui retire les heures de
« chauffe » des fenêtres glissantes). Les features sont calculées sur la série complète AVANT
la coupe : elles n'utilisent que le passé, donc les premières heures du test voient la fin de
la période d'entraînement comme historique, comme en vrai, sans jamais voir de prix futurs.

Module léger (pandas + features, ni torch ni gym_trading_env) : utilisable par l'app.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .features import preprocess

PARTS = ("full", "train", "test")
MIN_TEST_HOURS = 24 * 7      # au moins une semaine de test par dataset
MIN_TRAIN_MARGIN = 24        # partie entraînement > durée d'un épisode + 1 jour


@functools.lru_cache(maxsize=64)
def _index(path: str, size: int, mtime_ns: int) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(preprocess(pd.read_pickle(path)).index)


def dataset_index(path) -> pd.DatetimeIndex:
    """Dates (heures) d'un dataset après preprocess. Mis en cache (relu si le fichier change)."""
    st = os.stat(path)
    return _index(str(path), st.st_size, st.st_mtime_ns)


@functools.lru_cache(maxsize=64)
def _cutoff(paths: tuple, holdout: float) -> pd.Timestamp:
    idxs = [dataset_index(p).values for p in paths]
    union = np.unique(np.concatenate(idxs))

    def mean_test_share(k: int) -> float:
        t = union[k]
        return float(np.mean([1 - np.searchsorted(i, t, side="left") / len(i) for i in idxs]))

    # plus petite date T (parmi les heures existantes) dont la part de test moyenne <= holdout
    lo, hi = 0, len(union) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if mean_test_share(mid) <= holdout:
            hi = mid
        else:
            lo = mid + 1
    return pd.Timestamp(union[lo])


def _sig(paths) -> tuple:
    out = []
    for p in paths:
        st = os.stat(p)
        out.append((str(p), st.st_size, st.st_mtime_ns))
    return tuple(out)


def cutoff_date(paths, holdout: float) -> pd.Timestamp | None:
    """Date T du début de la période test (None si holdout <= 0)."""
    holdout = float(holdout or 0.0)
    if not holdout > 0:
        return None
    paths = [str(p) for p in paths]
    if not paths:
        raise FileNotFoundError("Aucun dataset : impossible de calculer la date de coupe.")
    _sig(paths)  # erreur claire si un fichier a disparu
    return _cutoff(tuple(sorted(paths)), round(holdout, 6))


def split_by_date(df: pd.DataFrame, cutoff, part: str = "full") -> pd.DataFrame:
    """Partie `part` d'un dataset DÉJÀ prétraité : "full" = tout, "train" = heures < cutoff
    (tout si cutoff est None), "test" = heures >= cutoff (erreur si cutoff est None)."""
    if part not in PARTS:
        raise ValueError(f"Partie inconnue : {part!r} (choix : {', '.join(PARTS)})")
    if part == "full" or (part == "train" and cutoff is None):
        return df
    if cutoff is None:
        raise ValueError("Pas de partie test : ce run n'en garde pas (holdout = 0).")
    mask = df.index < pd.Timestamp(cutoff)
    out = df[mask] if part == "train" else df[~mask]
    if len(out) < 2:
        raise ValueError(f"Partie « {part} » vide ou presque ({len(out)} ligne(s)) avec une coupe au "
                         f"{pd.Timestamp(cutoff):%d/%m/%Y %H:%M}.")
    return out


def part_sizes(paths, holdout: float) -> dict[str, dict]:
    """Par dataset (nom de fichier sans extension) : nombre d'heures full / train / test,
    part de test, et dates de début / fin de chaque partie."""
    cutoff = cutoff_date(paths, holdout)
    out = {}
    for p in paths:
        idx = dataset_index(p)
        n_train = int(np.searchsorted(idx.values, cutoff.to_datetime64(), side="left")) if cutoff is not None \
            else len(idx)
        out[Path(p).stem] = {
            "full": len(idx), "train": n_train, "test": len(idx) - n_train,
            "test_share": (len(idx) - n_train) / len(idx) if len(idx) else 0.0,
            "start": idx[0] if len(idx) else None, "end": idx[-1] if len(idx) else None,
        }
    return out


def test_weight(paths, holdout: float) -> float:
    """Part des heures (tous datasets confondus) qui sont dans la période test : durée d'une
    évaluation sur la partie test, en fraction d'une évaluation sur tout l'historique."""
    if not float(holdout or 0) > 0:
        return 0.0
    sizes = part_sizes(paths, holdout).values()
    total = sum(s["full"] for s in sizes)
    return sum(s["test"] for s in sizes) / total if total else 0.0


def check(paths, holdout: float, episode_len: int) -> list[str]:
    """Problèmes de la coupe pour cette config (messages en français, vide = OK) : partie
    test trop courte, ou partie entraînement trop courte pour un épisode d'entraînement
    (gym_trading_env tire la date de départ dans [0, nb d'heures − durée d'un épisode[).
    Sans holdout, vérifie seulement que chaque dataset est plus long qu'un épisode."""
    errors = []
    try:
        sizes = part_sizes(paths, holdout)
    except Exception as e:  # noqa: BLE001  (fichier illisible...)
        return [f"Lecture des datasets impossible : {type(e).__name__}: {e}"]
    cutoff = cutoff_date(paths, holdout)
    short_test = {n: s["test"] for n, s in sizes.items() if cutoff is not None and s["test"] < MIN_TEST_HOURS}
    if short_test:
        names = ", ".join(f"{n.split('-')[1] if '-' in n else n} ({s} h)" for n, s in short_test.items())
        errors.append(f"Part de test trop petite : avec une coupe au {cutoff:%d/%m/%Y}, ces datasets ont moins "
                      f"d'une semaine de test : {names}. Augmente la part gardée pour le test.")
    need = int(episode_len) + MIN_TRAIN_MARGIN
    short_train = {n: s["train"] for n, s in sizes.items() if s["train"] < need}
    if short_train:
        n, s = min(short_train.items(), key=lambda kv: kv[1])
        what = "la partie entraînement la plus courte" if cutoff is not None else "le dataset le plus court"
        errors.append(f"Durée d'un épisode trop longue ({episode_len} h) : {what} "
                      f"({n.split('-')[1] if '-' in n else n}) n'a que {s} h. Mets au plus {max(s - MIN_TRAIN_MARGIN, 0)} h"
                      + (" ou garde moins de données pour le test." if cutoff is not None else "."))
    return errors
