"""Configuration d'un run d'entraînement (défauts identiques au notebook sac_stan.ipynb)."""

from __future__ import annotations

import dataclasses
import glob
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .io_utils import atomic_write_json, read_json

# --- Chemins (tout est relatif à la racine du repo) ---
REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "runs"
CACHE_DIR = RUNS_DIR / "_cache"

# --- Contraintes imposées par le sujet (NE PAS MODIFIER) ---
PORTFOLIO_INITIAL_VALUE = 1_000
TRADING_FEES = 0.1 / 100
BORROW_INTEREST_RATE = 0.02 / 100 / 24

# Nom de run = nom de dossier Windows : commence par une lettre / un chiffre, ne finit pas
# par un point (Windows le retire), et n'est pas un nom réservé (CON, NUL, COM1, LPT1...,
# même suivi d'une extension).
RUN_NAME_RE = re.compile(
    r"^(?!(?i:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\.|$))"
    r"[A-Za-z0-9](?:[A-Za-z0-9_.-]{0,98}[A-Za-z0-9_-])?$"
)
REWARD_MODES = {
    # nom interne : libellé affiché dans l'app
    "log_return": "Rendement du portefeuille",
    "excess_return": "Rendement par rapport au marché",
}
RUN_NAME_RULES = ("lettres, chiffres, « _ », « - » ou « . » uniquement (1 à 100 caractères, sans espace, "
                  "sans point final, ni nom réservé de Windows comme CON ou NUL)")
# Test hors échantillon : part (la plus récente) de chaque dataset gardée pour le test
HOLDOUT_MIN = 0.1   # en dessous, ETH (qui s'arrête fin août 2025) n'aurait presque plus d'heures de test
HOLDOUT_MAX = 0.5
HOLDOUT_DEFAULT = 0.2  # valeur proposée dans l'app quand on active le test


def default_run_name() -> str:
    return f"stan_sac_{time.strftime('%m%d_%H%M%S')}"


@dataclass
class TrainConfig:
    run_name: str = field(default_factory=default_run_name)
    timesteps: int = 100_000             # nb total de pas d'entraînement
    # --- Environnement ---
    position_range: tuple = (0.0, 1.0)   # (0, 1) = sans emprunt ; (0, 2) = levier x2
    episode_len: int = 24 * 30           # épisodes d'entraînement d'1 mois
    reward_scale: float = 100.0          # log-rendements horaires (~1e-3) trop petits pour le réseau
    reward: str = "log_return"           # "log_return" ou "excess_return" (voir envs.py / REWARD_MODES)
    # --- Limiter les trades ---
    deadband: float = 0.10               # ignore les changements de position < deadband (0 = off)
    trade_penalty: float = 0.005         # pénalité / unité de position échangée (0 = off)
    # --- SAC ---
    learning_rate: float = 3e-4
    buffer_size: int = 200_000
    learning_starts: int = 5_000
    batch_size: int = 256
    tau: float = 0.005
    gamma: float = 0.99
    ent_coef: Any = "auto"               # "auto" (ou "auto_0.1") ou un float
    net_arch: list = field(default_factory=lambda: [64, 64])
    seed: int = 0
    eval_every: int = 50_000             # éval sur les 9 datasets tous les N pas (0 = jamais)
    # Test hors échantillon : toutes les heures à partir d'une date T commune aux 9 datasets
    # (T choisie pour garder en moyenne `holdout` de chaque dataset, ex. 0.2 = 20 %) ne servent
    # jamais à l'entraînement ni au choix du modèle ; elles ne sont jouées qu'une fois, à la fin.
    # 0 = désactivé (protocole du sujet : tout l'historique). Voir stan_sac/holdout.py.
    holdout: float = 0.0
    torch_threads: int = 4
    # --- Suivi WandB ---
    use_wandb: bool = True
    wandb_entity: str = "louis-vincent-juju-le-tigre-bastien"
    wandb_project: str = "devenir-riche"
    # --- Divers ---
    data_glob: str = "data/*.pkl"
    notes: str = ""

    def __post_init__(self):
        self._coerce()

    # ------------------------------------------------------------------
    def _coerce(self) -> None:
        """Remet chaque champ dans le bon type (utile pour les valeurs venant d'un JSON / d'un formulaire)."""
        self.run_name = str(self.run_name).strip() or default_run_name()
        for name in ("timesteps", "episode_len", "buffer_size", "learning_starts", "batch_size",
                     "seed", "eval_every", "torch_threads"):
            setattr(self, name, int(getattr(self, name)))
        for name in ("reward_scale", "deadband", "trade_penalty", "learning_rate", "tau", "gamma", "holdout"):
            setattr(self, name, float(getattr(self, name)))
        lo, hi = self.position_range
        self.position_range = (float(lo), float(hi))
        self.net_arch = [int(x) for x in self.net_arch]
        if isinstance(self.ent_coef, str):
            s = self.ent_coef.strip()
            if s.startswith("auto"):
                self.ent_coef = s
            else:
                self.ent_coef = float(s)
        else:
            self.ent_coef = float(self.ent_coef)
        if isinstance(self.use_wandb, str):
            self.use_wandb = self.use_wandb.strip().lower() in ("1", "true", "yes", "oui")
        self.use_wandb = bool(self.use_wandb)
        self.reward = str(self.reward).strip()
        self.wandb_entity = str(self.wandb_entity)
        self.wandb_project = str(self.wandb_project)
        self.data_glob = str(self.data_glob)
        self.notes = "" if self.notes is None else str(self.notes)

    def validate(self) -> list[str]:
        """Liste des problèmes de la config (vide = OK). Messages en français."""
        errors = []
        if not RUN_NAME_RE.match(self.run_name):
            errors.append(f"Nom de run invalide : {RUN_NAME_RULES}.")
        if self.timesteps <= 0:
            errors.append("timesteps doit être > 0.")
        lo, hi = self.position_range
        if not lo < hi:
            errors.append("position_range : la borne basse doit être < la borne haute.")
        if self.episode_len < 10:
            errors.append("episode_len doit être >= 10.")
        if self.reward not in REWARD_MODES:
            errors.append(f"reward inconnue : {self.reward!r} (choix : {', '.join(REWARD_MODES)}).")
        if self.deadband < 0:
            errors.append("deadband doit être >= 0.")
        if self.trade_penalty < 0:
            errors.append("trade_penalty doit être >= 0.")
        if self.learning_rate <= 0:
            errors.append("learning_rate doit être > 0.")
        if self.batch_size <= 0 or self.buffer_size <= 0:
            errors.append("batch_size et buffer_size doivent être > 0.")
        if self.learning_starts < 0:
            errors.append("learning_starts doit être >= 0.")
        if not 0 < self.tau <= 1:
            errors.append("tau doit être dans ]0, 1].")
        if not 0 < self.gamma <= 1:
            errors.append("gamma doit être dans ]0, 1].")
        if isinstance(self.ent_coef, float) and self.ent_coef <= 0:
            errors.append("ent_coef doit être > 0 (ou 'auto').")
        if not self.net_arch or any(n <= 0 for n in self.net_arch):
            errors.append("net_arch doit être une liste d'entiers > 0, ex. [64, 64].")
        if self.eval_every < 0:
            errors.append("eval_every doit être >= 0 (0 = jamais).")
        holdout_ok = self.holdout == 0 or HOLDOUT_MIN <= self.holdout <= HOLDOUT_MAX
        if not holdout_ok:
            errors.append(f"holdout doit valoir 0 (pas de test) ou être entre {HOLDOUT_MIN:g} et {HOLDOUT_MAX:g} "
                          f"({HOLDOUT_MIN * 100:.0f} à {HOLDOUT_MAX * 100:.0f} % des données gardées pour le test).")
        if self.torch_threads <= 0:
            errors.append("torch_threads doit être > 0.")
        if not self.datasets():
            errors.append(f"Aucun dataset trouvé avec data_glob = {self.data_glob!r}.")
        elif holdout_ok and self.episode_len >= 10:
            # durée d'un épisode vs longueur des données (partie entraînement si test), part de test
            from .holdout import check
            errors.extend(check(self.datasets(), self.holdout, self.episode_len))
        return errors

    # ------------------------------------------------------------------
    def data_glob_abs(self) -> str:
        """data_glob résolu par rapport à la racine du repo (si relatif)."""
        p = Path(self.data_glob)
        return str(p if p.is_absolute() else REPO_ROOT / p)

    def datasets(self) -> list[str]:
        """Chemins des datasets, triés (même ordre que DATASETS dans le notebook)."""
        return sorted(glob.glob(self.data_glob_abs()))

    def test_start(self):
        """Date T (pandas.Timestamp) du début de la période test, commune à tous les datasets
        (None sans test). Calculée à partir des données (mise en cache), voir holdout.py."""
        if not self.holdout > 0:
            return None
        from .holdout import cutoff_date
        return cutoff_date(self.datasets(), self.holdout)

    def selection_part(self) -> str:
        """Données sur lesquelles on évalue PENDANT l'entraînement et on choisit le modèle
        (model / model_best) : tout l'historique, ou seulement la partie entraînement quand
        une partie test est gardée (le test ne doit jamais servir à choisir)."""
        return "train" if self.holdout > 0 else "full"

    def sac_params(self) -> dict:
        """Paramètres passés à SAC(...) (comme SAC_PARAMS dans le notebook)."""
        return dict(
            learning_rate=self.learning_rate,
            buffer_size=self.buffer_size,
            learning_starts=self.learning_starts,
            batch_size=self.batch_size,
            tau=self.tau,
            gamma=self.gamma,
            ent_coef=self.ent_coef,
            policy_kwargs=dict(net_arch=list(self.net_arch)),
        )

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["position_range"] = list(self.position_range)
        d["net_arch"] = list(self.net_arch)
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> "TrainConfig":
        """Construit une config depuis un dict ; les clés inconnues sont ignorées."""
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})

    def save(self, path) -> None:
        atomic_write_json(path, self.to_dict(), indent=2)

    @classmethod
    def load(cls, path) -> "TrainConfig":
        d = read_json(path)
        if d is None:
            raise FileNotFoundError(f"Config introuvable ou illisible : {path}")
        return cls.from_dict(d)
