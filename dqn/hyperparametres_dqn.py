# Réglages de base et liste des expériences (le run s'appelle justine_<nom>).
BASE = {
    # Actions possibles : part du portefeuille investie (0 = cash, 1 = tout investi)
    "positions": [0, 0.5, 1],
    # Nombre de pas d'entraînement (1 passage sur les 9 fichiers ≈ 171 000)
    "total_timesteps": 500_000,
    # Graine du hasard
    "seed": 42,
    # Taille des corrections du réseau
    "learning_rate": 1e-4,
    # Importance du futur (0.9 = prochaines heures, 0.99 = quelques jours)
    "gamma": 0.99,
    # Nombre de souvenirs gardés pour apprendre
    "buffer_size": 100_000,
    # Pas joués au hasard avant de commencer à apprendre
    "learning_starts": 10_000,
    # Part de l'entraînement pendant laquelle le hasard diminue
    "exploration_fraction": 0.2,
    # Part d'actions au hasard qui reste à la fin
    "exploration_final_eps": 0.02,
    # Tous les combien de pas on met à jour la copie stable du réseau
    "target_update_interval": 1_000,
    # Pénalité retirée de la récompense à chaque changement de position
    "penalite_changement": 0.005,
}

# Expériences : nom -> ce qui change par rapport à BASE
EXPERIENCES = {
    "base": {},
    # Pénalités testées : 0 -> 722 €, 0.001 -> 715 €, 0.005 -> 2908 €, 0.01 -> 1660 €
    "penalite_0.001": {"penalite_changement": 0.001},
    "penalite_0.005": {"penalite_changement": 0.005},
    "penalite_0.01": {"penalite_changement": 0.01},
}

from combinaisons_dqn import COMBINAISONS

# Ajoute les 161 combinaisons de combinaisons_dqn.py
EXPERIENCES.update(COMBINAISONS)

# Top 3 au score moyen, à vérifier avec les seeds 1 et 2
TOP_3 = [
    "p0.003_g0.9_lr0.0001_eps0.005_emprunts",
    "p0.005_g0.9_lr3e-05_eps0.005_sans_emprunt",
    "p0.003_g0.9_lr3e-05_eps0.02_emprunts",
]

# Les plus réguliers (gagnent sur presque tous les fichiers), aussi vérifiés avec 2 seeds
REGULIERS = [
    "p0.0075_g0.9_lr0.001_eps0.005_sans_emprunt",
    "p0.0075_g0.9_lr0.0001_eps0.02_sans_emprunt",
]

# Crée les expériences <combinaison>_seed1 et _seed2
for _nom in TOP_3 + REGULIERS:
    for _seed in (1, 2):
        EXPERIENCES[f"{_nom}_seed{_seed}"] = {**COMBINAISONS[_nom], "seed": _seed}


# Réglages complets d'une expérience = BASE + ce qui change
def config_de(experience: str) -> dict:
    if experience not in EXPERIENCES:
        raise KeyError(
            f"Expérience inconnue : {experience!r}. "
            f"Choix possibles : {', '.join(EXPERIENCES)}"
        )
    changements = EXPERIENCES[experience]
    inconnus = set(changements) - set(BASE)
    if inconnus:
        raise KeyError(f"Réglage(s) inconnu(s) dans {experience!r} : {inconnus} "
                       "(faute de frappe ?)")
    return {**BASE, **changements}
