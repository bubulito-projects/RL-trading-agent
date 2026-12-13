# Toutes les combinaisons d'hyperparamètres testées (162), dans un ordre mélangé.
import itertools
import random

# Valeurs testées pour chaque réglage
ESPACE = {
    "penalite_changement": [0.003, 0.005, 0.0075],
    "gamma": [0.9, 0.99, 0.999],
    "learning_rate": [3e-5, 1e-4, 1e-3],
    "exploration_final_eps": [0.005, 0.02, 0.05],
    "positions": ["sans_emprunt", "emprunts"],
}

# Sans emprunt : 0 à 1 ; avec emprunts : -1 (parie sur la baisse) à 2 (levier)
POSITIONS = {
    "sans_emprunt": [0, 0.5, 1],
    "emprunts": [-1, 0, 0.5, 1, 2],
}


# Nom d'une combinaison, ex. p0.005_g0.99_lr0.0001_eps0.02_emprunts
def nom_de(p, g, lr, eps, pos) -> str:
    return f"p{p:g}_g{g:g}_lr{lr:g}_eps{eps:g}_{pos}"


# Génère les 162 combinaisons
COMBINAISONS = {}
for p, g, lr, eps, pos in itertools.product(*ESPACE.values()):
    COMBINAISONS[nom_de(p, g, lr, eps, pos)] = {
        "penalite_changement": p,
        "gamma": g,
        "learning_rate": lr,
        "exploration_final_eps": eps,
        "positions": POSITIONS[pos],
    }

# Combinaison identique à BASE, déjà faite (justine_penalite_0.005)
DEJA_FAIT = {nom_de(0.005, 0.99, 1e-4, 0.02, "sans_emprunt")}

# Ordre mélangé, toujours le même : on peut s'arrêter et reprendre
ORDRE = [nom for nom in COMBINAISONS if nom not in DEJA_FAIT]
random.Random(0).shuffle(ORDRE)


# Combinaisons pas encore lancées dans WandB
def restantes(noms_runs_existants) -> list:
    existants = set(noms_runs_existants)
    return [nom for nom in ORDRE if f"justine_{nom}" not in existants]
