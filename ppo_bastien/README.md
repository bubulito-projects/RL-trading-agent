# Agent PPO (Bastien Fredenucci)

**Meilleur score : 10 291**, en `portfolio_valuation` moyenne sur les 9 datasets, contre 3 530 pour le *buy & hold* (×2,9). Aucune faillite possible : l'agent n'emprunte pas (positions [0, 1]).

Run WandB : `ppo_v28`. La démarche complète est dans la section PPO du rapport WandB.

## Contenu du dossier

| Fichier | Rôle |
|---|---|
| `trading.ipynb` | Notebook complet : features, environnement, évaluation, entraînement PPO, visualisations, métriques de risque. |
| `config.json` | Tous les réglages de l'expérience. Ceux fournis sont ceux du modèle retenu (`ppo_v28`). |
| `modele/ppo_v28.zip` | Poids du modèle retenu (score 10 291). |

## Lancer

1. Mettre les 9 fichiers `.pkl` du sujet dans le dossier `data/` à la racine du dépôt.
2. Installer les paquets : `pip install -r requirements.txt tensorboard` (tensorboard sert au suivi de l'entraînement).
3. Être connecté à WandB (`wandb login`) : le notebook l'utilise pour nommer le run.
4. Ouvrir `ppo_bastien/trading.ipynb`, avec ce dossier comme répertoire courant.

**Vérifier le score sans réentraîner** (quelques minutes) : exécuter les parties 1 et 2 du notebook, puis :

```python
from stable_baselines3 import PPO
modele = PPO.load("modele/ppo_v28", device="cpu")
evaluate(lambda obs: int(modele.predict(obs, deterministic=True)[0]))
```

La moyenne affichée est 10 290,81.

**Réentraîner** : modifier `config.json` si besoin, puis exécuter tout le notebook. Avec la config fournie (1M pas), compter environ 1 h 20 sur CPU. Le run est envoyé dans WandB.

## Protocole d'évaluation

- Les contraintes du sujet sont respectées : portefeuille initial de 1 000, frais de 0,1 %, intérêts de 0,02/100/24 par heure.
- Chaque dataset est parcouru **en entier**, avec des actions déterministes.
- Score = moyenne des 9 `portfolio_valuation` finales.
- Le *buy & hold* (position 1 tenue du début à la fin) est calculé avec le même protocole : 3 530.

## Réglages du modèle retenu

- **Observation** : 9 indicateurs (rendements sur 1 h, 1 jour, 1 semaine, 1 mois ; RSI 14 ; MACD ; volatilité sur 1 jour et 1 semaine) + position actuelle.
- **Actions** : positions [0, 1] (cash ou tout investi), une décision toutes les 24 h.
- **Récompense** : log-rendement du portefeuille, log(V_t / V_t-1).
- **Entraînement** : PPO (Stable-Baselines3), 1M pas, 4 environnements en parallèle, épisodes de 6 mois tirés au hasard.

## Résultats principaux

| Run | Changement | Score |
|---|---|---|
| `ppo_v18` | positions [0, 1, 2], 500k pas, seed 0 | 9 578 |
| `ppo_v19` | idem, seed 1 | 1 656 (faillites) |
| `ppo_v22` | positions [0, 1, 2], 1M pas | 22 040 |
| `ppo_v26` / `ppo_v27` | positions [0, 1], 500k pas, seeds 0 / 1 | 4 848 / 4 421 |
| **`ppo_v28`** | **positions [0, 1], 1M pas** | **10 291** |
| `ppo_v29` | idem, entraîné avant 2025, testé sur 2025 | +16,1 % contre +8,3 % pour le *buy & hold* |

Le levier donne de plus gros scores, mais ils dépendent fortement de la seed. Le modèle retenu est l'agent sans levier, dont le résultat est stable d'une seed à l'autre.

Note : `ppo_v28` est marqué *Failed* dans WandB à cause d'une erreur de WandB à l'enregistrement final, après l'entraînement. L'évaluation a été refaite à partir du modèle sauvegardé.
