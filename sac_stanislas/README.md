# Agent SAC (Stanislas Sassolas)

**Meilleur score : 13 094**, en `portfolio_valuation` moyenne sur les 9 datasets, contre 3 328 pour le *buy & hold* (×3,9). Aucune faillite. Le modèle de fin d'entraînement, sans sélection de checkpoint, fait 11 262.

## Contenu du dossier

| Fichier | Rôle |
|---|---|
| `sac_stan.ipynb` | Notebook complet et autonome : features, environnements, évaluation, entraînement SAC, rejeu de l'agent. Ses réglages par défaut sont ceux du meilleur run. |
| `modele/stan_sac_1211_134859_best.zip` | Poids du modèle retenu (score 13 094). |

## Lancer

1. Mettre les 9 fichiers `.pkl` du sujet dans le dossier `data/` à la racine du dépôt.
2. Installer les paquets : `pip install -r requirements.txt matplotlib` (matplotlib sert au rejeu, partie 7).
3. Ouvrir `sac_stanislas/sac_stan.ipynb`, avec ce dossier comme répertoire courant.

**Vérifier le score sans réentraîner** (quelques minutes) : exécuter les parties 1 à 4, puis :

```python
modele = SAC.load("modele/stan_sac_1211_134859_best", device="cpu")
evaluate(lambda obs: modele.predict(obs, deterministic=True)[0])
```

La moyenne affichée est 13 094,11.

**Réentraîner** : exécuter tout le notebook, ce qui prend environ 1 h sur CPU. Mettre `USE_WANDB = False` pour ne rien envoyer dans WandB.

## Protocole d'évaluation

- Les contraintes du sujet sont respectées : portefeuille initial de 1 000, frais de 0,1 %, intérêts de 0,02/100/24 par heure.
- Chaque dataset est parcouru **en entier** (`TradingEnv`), en partant de 100 % cash, avec des actions déterministes. Les ~170 premières heures servent à initialiser les indicateurs glissants.
- Score = moyenne des 9 `portfolio_valuation` finales.
- Le *buy & hold* (position 1 tenue du début à la fin) est calculé avec le même protocole : 3 328.

## Démarche : 5 runs, un changement à la fois

| Run | Changement | Pourquoi | Score |
|---|---|---|---|
| 1 | SAC de base, positions [0, 1], récompense = log-rendement du portefeuille | Point de départ | 591 : l'agent change de position 92 % des heures et les frais le ruinent |
| 2 | + bande morte de 0,10 et pénalité de trading de 0,005 | Rendre le coût des trades visible, empêcher les micro-ajustements | 2 056 : plus de frais inutiles, mais l'agent n'est investi qu'à 23 % |
| 3 | + récompense relative au marché (`excess_return`) | Punir le cash quand le marché monte | 3 791 (3 seeds) : investi à environ 90 %, bat le *buy & hold* |
| 4 | + levier, positions [0, 2] | L'agent est presque toujours investi à fond sur des marchés haussiers | 6 452 (3 seeds) |
| 5 | + 300 000 pas d'entraînement au lieu de 100 000 | À 100 000 pas, l'agent n'a vu qu'une quinzaine d'épisodes d'un mois par dataset | **13 094** (meilleur checkpoint), 11 262 (modèle de fin), 1 seed |

## Choix principaux

- **SAC** (Stable-Baselines3) : il gère nativement les actions continues, donc l'action est directement la position. Il est off-policy (il réutilise ses expériences passées) et règle lui-même son exploration (entropie).
- **17 entrées** : 15 features plus la position demandée et la position réelle, fournies par l'environnement.
  - Les features : rendements sur 1 h, 6 h, 24 h et 72 h, volatilité, écart aux moyennes mobiles, RSI, MACD, amplitude de la bougie, volume, heure de la journée.
  - Elles sont calculées **uniquement sur le passé** et divisées par la volatilité de l'actif, pour que BTC et EURUSD soient comparables. Elles sont ensuite bornées dans [-5, 5].
  - La `feature_close` du notebook du sujet n'est pas utilisée : elle est normalisée avec tout l'historique, donc avec le futur.
- **Épisodes d'entraînement d'un mois** (720 h), tirés au hasard parmi les 9 datasets.
- **Bande morte** : un changement de position de moins de 0,10 est ignoré, ce qui évite une transaction et ses frais. Elle s'applique aussi à l'évaluation, puisque le sujet autorise à modifier l'action en sortie de l'algorithme.
- **Hyperparamètres** : `learning_rate` 3e-4, `gamma` 0,99, `batch_size` 256, `buffer_size` 200 000, réseaux de 64×64, `ent_coef` automatique, récompense multipliée par 100. L'évaluation sur les 9 datasets a lieu tous les 50 000 pas, et le meilleur checkpoint est conservé.

## Résultat du modèle retenu

| | BTC | DOGE | ETH | AAPL | CAC40 | EURUSD | Or | S&P500 | STOXX50 |
|---|---|---|---|---|---|---|---|---|---|
| Agent | 20 228 | 51 104 | 37 197 | 2 088 | 1 153 | 1 077 | 2 156 | 1 515 | 1 330 |
| *Buy & hold* | 7 433 | 3 578 | 10 888 | 1 378 | 1 053 | 1 055 | 1 975 | 1 368 | 1 219 |

L'agent bat le *buy & hold* sur les 9 datasets, sans faillite. Il trade peu (de 0,2 à 4,4 % des heures) et sa position moyenne va de 0,76 à 1,23 selon le dataset.

## À garder en tête

- Comme le demande le sujet, l'évaluation se fait sur les mêmes données que l'entraînement. Le score mesure donc l'adaptation à cet historique, pas la capacité à trader un marché inconnu.
- Le 13 094 est le meilleur des checkpoints, choisi sur ces mêmes données : il est optimiste. Le modèle de fin d'entraînement fait 11 262.
- Il n'y a qu'une seed à 300 000 pas. À 100 000 pas, la même configuration allait de 4 533 à 8 456 selon la seed.
- DOGE pèse à lui seul 43 % du score.
- Le levier a un coût en risque : les chutes maximales vont de −72 à −77 % sur les cryptos.

## Pour aller plus loin

- Rapport détaillé : `rapport/rapport_sac_stan.md` sur la branche [`sac-stan`](https://github.com/bubulito-projects/RL-trading-agent/tree/sac-stan). Cette branche contient aussi l'application Streamlit qui a servi à lancer et suivre les runs ; elle n'est pas nécessaire ici.
- Runs WandB (projet `devenir-riche`) : `stan_sac_1211_134859` pour le meilleur run, et `stan_sac_1204_1550`, `stan_sac_deadband`, `stan_sac_rendement_marche`, `stan_sac_levier2*` pour les étapes précédentes.
