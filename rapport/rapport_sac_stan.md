# Agent SAC : démarche, expériences et résultats

*Partie du rapport consacrée au modèle SAC (Stanislas Sassolas). Brouillon, à adapter une fois que le groupe aura choisi le modèle retenu pour le rendu.*

---

## 1. En bref

| | Score moyen (9 datasets) | Bat le *buy & hold* ? |
|---|---|---|
| *Buy & hold* (référence) | 3 328 | – |
| Meilleur run SAC (`stan_sac_levier2_seed1`) | **8 456** | oui, sur 6 datasets sur 9 |
| SAC final, moyenne sur 3 seeds | **6 452 ± 1 963** | oui, avec chacune des 3 seeds |

En quatre étapes, l'agent passe de 591 (il se ruine en frais) à 6 452 en moyenne. Chaque étape corrige un défaut identifié lors de la précédente : trop de trades, puis un agent trop prudent, puis une exposition limitée.

Ce qui est solide : hors DOGE, l'agent bat le *buy & hold* d'environ **+50 %**, de façon très régulière d'une seed à l'autre. Ce qui ne l'est pas : le résultat sur DOGE dépend surtout du hasard (de 444 à 37 426 selon la seed). Et une bonne partie du score vient du **levier** autorisé sur des marchés tous haussiers (voir section 6).

---

## 2. Cadre et protocole d'évaluation

- **Environnement** : `gym-trading-env-continuous` (le fork du cours), avec les contraintes du sujet : portefeuille initial de 1 000, frais de 0,1 % par transaction, intérêts d'emprunt de 0,02 % par jour (0,02/100/24 par pas d'une heure).
- **Données** : les 9 fichiers fournis, au pas horaire.
  - cryptos (Binance, 2020-2025) : BTCUSD, ETHUSD, DOGEEUR ;
  - actifs classiques (yfinance, 2023-2025) : AAPL, S&P500, CAC40, STOXX50, GOLDUSD, EURUSD.
- **Métrique** : la métrique du sujet, c'est-à-dire `portfolio_valuation` en fin de simulation, en **moyenne sur les 9 datasets**.
- **Protocole d'évaluation** : le même pour tous les runs, y compris la référence.
  - Chaque dataset est parcouru **en entier**, un fichier après l'autre (`TradingEnv`), en partant de 100 % cash, avec des actions **déterministes** (sans exploration).
  - Les 168 premières heures de chaque dataset servent à initialiser les indicateurs glissants.
  - On ne fait pas 9 épisodes de `MultiDatasetTradingEnv`. Nous avons constaté dans le code de l'environnement que le dataset chargé à la création est sauté au premier `reset` : 9 épisodes ne couvrent donc pas forcément les 9 datasets.
- **Référence *buy & hold*** : la position 1 est tenue du début à la fin, avec le même protocole. Elle donne **3 328** de moyenne :

| BTC | DOGE | ETH | AAPL | CAC40 | EURUSD | Or | S&P500 | STOXX50 |
|---|---|---|---|---|---|---|---|---|
| 7 433 | 3 578 | 10 888 | 1 378 | 1 053 | 1 055 | 1 975 | 1 368 | 1 219 |

Sur la période, **tous les actifs montent** (BTC ×7,4, ETH ×10,9). La référence est donc élevée, et la moyenne est dominée par les cryptos.

---

## 3. Méthode

### 3.1 Algorithme : SAC (*Soft Actor-Critic*)
Nous utilisons l'implémentation de Stable-Baselines3 (Haarnoja et al., 2018). Pourquoi SAC :
- il gère **nativement les actions continues**, ce qui correspond au mode par défaut de l'environnement : l'action est directement une position, par exemple 0,73 ;
- il est **off-policy** : il réutilise ses expériences passées (*replay buffer*), ce qui est économe en données ;
- sa **régularisation par l'entropie**, réglée automatiquement, maintient l'exploration au début de l'entraînement.

| Hyperparamètre | Valeur | Justification |
|---|---|---|
| Pas d'entraînement | 100 000 | ≈ 13 à 17 min sur CPU (Intel Core Ultra 5 125H) |
| Réseaux (acteur, 2 critiques) | 2 couches de 64 neurones | 17 entrées ; 64×64 est ~3× plus rapide que le 256×256 par défaut, sans perte constatée |
| `learning_rate` | 3e-4 | défaut SB3 |
| `batch_size` / `buffer_size` | 256 / 200 000 | défauts SB3 |
| `learning_starts` | 5 000 | actions aléatoires avant d'apprendre |
| `gamma` | 0,99 | horizon d'environ 100 h |
| `tau` | 0,005 | défaut SB3 |
| `ent_coef` | auto | entropie réglée par SAC |
| Durée d'un épisode d'entraînement | 720 h (1 mois), date et dataset tirés au hasard | des épisodes courts et variés plutôt qu'un seul épisode de 5 ans |
| Évaluations intermédiaires | tous les 50 000 pas | le meilleur checkpoint est conservé |

### 3.2 Observations (features)
L'agent reçoit **17 nombres** : 15 features calculées à partir des données OHLCV, plus les 2 features dynamiques de l'environnement (la position demandée et la position réelle).

| Famille | Features |
|---|---|
| Tendance | rendements log sur 1 h, 6 h, 24 h, 72 h, divisés par la volatilité attendue |
| Risque | volatilité 24 h / volatilité 1 semaine, niveau de volatilité |
| Moyennes mobiles | écart du prix à sa moyenne 24 h et 1 semaine (en unités de volatilité) |
| Momentum | RSI(14) ramené dans [-1, 1], MACD (12, 26, 9) et son histogramme, normalisés |
| Bougie | amplitude high−low relative à la volatilité |
| Volume | z-score glissant sur 1 semaine (vaut 0 pour CAC40, EURUSD et STOXX50, sans volume) |
| Calendrier | heure de la journée (sinus, cosinus) |

Trois choix de conception :
- **Aucune information future.** Toutes les features utilisent des fenêtres glissantes sur le passé. La `feature_close` du notebook d'exemple, normalisée avec la moyenne et l'écart-type de **tout** l'historique, utilise le futur ; nous ne l'utilisons pas.
- **Indépendance d'échelle.** Rendements et ratios sont divisés par la volatilité de l'actif, pour que BTC (environ 1 % de volatilité horaire) et EURUSD (environ 0,05 %) soient comparables et que l'agent puisse généraliser d'un actif à l'autre.
- **Clipping** dans [-5, 5], pour éviter les valeurs extrêmes.

### 3.3 Actions
Actions **continues** : la position est comprise dans `[0, 1]` (sans emprunt) pour les runs 1 à 3, puis dans `[0, 2]` (levier jusqu'à ×2) pour le run 4.

**Bande morte** (à partir du run 2) : si la position demandée s'écarte de moins de 0,10 de la position actuelle, la position n'est pas modifiée, ce qui évite une transaction et ses frais. Elle s'applique à l'entraînement comme à l'évaluation, puisque le sujet autorise à modifier l'action en sortie de l'algorithme.

### 3.4 Récompense
- **Rendement du portefeuille** (runs 1 et 2) : `log(V_t / V_{t-1})`. Sa somme sur un épisode vaut `log(V_final / V_initial)` : maximiser la récompense revient donc à maximiser la métrique.
- **Rendement par rapport au marché** (runs 3 et 4) : `log(V_t / V_{t-1}) − log(P_t / P_{t-1})`. La somme vaut `log(V_final / buy&hold_final)`. Rester en cash pendant une hausse est puni, sortir avant une baisse est récompensé, et être 100 % investi rapporte environ 0 : l'agent apprend à **battre le marché**.
- **Pénalité de trading** (à partir du run 2) : `− 0,005 × |Δposition|`, soit environ 5× les vrais frais, pour que le coût des transactions soit perçu pendant l'apprentissage.
- La récompense est multipliée par 100, car les log-rendements horaires (de l'ordre de 1e-3) sont trop petits pour les réseaux.

### 3.5 Outils
- **WandB** (projet `devenir-riche`) : les courbes d'entraînement, la configuration et les scores d'évaluation par dataset de chaque run.
- **Application Streamlit** (`app_sac.py`) : lancer un entraînement avec une configuration donnée, le suivre en direct (positions prises par l'agent, valeur du portefeuille face au *buy & hold*, évaluations), puis rejouer un modèle heure par heure sur un dataset complet.

---

## 4. Expériences

### Run 1 : SAC de base, l'agent se ruine en frais
*Notebook `sac_stan.ipynb`, run WandB `stan_sac_1204_1550`.*

| Score | BTC | ETH | DOGE | Heures avec un trade |
|---|---|---|---|---|
| **591** | 16 | 52 | 414 | **92 %** |

L'agent perd de l'argent partout, d'autant plus que le dataset est long. En le rejouant, on constate qu'il **change de position presque à chaque heure**, en échangeant environ 14 % du portefeuille à chaque fois. Sur BTC (46 000 heures), les frais seuls divisent le portefeuille par environ 600.

Le coût des transactions (0,014 % par heure en moyenne) est noyé dans le bruit des rendements horaires : l'agent ne l'apprend pas.

**Hypothèse pour la suite :** il faut rendre le coût des trades visible, et empêcher les micro-ajustements.

### Run 2 : bande morte et pénalité de trading
*`stan_sac_deadband`.*

| Score | Heures avec un trade | Position moyenne |
|---|---|---|
| **2 056** (×3,5) | 0,4 à 6,5 % | **23 %** |

Le problème des frais est réglé : l'agent ne trade presque plus pour rien, et il bat le *buy & hold* sur DOGE (5 130) et sur le CAC40.

Mais il reste **trop prudent** : investi à environ 23 % seulement, il rate l'essentiel de la hausse. Pourtant son **timing est bon**. Comparé à une stratégie qui garderait la même exposition moyenne sans jamais bouger, il fait **+35 %** en moyenne (2 056 contre 1 519), et jusqu'à +221 % sur DOGE.

**Hypothèse pour la suite :** la récompense « rendement du portefeuille » ne punit jamais le cash. Il faut une récompense qui pénalise le fait de rater une hausse.

### Run 3 : récompense relative au marché
*`stan_sac_rendement_marche` (seed 0), `stan_sac_seed1`, `stan_sac_seed2`.*

| | Seed 0 | Seed 1 | Seed 2 | Moyenne |
|---|---|---|---|---|
| Score | 4 346 | 2 879 | 4 148 | **3 791 ± 796** |
| Datasets battus | 3/9 | 3/9 | 5/9 | |
| Position moyenne | 91 % | 86 % | 90 % | |

L'agent s'investit désormais à environ 90 %, trade très peu (1 % des heures) et bat le *buy & hold* en moyenne (+14 %), avec 2 seeds sur 3 au-dessus.

- **Le comportement est stable d'une seed à l'autre.** AAPL et S&P500 sont battus avec chaque seed.
- **Le score ne l'est pas, à cause de DOGE** (14 849 / 1 960 / 10 025). Sans DOGE, l'agent fait à peu près comme le *buy & hold* : 3 033, 2 994 et 3 414, contre 3 296.

**Hypothèse pour la suite :** l'agent est presque toujours investi à fond sur des marchés haussiers. Lui permettre d'aller au-delà de 100 % devrait amplifier ses gains.

### Run 4 : levier jusqu'à ×2
*`stan_sac_levier2`, `stan_sac_levier2_seed1`, `stan_sac_levier2_seed2`.*

| | Seed 0 | Seed 1 | Seed 2 | Moyenne |
|---|---|---|---|---|
| Score | 6 368 | **8 456** | 4 533 | **6 452 ± 1 963** |
| Datasets battus | 8/9 | 6/9 | 8/9 | |
| Score sans DOGE | 4 937 | 4 835 | 5 044 | **≈ 4 940** (*buy & hold* : 3 296) |
| Faillites | 0 | 0 | 0 | |

Les 3 seeds battent le *buy & hold*, et la moyenne dépasse aussi un *buy & hold* ×2 permanent (environ 5 650). **Hors DOGE, le gain d'environ +50 % est très régulier** : moins de 5 % d'écart entre les seeds.

Le levier a un coût en risque :
- sur BTC et ETH, le portefeuille de l'agent (seed 0) a connu des chutes de **−80 %** en 2022, comparables à celles du *buy & hold* ;
- sur DOGE, la seed 2 finit à **444** (−88 %), en levier au mauvais moment ;
- l'agent n'a jamais fait faillite, mais il en est passé près.

### Récapitulatif

| Run | Changement | Score (moyenne) |
|---|---|---|
| 1 | SAC de base, positions [0, 1] | 591 |
| 2 | + bande morte 0,10 et pénalité de trading 0,005 | 2 056 |
| 3 | + récompense relative au marché | 3 791 (3 seeds) |
| 4 | + levier, positions [0, 2] | **6 452** (3 seeds) |

*(Ajouter ici le run avec levier ×3 s'il est concluant.)*

---

## 5. Ce que l'agent a appris

En le rejouant sur chaque dataset avec l'application, on observe les comportements suivants :
- une **position de fond élevée** : environ 90 % au run 3, et entre 0,9 et 1,3 en moyenne au run 4 (en levier une bonne partie du temps) ;
- **très peu de transactions** : de l'ordre de 1 à 4 % des heures ;
- **des sorties et des réductions d'exposition courtes**, de quelques heures à quelques jours, plutôt que de grandes sorties de marché. L'agent n'a pas appris à éviter le krach de 2022 ;
- **un apport du timing variable selon l'actif.** À exposition égale (run 4, seed 0), il va de −11 % sur l'or à +17 % sur BTC, +31 % sur AAPL et +80 % sur ETH. Il est **très amplifié sur DOGE**, l'actif le plus volatil, dans un sens comme dans l'autre selon la seed.

---

## 6. Analyse critique

**Le levier explique une grande partie du score.** Une stratégie sans aucune intelligence, « acheter au début avec un levier fixe et ne plus toucher à rien », donne sur ces données :

| *Buy & hold* statique | ×1 | ×2 | ×3 | ×5 |
|---|---|---|---|---|
| Score moyen | 3 331 | 5 662 | 7 993 | 12 654 |

Aucun de ces portefeuilles ne fait faillite, car aucun actif n'est jamais descendu à plus de 19 % sous son prix de départ. La métrique du sujet récompense donc fortement la prise de risque sur une période haussière. Le score seul ne mesure pas la qualité de la stratégie : il faut aussi regarder le risque (les chutes maximales) et la comparaison **à exposition égale**.

**DOGE domine la variance du score.** Selon la seed, le résultat sur DOGE va de 444 à 37 426. Une moyenne sur plusieurs seeds, et l'analyse hors DOGE, sont indispensables pour conclure.

---

## 7. Limites

- **Pas de jeu de test séparé.** Comme le demande le sujet, l'évaluation se fait sur les mêmes données que l'entraînement. Le score mesure donc l'adaptation à cet historique, pas la capacité à trader un marché inconnu. C'est le risque d'overfit souligné dans le sujet.
- **Seulement 3 seeds par configuration**, faute de temps de calcul (environ 15 min par run sur CPU).
- **Le budget d'entraînement est court** (100 000 pas, soit moins d'un passage sur les données).
- **Les marchés sont tous haussiers sur la période :** les conclusions sur le levier ne tiendraient pas sur un marché baissier.
- Les données sont horaires, et sans information exogène (actualités, carnet d'ordres).

---

## 8. Pistes d'amélioration

1. **Des features à plus long terme** : tendance sur 1 semaine et 1 mois, distance au plus haut récent, ainsi qu'un `gamma` plus élevé (0,995), pour réduire l'exposition avant les grandes baisses plutôt que de les subir.
2. **Un ensemble de seeds** : moyenner les positions de plusieurs modèles pour réduire la variance, en particulier sur DOGE.
3. **Une validation sur des données jamais vues** : entraîner sur les 80 % premiers de chaque dataset, puis tester sur les 20 % finaux.
4. **Une étude risque/rendement selon le levier maximal** (×1, ×2, ×3, ×5), avec la chute maximale de chaque configuration.

---

## 9. Reproductibilité

- Code : branche `sac-stan` du dépôt.
  - `sac_stan.ipynb` : le notebook complet ;
  - `stan_sac/` : la même logique sous forme de package ;
  - `app_sac.py` : l'interface.
- Lancer l'interface : `streamlit run app_sac.py`, puis la page « Lancer un entraînement ». Le bouton « Valeurs du notebook » et les réglages de chaque run (dans sa config WandB) permettent de reproduire chaque expérience. À seed égale, les résultats sont identiques.
- Runs WandB (projet `devenir-riche`) : `stan_sac_1204_1550`, `stan_sac_deadband`, `stan_sac_rendement_marche`, `stan_sac_seed1`, `stan_sac_seed2`, `stan_sac_levier2`, `stan_sac_levier2_seed1`, `stan_sac_levier2_seed2`.

## Références

- T. Haarnoja, A. Zhou, P. Abbeel, S. Levine, *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*, ICML 2018.
- A. Raffin et al., *Stable-Baselines3: Reliable Reinforcement Learning Implementations*, JMLR 2021.
- Gym Trading Env : https://gym-trading-env.readthedocs.io (fork `gym-trading-env-continuous` fourni par le cours).
- J. W. Wilder, *New Concepts in Technical Trading Systems*, 1978 (RSI) ; G. Appel, MACD.
