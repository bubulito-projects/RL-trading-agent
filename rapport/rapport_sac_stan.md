# Agent SAC : démarche, expériences et résultats

*Partie du rapport consacrée au modèle SAC (Stanislas Sassolas). Brouillon, à adapter une fois que le groupe aura choisi le modèle retenu pour le rendu.*

---

## 1. En bref

| | Score moyen (9 datasets) | Bat le *buy & hold* ? |
|---|---|---|
| *Buy & hold* (référence) | 3 328 | – |
| SAC à 100 000 pas (run 4), moyenne sur 3 seeds | **6 452 ± 1 963** | oui, avec chacune des 3 seeds |
| SAC à 300 000 pas (run 5, `stan_sac_1211_134859`, seed 0 seule) | **13 094** (modèle retenu : meilleur checkpoint) ; 11 262 (modèle de fin, sans sélection) | oui, sur les 9 datasets (les deux modèles) |

En quatre runs (trois corrections successives), l'agent passe de 591 (il se ruine en frais) à 6 452 en moyenne. Chaque correction répond à un défaut identifié lors du run précédent : trop de trades, puis un agent trop prudent, puis une exposition limitée. Un cinquième run, 3 fois plus long, atteint **11 262** en fin d'entraînement, contre 6 122 pour la même seed à 100 000 pas (×1,8). Son meilleur checkpoint, retenu, fait **13 094**, mais ce chiffre est choisi après coup sur les données du score, et le run 5 ne repose que sur une seed (section 4).

Ce qui est solide : hors DOGE, l'agent bat le *buy & hold* d'environ **+50 %** à 100 000 pas, de façon très régulière d'une seed à l'autre. Ce qui ne l'est pas : le résultat sur DOGE dépend surtout du hasard (de 444 à 37 426 selon la seed). Au run 4, une bonne partie du score vient du **levier** autorisé sur des marchés tous haussiers (voir section 6). Au run 5, l'agent fait environ 3 fois mieux qu'une position fixe de même exposition moyenne, mais seulement sur les données d'entraînement et avec une seule seed.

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
| Pas d'entraînement | 100 000 (runs 1 à 4), 300 000 (run 5) | ≈ 13 à 17 min sur CPU (Intel Core Ultra 5 125H), ≈ 60 min pour 300 000 pas |
| Réseaux (acteur, 2 critiques) | 2 couches de 64 neurones | 17 entrées ; 64×64 est ~3× plus rapide que le 256×256 par défaut, sans perte constatée |
| `learning_rate` | 3e-4 | défaut SB3 |
| `batch_size` / `buffer_size` | 256 / 200 000 | 256 : défaut SB3. 200 000 au lieu de 1 000 000 (défaut SB3) : assez pour 100 000 pas ; au-delà de 200 000 pas, les transitions les plus anciennes sont remplacées |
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
Actions **continues** : la position est comprise dans `[0, 1]` (sans emprunt) pour les runs 1 à 3, puis dans `[0, 2]` (levier jusqu'à ×2) pour les runs 4 et 5.

**Bande morte** (à partir du run 2) : si la position demandée s'écarte de moins de 0,10 de la position actuelle, la position n'est pas modifiée, ce qui évite une transaction et ses frais. Elle s'applique à l'entraînement comme à l'évaluation, puisque le sujet autorise à modifier l'action en sortie de l'algorithme.

### 3.4 Récompense
- **Rendement du portefeuille** (runs 1 et 2) : `log(V_t / V_{t-1})`. Sa somme sur un épisode vaut `log(V_final / V_initial)` : maximiser la récompense revient donc à maximiser la métrique.
- **Rendement par rapport au marché** (runs 3 à 5) : `log(V_t / V_{t-1}) − log(P_t / P_{t-1})`. La somme vaut `log(V_final / buy&hold_final)`. Rester en cash pendant une hausse est puni, sortir avant une baisse est récompensé, et être 100 % investi rapporte environ 0 : l'agent apprend à **battre le marché**.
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

**Hypothèse pour la suite :** 100 000 pas, c'est seulement une quinzaine d'épisodes d'un mois par dataset. L'agent n'a probablement pas fini d'apprendre.

### Run 5 : entraînement 3 fois plus long (300 000 pas)
*`stan_sac_1211_134859` (seed 0), ≈ 60 min d'entraînement.*

La configuration est exactement celle du run 4, seed 0 ; seul le nombre de pas change. La mémoire (*replay buffer*) reste à 200 000 transitions : au-delà de 200 000 pas, les plus anciennes sont remplacées. Le run est d'ailleurs **identique au run 4 jusqu'à 100 000 pas** : mêmes épisodes d'entraînement et mêmes évaluations (2 530 et 6 368). Les différences qui suivent viennent donc uniquement des 200 000 pas supplémentaires.

| Pas | 50 000 | 100 000 | 150 000 | 200 000 | 250 000 | 300 000 |
|---|---|---|---|---|---|---|
| Score | 2 530 | 6 368 | 5 924 | 6 413 | **13 094** | 10 145 |
| DOGE seul | 4 033 | 17 814 | 15 977 | 20 785 | 51 104 | 18 030 |
| Moyenne hors DOGE (8 datasets) | 2 342 | 4 937 | 4 667 | 4 616 | 8 343 | 9 160 |
| Datasets battus | 5/9 | 8/9 | 8/9 | 9/9 | 9/9 | 9/9 |
| Heures avec un trade (BTC) | 11,5 % | 5,6 % | 3,9 % | 3,8 % | 1,9 % | 2,4 % |

Deux modèles sont à considérer, et les deux battent le *buy & hold* sur les 9 datasets :
- le **modèle de fin d'entraînement** : **11 262** (3,4 fois le *buy & hold*), sans aucune sélection. À seed égale, le modèle de fin du run 4 faisait 6 122, soit un gain de ×1,8 ;
- le **meilleur checkpoint** (250 000 pas), retenu par le programme : **13 094** (3,9 fois le *buy & hold*).

| | BTC | DOGE | ETH | AAPL | CAC40 | EURUSD | Or | S&P500 | STOXX50 |
|---|---|---|---|---|---|---|---|---|---|
| Modèle de fin | 29 662 | 19 945 | 41 646 | 2 122 | 1 259 | 1 086 | 2 515 | 1 578 | 1 543 |
| Meilleur checkpoint | 20 228 | 51 104 | 37 197 | 2 088 | 1 153 | 1 077 | 2 156 | 1 515 | 1 330 |
| *Buy & hold* | 7 433 | 3 578 | 10 888 | 1 378 | 1 053 | 1 055 | 1 975 | 1 368 | 1 219 |

*Les chiffres par dataset du modèle de fin viennent d'une réévaluation de `model.zip` avec le même protocole, qui redonne exactement 11 262.*

- **Le gain ne vient pas que de DOGE.** Hors DOGE, l'agent passe de 4 937 à 100 000 pas à 10 176 avec le modèle de fin (8 343 au meilleur checkpoint), contre 3 296 pour le *buy & hold*. Il progresse surtout sur BTC et ETH ; sur les actifs classiques, le gain est plus modeste.
- **Le timing compte, sur ces données.** Une position fixe égale à la position moyenne de l'agent sur chaque dataset, tenue sans bouger, ne fait que 3 882 (exposition du modèle de fin) et 3 459 (exposition du meilleur checkpoint). Le modèle de fin fait donc environ 3 fois mieux. L'écart vient surtout des cryptos (de +215 % à +392 %) ; sur les actifs classiques, il va de 0 à +50 %.
- **L'agent trade beaucoup moins qu'au début** : sur BTC, de 11,5 % des heures à 50 000 pas à environ 2 % sur les deux derniers checkpoints (avec une légère remontée à 300 000 pas).
- **Sa position moyenne** va de 0,76 (CAC40) à 1,23 (EURUSD) au meilleur checkpoint, et de 0,93 à 1,57 avec le modèle de fin : il est en levier une bonne partie du temps, sans aller au maximum.
- **Aucune faillite** (portefeuille à 0), ni sur les 417 épisodes d'entraînement, ni à l'évaluation. Les chutes maximales restent fortes sur les cryptos : de −72 à −77 % au meilleur checkpoint, de −80 à −92 % avec le modèle de fin (−92 % sur DOGE).

Quatre réserves limitent la portée de ce résultat :
- **Le score varie énormément d'un checkpoint à l'autre, à cause des trois cryptos.** Entre 200 000 et 250 000 pas, il double (6 413 → 13 094) : la moitié de la hausse vient de DOGE, l'autre de BTC et ETH. Entre 250 000 et 300 000 pas, il retombe à 10 145 à cause de DOGE (51 104 → 18 030), alors que le checkpoint à 300 000 pas fait mieux sur 7 datasets sur 9. Les actifs classiques bougent peu.
- **Le 13 094 est optimiste.** C'est le meilleur de 7 modèles évalués (6 checkpoints et le modèle de fin), choisi sur les mêmes données que celles du score. DOGE pèse 43 % de ce score, contre 20 % pour le modèle de fin : choisir le meilleur checkpoint revient surtout à choisir le meilleur résultat sur DOGE.
- **Un seul pas d'apprentissage peut déplacer le score de plus de 1 000.** Le modèle de fin ne diffère du checkpoint à 300 000 pas que d'une mise à jour du réseau : Stable-Baselines3 en fait une dernière après la dernière évaluation intermédiaire. Il fait pourtant 11 262 au lieu de 10 145. La politique reste très sensible, surtout en levier sur les cryptos.
- **Une seule seed.** À 100 000 pas, les seeds allaient de 4 533 à 8 456 avec la même configuration. Il faudrait les seeds 1 et 2 à 300 000 pas pour confirmer le gain.

### Récapitulatif

| Run | Changement | Score (moyenne des 9 datasets, et des seeds s'il y en a plusieurs) |
|---|---|---|
| 1 | SAC de base, positions [0, 1] | 591 |
| 2 | + bande morte 0,10 et pénalité de trading 0,005 | 2 056 |
| 3 | + récompense relative au marché | 3 791 (3 seeds) |
| 4 | + levier, positions [0, 2] | **6 452** (3 seeds) |
| 5 | + 300 000 pas au lieu de 100 000 | **13 094** (meilleur checkpoint), 11 262 (modèle de fin) ; 1 seed |

*(Ajouter ici le run avec levier ×3 s'il est concluant.)*

---

## 5. Ce que l'agent a appris

En le rejouant sur chaque dataset avec l'application, on observe les comportements suivants :
- une **position de fond élevée** : environ 90 % au run 3, entre 0,9 et 1,3 en moyenne au run 4 et entre 0,76 et 1,57 au run 5 selon le dataset (en levier une bonne partie du temps) ;
- **peu de transactions** : de 0,5 à 11 % des heures selon l'actif au run 4, de 0,2 à 5 % au run 5 ;
- **des sorties et des réductions d'exposition courtes**, de quelques heures à quelques jours, plutôt que de grandes sorties de marché. L'agent n'a pas appris à éviter le krach de 2022 ;
- **un apport du timing variable selon l'actif.** À exposition égale (run 4, seed 0), il va de −11 % sur l'or à +17 % sur BTC, +31 % sur AAPL et +80 % sur ETH. Il est **très amplifié sur DOGE**, l'actif le plus volatil, dans un sens comme dans l'autre selon la seed.

---

## 6. Analyse critique

**Le levier explique une grande partie du score.** Une stratégie sans aucune intelligence, « acheter au début avec un levier fixe et ne plus toucher à rien », donne sur ces données :

| *Buy & hold* statique | ×1 | ×2 | ×3 | ×5 |
|---|---|---|---|---|
| Score moyen | 3 331 | 5 662 | 7 993 | 12 654 |

Aucun de ces portefeuilles ne fait faillite, car aucun actif n'est jamais descendu à plus de 19 % sous son prix de départ. La métrique du sujet récompense donc fortement la prise de risque sur une période haussière. Le score seul ne mesure pas la qualité de la stratégie : il faut aussi regarder le risque (les chutes maximales) et la comparaison **à exposition égale**.

Le run 5 nuance ce constat, sur les données d'entraînement. Une position fixe égale à la position moyenne de l'agent sur chaque dataset, tenue sans bouger, donne 3 882 ; le modèle de fin fait 11 262, près de 3 fois plus. Le timing de l'agent apporte donc de la valeur sur cet historique, surtout sur les cryptos. Le meilleur checkpoint (13 094) dépasse même le *buy & hold* ×5 statique, mais uniquement grâce à DOGE : hors DOGE, il reste nettement en dessous (8 343 contre 12 498). Rien ne montre encore que ce timing fonctionnerait sur des données jamais vues.

**DOGE domine la variance du score d'une seed à l'autre** : selon la seed, le résultat sur DOGE va de 444 à 37 426. Au sein du run 5, d'un checkpoint à l'autre, BTC et ETH varient autant que DOGE (BTC passe de 9 269 à 27 946 entre 200 000 et 300 000 pas). Une moyenne sur plusieurs seeds, et l'analyse hors DOGE, sont indispensables pour conclure.

---

## 7. Limites

- **Pas de jeu de test séparé.** Comme le demande le sujet, l'évaluation se fait sur les mêmes données que l'entraînement. Le score mesure donc l'adaptation à cet historique, pas la capacité à trader un marché inconnu. C'est le risque d'overfit souligné dans le sujet.
- **Le meilleur checkpoint est choisi sur les données d'évaluation**, ce qui rend le score retenu optimiste (run 5 : 13 094 contre 11 262 pour le modèle de fin).
- **Seulement 3 seeds pour les runs 3 et 4, et une seule pour les runs 1, 2 et 5**, faute de temps de calcul (environ 15 min par run de 100 000 pas sur CPU, 60 min pour 300 000).
- **Le budget d'entraînement reste court.** Les épisodes sont répartis presque également entre les datasets : à 300 000 pas (417 épisodes de 720 h, environ 46 par dataset), l'agent a vu à peine 0,7 fois l'historique de BTC, mais près de 10 fois celui d'AAPL. Le run 5 (une seule seed) suggère qu'à 100 000 pas, l'entraînement n'était pas terminé : le score ne dépasse nettement celui de 100 000 pas qu'à partir de 250 000 pas. Sans jeu de test, on ne peut pas dire si ce gain vient d'un meilleur apprentissage ou d'une meilleure adaptation à l'historique.
- **Les marchés sont tous haussiers sur la période :** les conclusions sur le levier ne tiendraient pas sur un marché baissier.
- Les données sont horaires, et sans information exogène (actualités, carnet d'ordres).

---

## 8. Pistes d'amélioration

1. **Des features à plus long terme** : tendance sur 1 semaine et 1 mois, distance au plus haut récent, ainsi qu'un `gamma` plus élevé (0,995), pour réduire l'exposition avant les grandes baisses plutôt que de les subir.
2. **Un ensemble de seeds** : moyenner les positions de plusieurs modèles pour réduire la variance, en particulier sur DOGE.
3. **Une validation sur des données jamais vues** : entraîner sur les 80 % premiers de chaque dataset, puis tester sur les 20 % finaux.
4. **Une étude risque/rendement selon le levier maximal** (×1, ×2, ×3, ×5), avec la chute maximale de chaque configuration.
5. **Confirmer l'effet d'un entraînement plus long** : relancer le run 5 avec d'autres seeds, puis essayer plus de 300 000 pas.

---

## 9. Reproductibilité

- Code : branche `sac-stan` du dépôt.
  - `sac_stan.ipynb` : le notebook complet ;
  - `stan_sac/` : la même logique sous forme de package ;
  - `app_sac.py` : l'interface.
- Lancer l'interface : `streamlit run app_sac.py`, puis la page « Lancer un entraînement ». Le bouton « Valeurs du notebook » et les réglages de chaque run (dans sa config WandB) permettent de reproduire chaque expérience. L'évaluation tous les 50 000 pas, qui détermine les checkpoints disponibles, n'est pas enregistrée dans la config WandB : c'est la valeur par défaut. Sur la même machine et avec les mêmes versions des bibliothèques, les résultats sont identiques à seed égale : le run 5 reproduit exactement le run 4 (seed 0) jusqu'à 100 000 pas.
- Runs WandB (projet `devenir-riche`) : `stan_sac_1204_1550`, `stan_sac_deadband`, `stan_sac_rendement_marche`, `stan_sac_seed1`, `stan_sac_seed2`, `stan_sac_levier2`, `stan_sac_levier2_seed1`, `stan_sac_levier2_seed2`, `stan_sac_1211_134859`.

## Références

- T. Haarnoja, A. Zhou, P. Abbeel, S. Levine, *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*, ICML 2018.
- A. Raffin et al., *Stable-Baselines3: Reliable Reinforcement Learning Implementations*, JMLR 2021.
- Gym Trading Env : https://gym-trading-env.readthedocs.io (fork `gym-trading-env-continuous` fourni par le cours).
- J. W. Wilder, *New Concepts in Technical Trading Systems*, 1978 (RSI) ; G. Appel, MACD.
