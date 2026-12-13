# Agent DQN de trading : entraînement, évaluation et envoi des résultats à WandB.
from __future__ import annotations

import glob
import os
import re

import gymnasium as gym
import gym_trading_env  # nécessaire : déclare les environnements de trading
import numpy as np
import pandas as pd
import wandb
from gym_trading_env.wrapper import DiscreteActionsWrapper
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

import hyperparametres_dqn as hp


# Projet WandB du groupe et préfixe de mes runs
PROJECT = "devenir-riche"
ENTITY = "louis-vincent-juju-le-tigre-bastien"
RUN_PREFIX = "justine_"
# Chemins : données à la racine du projet, modèles et images dans dqn/
DOSSIER_DQN = os.path.dirname(os.path.abspath(__file__))
DOSSIER_PROJET = os.path.dirname(DOSSIER_DQN)
DATASET_GLOB = os.path.join(DOSSIER_PROJET, "data", "*.pkl")
MODELS_DIR = os.path.join(DOSSIER_DQN, "models")

# Règles imposées par le sujet : 1000 € au départ, 0,1 % de frais, intérêts d'emprunt
ARGENT_DE_DEPART = 1_000
FRAIS = 0.1 / 100
INTERETS = 0.02 / 100 / 24


# Calcule les 6 features que voit l'agent (variations, écarts à la moyenne, agitation)
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_index().dropna().drop_duplicates().copy()
    prix = df["close"]

    features = pd.DataFrame(index=df.index)
    features["feature_variation_1"] = prix / prix.shift(1) - 1
    features["feature_variation_24"] = prix / prix.shift(24) - 1
    features["feature_variation_168"] = prix / prix.shift(168) - 1
    features["feature_ecart_moyenne_24"] = prix / prix.rolling(24).mean() - 1
    features["feature_ecart_moyenne_168"] = prix / prix.rolling(168).mean() - 1
    features["feature_agitation_24"] = features["feature_variation_1"].rolling(24).std()

    features = (features - features.mean()) / features.std()
    features = features.clip(-5, 5)

    df = pd.concat([df, features], axis=1)
    return df.dropna()


# Récompense = gain du portefeuille - pénalité à chaque changement de position
def creer_recompense(penalite_changement: float):
    def recompense(history):
        gain = np.log(history["portfolio_valuation", -1] / history["portfolio_valuation", -2])
        changement = abs(history["position", -1] - history["position", -2])
        return gain - penalite_changement * changement
    return recompense


# Crée le marché simulé (règles du sujet + actions discrètes)
def make_env(config: dict, dataset_dir: str = DATASET_GLOB):
    env = gym.make(
        "MultiDatasetTradingEnv",
        dataset_dir=dataset_dir,
        preprocess=preprocess,
        reward_function=creer_recompense(config["penalite_changement"]),
        initial_position=0,
        portfolio_initial_value=ARGENT_DE_DEPART,
        trading_fees=FRAIS,
        borrow_interest_rate=INTERETS,
        verbose=0,
    )
    return DiscreteActionsWrapper(env, positions=config["positions"])


# Fait jouer l'agent sur un fichier entier et résume ce qu'il a fait
def jouer_un_fichier(policy, path: str, config: dict) -> dict:
    env = make_env(config, dataset_dir=path)
    try:
        obs, _ = env.reset()
        done = False
        while not done:
            action = int(np.asarray(policy(obs)).item())
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

        histo = env.unwrapped.historical_info
        valeurs = np.asarray(histo["portfolio_valuation"], dtype=float)
        toutes_positions = np.asarray(histo["position"], dtype=float)
        positions = toutes_positions[1:]
        prix = np.asarray(histo["data_close"], dtype=float)

        return {
            "dataset": env.unwrapped.name,
            "arrivee": float(valeurs[-1]),
            "temps_par_position": {
                p: float(np.mean(positions == p) * 100) for p in config["positions"]
            },
            "nb_changements": int(np.sum(positions[1:] != positions[:-1])
                                  + (positions[0] != 0)),
            "valeurs": valeurs,
            "marche": ARGENT_DE_DEPART * prix / prix[0],
            "positions": toutes_positions,
        }
    finally:
        env.close()


# Réduit les courbes à quelques points pour les graphiques
def resumer_courbes(r: dict, nb_points: int = 1_000) -> dict:
    tranches = np.array_split(np.arange(len(r["valeurs"])), min(nb_points, len(r["valeurs"])))
    return {
        "heures": [int(t[-1]) for t in tranches],
        "portefeuille": [float(r["valeurs"][t[-1]]) for t in tranches],
        "marche": [float(r["marche"][t[-1]]) for t in tranches],
        "position": [float(r["positions"][t].mean()) for t in tranches],
    }


# Fait jouer l'agent sans hasard sur les 9 fichiers
def evaluer(policy, config: dict) -> dict:
    paths = sorted(glob.glob(DATASET_GLOB))
    if not paths:
        raise FileNotFoundError(f"Aucun fichier trouvé avec {DATASET_GLOB!r}")
    resultats = {}
    for path in paths:
        r = jouer_un_fichier(policy, path, config)
        resultats[r["dataset"]] = r
    return resultats


# Score du projet : moyenne des montants d'arrivée
def score(resultats: dict) -> float:
    return float(np.mean([r["arrivee"] for r in resultats.values()]))


# Tableau des résultats : une ligne par fichier
def tableau_resultats(resultats: dict, config: dict) -> pd.DataFrame:
    lignes = []
    for nom, r in resultats.items():
        ligne = {
            "dataset": nom.replace(".pkl", ""),
            "depart": ARGENT_DE_DEPART,
            "arrivee": r["arrivee"],
            "gain_euros": r["arrivee"] - ARGENT_DE_DEPART,
            "gain_pct": (r["arrivee"] / ARGENT_DE_DEPART - 1) * 100,
            "nb_changements": r["nb_changements"],
        }
        for p in config["positions"]:
            ligne[f"temps_a_{p}_pct"] = r["temps_par_position"][p]
        lignes.append(ligne)
    return pd.DataFrame(lignes).set_index("dataset")


# Affiche le tableau et le score à la fin d'un run
def afficher_resultats(nom_run: str, resultats: dict, config: dict) -> None:
    df = tableau_resultats(resultats, config)
    positions = config["positions"]
    print()
    print("=" * 78)
    print(f"RÉSULTATS {nom_run}  —  départ : {ARGENT_DE_DEPART} € par fichier")
    print("=" * 78)
    print(f"{'fichier':24s} {'arrivée':>9s} {'gain':>9s} {'changements':>12s}"
          f"   temps à {' / '.join(str(p) for p in positions)}")
    for nom, l in df.iterrows():
        temps = " / ".join(f"{l[f'temps_a_{p}_pct']:3.0f}%" for p in positions)
        print(f"{nom:24s} {l.arrivee:8.0f}€ {l.gain_pct:+8.1f}% {int(l.nb_changements):12d}   {temps}")
    print("-" * 78)
    s = score(resultats)
    print(f"SCORE (moyenne des arrivées) : {s:.1f} €  "
          f"soit {s - ARGENT_DE_DEPART:+.1f} € ({(s / ARGENT_DE_DEPART - 1) * 100:+.1f} %) "
          f"par rapport aux {ARGENT_DE_DEPART} € de départ")
    print("=" * 78)


# Affiche et envoie à WandB ce qui se passe pendant l'entraînement
class SuiviEntrainement(BaseCallback):
    def __init__(self, log_every: int = 1_000):
        super().__init__()
        self.log_every = log_every
        self.n_episodes = 0
        self.fichier_en_cours = None

    def _nom_fichier(self) -> str:
        return self.training_env.envs[0].unwrapped.name

    def _on_training_start(self) -> None:
        self.fichier_en_cours = self._nom_fichier()

    # Appelé à chaque pas : fin de fichier, part de hasard, loss
    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.n_episodes += 1
                arrivee = float(info["portfolio_valuation"])
                hasard = float(self.model.exploration_rate) * 100
                wandb.log({
                    "train/timesteps": self.num_timesteps,
                    "train/episode": self.n_episodes,
                    "train/arrivee_episode": arrivee,
                })
                print(f"  fichier n°{self.n_episodes} ({self.fichier_en_cours}) : "
                      f"{ARGENT_DE_DEPART} € -> {arrivee:.0f} €   "
                      f"[{hasard:.0f} % d'actions au hasard]")
                self.fichier_en_cours = self._nom_fichier()

        if self.num_timesteps % self.log_every == 0:
            metrics = {
                "train/timesteps": self.num_timesteps,
                "train/exploration_rate": float(self.model.exploration_rate),
            }
            loss = self.logger.name_to_value.get("train/loss")
            if loss is not None:
                metrics["train/loss"] = float(loss)
            wandb.log(metrics)
        if self.num_timesteps % 50_000 == 0:
            print(f"Entraînement : {self.num_timesteps:,} / {self.model._total_timesteps:,} pas")
        return True


# Nom du run : justine_<expérience> (+ _2, _3 si le nom est déjà pris)
def nom_du_run(experience: str) -> str:
    nom = f"{RUN_PREFIX}{experience}"
    try:
        existants = {r.name for r in wandb.Api().runs(f"{ENTITY}/{PROJECT}")}
    except Exception as exc:
        raise RuntimeError(
            "Impossible de lire les runs WandB pour choisir le nom du run. "
            "Vérifie la connexion (wandb login) puis relance."
        ) from exc
    if nom not in existants:
        return nom
    numeros = [int(m.group(1)) for n in existants
               if (m := re.fullmatch(rf"{re.escape(nom)}_(\d+)", n))]
    return f"{nom}_{max(numeros, default=1) + 1}"


# Ce qui change par rapport à BASE (affiché dans WandB)
def decrire_changements(experience: str) -> str:
    changements = hp.EXPERIENCES[experience]
    if not changements:
        return "réglages de base"
    return ", ".join(f"{k} = {v} (base : {hp.BASE[k]})" for k, v in changements.items())


# Le bouton principal : entraîne, sauvegarde, évalue, envoie à WandB
def train(experience: str = "base", notes: str | None = None) -> dict:
    config = hp.config_de(experience)
    run = wandb.init(
        entity=ENTITY,
        project=PROJECT,
        name=nom_du_run(experience),
        notes=notes or decrire_changements(experience),
        config={**config, "experience": experience},
    )
    wandb.define_metric("train/timesteps")
    wandb.define_metric("train/*", step_metric="train/timesteps")

    env = make_env(config)
    try:
        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=config["learning_rate"],
            gamma=config["gamma"],
            buffer_size=config["buffer_size"],
            learning_starts=config["learning_starts"],
            exploration_fraction=config["exploration_fraction"],
            exploration_final_eps=config["exploration_final_eps"],
            target_update_interval=config["target_update_interval"],
            seed=config["seed"],
            verbose=0,
        )
        print(f"{run.name} ({decrire_changements(experience)})")
        print(f"Entraînement sur {config['total_timesteps']:,} pas...")
        model.learn(total_timesteps=config["total_timesteps"],
                    callback=SuiviEntrainement())

        os.makedirs(MODELS_DIR, exist_ok=True)
        model_path = os.path.join(MODELS_DIR, f"{run.name}.zip")
        model.save(model_path)

        print(f"Modèle sauvegardé : {model_path}")

        print("Évaluation sur les 9 fichiers...")
        resultats = evaluer(lambda obs: model.predict(obs, deterministic=True)[0], config)
        envoyer_a_wandb(run, resultats, config)
        afficher_resultats(run.name, resultats, config)
        return {"run_name": run.name, "model_path": model_path, "score": score(resultats),
                "tableau": tableau_resultats(resultats, config), "resultats": resultats}
    finally:
        env.close()
        run.finish()


# Dossier et couleurs des graphiques
DOSSIER_GRAPHIQUES = os.path.join(DOSSIER_DQN, "graphiques")

BLEU = "#1f6fb4"
GRIS = "#8a8a8a"


# Dessine les 2 images : moyenne au fil du temps + arrivée par fichier
def creer_graphiques(nom_run: str, resultats: dict, config: dict) -> list:
    try:
        from matplotlib.figure import Figure
    except ImportError:
        print("⚠️ matplotlib n'est pas installé : pas de graphiques. "
              "Installe-le avec : pip install matplotlib")
        return []
    os.makedirs(DOSSIER_GRAPHIQUES, exist_ok=True)
    chemins = []

    courbes = [resumer_courbes(r, nb_points=200) for r in resultats.values()]
    x = [(i + 1) / 2 for i in range(200)]
    agent = np.mean([c["portefeuille"] for c in courbes], axis=0)
    marche = np.mean([c["marche"] for c in courbes], axis=0)
    position = np.mean([c["position"] for c in courbes], axis=0)

    fig = Figure(figsize=(11, 8), dpi=110)
    haut, bas = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    fig.suptitle(f"{nom_run} — moyenne des 9 fichiers (départ : {ARGENT_DE_DEPART} €)",
                 fontsize=15, fontweight="bold")

    haut.plot(x, marche, color=GRIS, lw=2, ls="--",
              label="Marché : 1000 € investis au départ, sans jamais bouger")
    haut.plot(x, agent, color=BLEU, lw=2.5, label="Mon agent")
    haut.axhline(ARGENT_DE_DEPART, color="black", lw=1, ls=":")
    haut.text(1, ARGENT_DE_DEPART, " départ 1000 €", va="bottom", fontsize=10)
    for valeur, couleur in [(agent[-1], BLEU), (marche[-1], GRIS)]:
        haut.annotate(f"{valeur:,.0f} €".replace(",", " "), (100, valeur),
                      xytext=(6, 0), textcoords="offset points", va="center",
                      color=couleur, fontsize=12, fontweight="bold")
    haut.set_ylabel("Valeur du portefeuille (€)", fontsize=12)
    haut.set_title("Combien vaut mon portefeuille au fil du temps ?", fontsize=12, loc="left")
    haut.legend(loc="upper left", fontsize=11)
    haut.grid(alpha=0.3)

    bas.fill_between(x, 0, position, color=BLEU, alpha=0.3)
    bas.plot(x, position, color=BLEU, lw=2)
    bas.set_ylim(min(config["positions"]) - 0.05, max(config["positions"]) + 0.05)
    bas.set_yticks(config["positions"])
    bas.axhline(0, color="black", lw=1)
    bas.set_ylabel("Part investie", fontsize=12)
    bas.set_title("À quel point l'agent est investi (0 = tout en cash, 1 = tout investi"
                  + (", 2 = levier, -1 = parie sur la baisse" if len(config["positions"]) > 3
                     else "") + ")", fontsize=12, loc="left")
    bas.set_xlabel("% du fichier parcouru (0 % = début, 100 % = fin)", fontsize=12)
    bas.set_xlim(0, 100)
    bas.grid(alpha=0.3)
    fig.tight_layout()
    chemin = os.path.join(DOSSIER_GRAPHIQUES, f"{nom_run}_1_moyenne.png")
    fig.savefig(chemin)
    chemins.append(chemin)

    noms = [n.replace(".pkl", "").replace("binance-", "").replace("yfinance-", "")
            .replace("-1h", "") for n in resultats]
    arr_agent = [r["arrivee"] for r in resultats.values()]
    arr_marche = [float(r["marche"][-1]) for r in resultats.values()]
    y = np.arange(len(noms))

    fig = Figure(figsize=(11, 7), dpi=110)
    ax = fig.subplots()
    ax.barh(y + 0.2, arr_agent, height=0.4, color=BLEU, label="Mon agent")
    ax.barh(y - 0.2, arr_marche, height=0.4, color=GRIS, label="Marché (sans rien faire)")
    for yi, a_, m_ in zip(y, arr_agent, arr_marche):
        ax.text(a_, yi + 0.2, f" {a_:,.0f} €".replace(",", " "), va="center", fontsize=10,
                color=BLEU, fontweight="bold")
        ax.text(m_, yi - 0.2, f" {m_:,.0f} €".replace(",", " "), va="center", fontsize=10,
                color=GRIS)
    ax.axvline(ARGENT_DE_DEPART, color="black", lw=1, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels(noms, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, max(arr_agent + arr_marche) * 1.15)
    ax.set_xlabel("Montant à la fin du fichier (€) — trait pointillé = 1000 € de départ",
                  fontsize=11)
    ax.set_title(f"{nom_run} — arrivée par fichier (score = {score(resultats):,.0f} €)"
                 .replace(",", " "), fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    chemin = os.path.join(DOSSIER_GRAPHIQUES, f"{nom_run}_2_par_fichier.png")
    fig.savefig(chemin)
    chemins.append(chemin)
    return chemins


# Envoie le score, le tableau et les 2 images dans WandB
def envoyer_a_wandb(run, resultats: dict, config: dict) -> None:
    s = score(resultats)
    run.summary["portfolio_valuation"] = s
    run.summary["gain_pct"] = (s / ARGENT_DE_DEPART - 1) * 100
    for nom, r in resultats.items():
        run.summary[f"arrivee/{nom}"] = r["arrivee"]
    a_envoyer = {"evaluation/tableau": wandb.Table(
        dataframe=tableau_resultats(resultats, config).reset_index())}
    for chemin in creer_graphiques(run.name, resultats, config):
        cle = "1_moyenne" if chemin.endswith("_1_moyenne.png") else "2_par_fichier"
        a_envoyer[f"graphiques/{cle}"] = wandb.Image(chemin)
    run.log(a_envoyer)


# Rejoue un modèle déjà entraîné sans le réentraîner (utile pour le rendu)
def reevaluer(nom_run: str, experience: str, run_id: str | None = None) -> dict:
    config = hp.config_de(experience)
    chemin = os.path.join(MODELS_DIR, f"{nom_run}.zip")
    if not os.path.exists(chemin):
        chemin = os.path.join(MODELS_DIR, nom_run)
    model = DQN.load(chemin)
    print(f"Évaluation de {nom_run} sur les 9 fichiers...")
    resultats = evaluer(lambda obs: model.predict(obs, deterministic=True)[0], config)
    if run_id is not None:
        run = wandb.init(entity=ENTITY, project=PROJECT, id=run_id, resume="must")
        try:
            envoyer_a_wandb(run, resultats, config)
        finally:
            run.finish()
    afficher_resultats(nom_run, resultats, config)
    return {"run_name": nom_run, "score": score(resultats), "resultats": resultats,
            "tableau": tableau_resultats(resultats, config)}
