"""Agent SAC de Stanislas : entraînement en arrière-plan + suivi par l'app Streamlit.

Le package reprend à l'identique la logique du notebook ``sac_stan.ipynb``.

Modules
-------
- ``config``     : ``TrainConfig`` (tous les hyperparamètres d'un run) + chemins du repo ;
- ``features``   : ``preprocess(df)`` (features calculées uniquement sur le passé) ;
- ``envs``       : récompense, ``Deadband``, ``EpisodeRecorder``, ``ScaleReward``,
                   ``make_train_env``, ``make_eval_env`` ;
- ``evaluation`` : ``evaluate``, ``constant_policy``, ``buy_and_hold`` (avec cache), ``replay`` ;
- ``train``      : point d'entrée ``python -m stan_sac.train --run-dir runs/<nom>`` ;
- ``runs``       : fonctions utilisées par l'app (créer / lancer / lister / arrêter un run).

Ce fichier n'importe volontairement rien de lourd (torch, SB3, gym_trading_env) :
``import stan_sac.runs`` doit rester instantané pour l'app.
"""

__all__ = ["config", "features", "envs", "evaluation", "train", "runs", "io_utils"]
