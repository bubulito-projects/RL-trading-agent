"""Interface de l'agent SAC : lancer un entraînement et le suivre en direct.

Lancement (depuis la racine du repo) :

    .venv\\Scripts\\streamlit run app_sac.py

Pages :
- « Lancer un entraînement » (stan_sac_ui/page_launch.py) : formulaire + lancement en arrière-plan ;
- « Suivi en direct » (stan_sac_ui/page_monitor.py) : état, graphiques, résultat final, arrêt ;
- « Comparer les runs » (stan_sac_ui/page_compare.py) : tableau des runs, groupes de seeds, graphiques ;
- « Rejouer un modèle » (stan_sac_ui/page_replay.py) : un modèle sauvegardé sur un dataset complet.

L'entraînement tourne dans un processus séparé (python -m stan_sac.train) qui écrit dans
runs/<nom>/ ; l'app ne fait que lire ces fichiers, sauf : le replay (calculé dans l'app), « Nom et
note » du suivi (renomme le dossier, écrit run_name / notes dans config.json) et « Mettre à la
corbeille » (déplace le dossier dans runs/_corbeille/, ignoré par toutes les pages).
Tests : .venv\\Scripts\\python tests_ui\\test_app.py (puis test_compare.py et test_rename.py)
"""

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # data/*.pkl et runs/ sont relatifs à la racine du repo

st.set_page_config(
    page_title="Agent SAC — trading",
    page_icon=":material/candlestick_chart:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

pages = [
    st.Page("stan_sac_ui/page_launch.py", title="Lancer un entraînement", icon=":material/rocket_launch:"),
    st.Page("stan_sac_ui/page_monitor.py", title="Suivi en direct", icon=":material/monitoring:", default=True),
    st.Page("stan_sac_ui/page_compare.py", title="Comparer les runs", icon=":material/compare_arrows:"),
    st.Page("stan_sac_ui/page_replay.py", title="Rejouer un modèle", icon=":material/replay:"),
]
st.navigation(pages, position="top").run()
