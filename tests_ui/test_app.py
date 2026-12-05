"""Tests de l'app Streamlit (app_sac.py) avec streamlit.testing (AppTest).

À lancer depuis la racine du repo :

    .venv\\Scripts\\python tests_ui\\test_app.py

Crée un faux run runs/fake_demo (voir make_fake_run.py) dans différents états, vérifie que
chaque page s'affiche sans exception, puis supprime runs/fake_demo. Ne lance AUCUN vrai
entraînement (le lancement est simulé en remplaçant backend.launch).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests_ui"))
os.chdir(ROOT)

from streamlit.testing.v1 import AppTest  # noqa: E402

from make_fake_run import make_fake_run  # noqa: E402

APP = str(ROOT / "app_sac.py")  # AppTest résout les chemins relatifs depuis ce fichier
LAUNCH = "stan_sac_ui/page_launch.py"
MONITOR = "stan_sac_ui/page_monitor.py"
REPLAY = "stan_sac_ui/page_replay.py"
FAKE = "fake_demo"
TIMEOUT = 60


def texts(at: AppTest) -> str:
    """Tout le texte visible (markdown, titres, alertes, métriques...) en une chaîne."""
    out = []
    for coll in (at.title, at.header, at.subheader, at.markdown, at.caption, at.info, at.success,
                 at.warning, at.error, at.code):
        out += [str(e.value) for e in coll]
    out += [f"{m.label} {m.value}" for m in at.metric]
    return "\n".join(out)


def check_no_exception(at: AppTest, where: str) -> None:
    excs = [e.value for e in at.exception]
    assert not excs, f"{where} : exception(s) dans l'app : {excs}"


def monitor_app(run_name: str = FAKE) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["selected_run"] = run_name
    at.run(timeout=TIMEOUT)  # page par défaut = suivi
    return at


# ----------------------------------------------------------------------------- tests
def test_launch_page():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    at.switch_page(LAUNCH).run(timeout=TIMEOUT)
    check_no_exception(at, "page lancement")
    txt = texts(at)
    assert "Lancer un entraînement" in txt
    assert "Durée estimée" in txt
    labels = [b.label for b in at.button]
    assert "Lancer l'entraînement" in labels, labels
    assert at.number_input(key="cfg_timesteps").value == 100_000
    assert abs(at.slider(key="cfg_deadband").value - 0.10) < 1e-9
    # Préréglage « Test rapide » puis retour aux valeurs du notebook
    next(b for b in at.button if b.label == "Test rapide").click().run(timeout=TIMEOUT)
    check_no_exception(at, "page lancement (test rapide)")
    assert at.number_input(key="cfg_timesteps").value == 10_000
    assert at.toggle(key="cfg_use_wandb").value is False
    next(b for b in at.button if b.label == "Valeurs du notebook").click().run(timeout=TIMEOUT)
    assert at.number_input(key="cfg_timesteps").value == 100_000
    # Erreur de saisie : net_arch invalide -> message d'erreur, bouton désactivé
    at.text_input(key="cfg_net_arch").input("64, abc").run(timeout=TIMEOUT)
    check_no_exception(at, "page lancement (net_arch invalide)")
    assert "net_arch" in texts(at)
    assert at.button(key="btn_launch").disabled


def test_launch_flow():
    """Clique sur « Lancer » avec un launch simulé : le run est créé, puis l'app bascule
    sur la page de suivi de ce run."""
    from stan_sac_ui import backend as B
    name = "ui_test_launch"
    shutil.rmtree(ROOT / "runs" / name, ignore_errors=True)
    real_launch = B.launch
    B.launch = lambda run_dir: os.getpid()  # aucun vrai entraînement
    try:
        at = AppTest.from_file(APP, default_timeout=TIMEOUT)
        at.run(timeout=TIMEOUT)
        at.switch_page(LAUNCH).run(timeout=TIMEOUT)
        at.text_input(key="cfg_run_name").input(name).run(timeout=TIMEOUT)
        at.toggle(key="cfg_use_wandb").set_value(False).run(timeout=TIMEOUT)
        at.radio(key="cfg_reward").set_value("excess_return").run(timeout=TIMEOUT)
        assert "récompense" in texts(at), "le changement de récompense n'apparaît pas dans « Par rapport au notebook »"
        assert not at.button(key="btn_launch").disabled, texts(at)
        at.button(key="btn_launch").click().run(timeout=TIMEOUT)
        check_no_exception(at, "après lancement")
        assert (ROOT / "runs" / name / "config.json").exists(), "config.json non créé"
        saved = json.loads((ROOT / "runs" / name / "config.json").read_text(encoding="utf-8"))
        assert saved.get("reward") == "excess_return", saved.get("reward")
        txt = texts(at)
        assert "Suivi en direct" in txt, "pas de bascule vers la page de suivi"
        assert name in txt
        assert "Démarrage" in txt or "Pas lancé" in txt, txt[:500]
    finally:
        B.launch = real_launch
        shutil.rmtree(ROOT / "runs" / name, ignore_errors=True)


def test_monitor_state(state: str, expected: list[str]) -> None:
    make_fake_run(FAKE, state, pid=os.getpid())
    at = monitor_app()
    check_no_exception(at, f"suivi ({state})")
    txt = texts(at)
    for e in expected:
        assert e in txt, f"suivi ({state}) : « {e} » absent de la page"
    n_charts = len(at.get("plotly_chart"))
    return n_charts


def test_monitor_empty_run():
    """Run qui démarre : status.json présent mais aucun épisode encore."""
    make_fake_run(FAKE, "starting", pid=os.getpid())
    at = monitor_app()
    check_no_exception(at, "suivi (starting)")
    assert "En attente du premier épisode" in texts(at)


def test_stop_button():
    """Bouton « Arrêter » -> confirmation -> fichier STOP créé, état « Arrêt demandé »."""
    make_fake_run(FAKE, "training", pid=os.getpid())
    at = monitor_app()
    at.button(key="confirm_stop").click().run(timeout=TIMEOUT)
    check_no_exception(at, "arrêt")
    assert (ROOT / "runs" / FAKE / "STOP").exists(), "fichier STOP non créé"
    assert "Arrêt demandé" in texts(at)


def test_replay_page():
    """Page replay : s'affiche ; si un modèle existe, rejoue AAPL (≈ 2 s) sans exception."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    at.switch_page(REPLAY).run(timeout=TIMEOUT)
    check_no_exception(at, "page replay")
    if not any(sb.key == "replay_model" for sb in at.selectbox):
        return "aucun modèle sauvegardé : replay non testé"
    aapl = next(o for o in at.selectbox(key="replay_dataset").options if "AAPL" in o)
    at.selectbox(key="replay_dataset").set_value(aapl).run(timeout=TIMEOUT)
    at.button(key="replay_go").click().run(timeout=180)
    check_no_exception(at, "replay AAPL")
    txt = texts(at)
    assert "Agent (valeur finale)" in txt, txt[:400]
    assert len(at.get("plotly_chart")) == 2
    return f"modèle « {at.selectbox(key='replay_model').value} » rejoué sur AAPL"


def main() -> int:
    tests = [
        ("page lancement", test_launch_page),
        ("lancement simulé", test_launch_flow),
        ("suivi : run qui démarre", test_monitor_empty_run),
        ("suivi : run en cours", lambda: test_monitor_state(
            "training", ["En cours", "Ce que fait l'agent", "Arrêter cet entraînement", "Dernière évaluation"])),
        ("suivi : évaluation", lambda: test_monitor_state("evaluating", ["Évaluation…"])),
        ("suivi : évaluation finale", lambda: test_monitor_state("final_eval", ["Évaluation finale…"])),
        ("suivi : terminé", lambda: test_monitor_state(
            "finished", ["Terminé", "Résultat final", "Score retenu", "Score final"])),
        ("suivi : arrêté", lambda: test_monitor_state("stopped", ["Arrêté", "Résultat final"])),
        ("suivi : erreur", lambda: test_monitor_state("error", ["Erreur", "Le run a échoué", "Traceback"])),
        ("suivi : planté", lambda: test_monitor_state("crashed", ["Planté", "ne répond plus"])),
        ("suivi : bouton Arrêter", test_stop_button),
        ("page replay", test_replay_page),
    ]
    failures = 0
    try:
        for name, fn in tests:
            t0 = time.time()
            try:
                res = fn()
                extra = (f" ({res} graphiques)" if isinstance(res, int)
                         else f" ({res})" if isinstance(res, str) else "")
                print(f"OK    {name}{extra}  [{time.time() - t0:.1f} s]")
            except Exception:
                failures += 1
                print(f"ECHEC {name}")
                traceback.print_exc()
    finally:
        shutil.rmtree(ROOT / "runs" / FAKE, ignore_errors=True)
    print(f"\n{len(tests) - failures}/{len(tests)} tests OK")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
